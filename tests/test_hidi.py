"""Tests for HIDI (hidi/hidi.py) and the shared training utilities.

Run from the repository root with either
    python -m pytest tests/test_hidi.py -q
or
    python tests/test_hidi.py
No MuJoCo or gym installation is needed.
"""
import math
import os
import sys
import tempfile
from collections import OrderedDict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import hidi.utils as utils  # noqa: E402
from hidi.higl import Controller, Manager  # noqa: E402
from hidi.hidi import GradientBalancer, HindsightSubgoals, ManagerHIDI, SparseGP  # noqa: E402
from hidi.models import ANet, ManagerActor, ManagerActorDM  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
F64 = torch.float64


# ---------------------------------------------------------------------- sparse GP

def _exact_gp(X, Y, Xs, signal_var, lengthscale, noise_var):
    def k(a, b):
        return signal_var * torch.exp(-0.5 * torch.cdist(a / lengthscale, b / lengthscale) ** 2)
    n = X.shape[0]
    K = k(X, X) + noise_var * torch.eye(n, dtype=X.dtype)
    L = torch.linalg.cholesky(K)
    alpha = torch.cholesky_solve(Y, L)
    Ks = k(X, Xs)
    mean = Ks.t() @ alpha
    v = torch.cholesky_solve(Ks, L)
    var = signal_var - (Ks * v).sum(0) + noise_var
    return mean, var


def test_svgp_equals_exact_gp_when_inducing_inputs_are_the_data():
    """With Z = X and a full natural-gradient step, q is the exact posterior (ARD kernel, identity scaling)."""
    torch.manual_seed(0)
    X = torch.randn(15, 3, dtype=F64)
    Y = torch.randn(15, 2, dtype=F64)
    Xs = torch.randn(7, 3, dtype=F64)
    gp = SparseGP(3, 2, num_inducing=15, jitter=1e-12)
    with torch.no_grad():
        gp.inducing.copy_(X)
        gp.raw_signal_var.fill_(math.log(1.3))
        gp.raw_lengthscale.copy_(torch.log(torch.tensor([1.7, 0.9, 2.5], dtype=F64)))
        gp.raw_noise_var.fill_(math.log(0.2 - gp.min_noise_var))
        gp.initialized.fill_(True)
    gp.natural_gradient_step(X, Y, rate=1.0)
    sv, ls, nv = gp.hyperparameters()
    mean_exact, var_exact = _exact_gp(X, Y, Xs, sv, ls, nv)
    with torch.no_grad():
        mean, var = gp.predict(Xs)
    assert torch.allclose(mean, mean_exact, rtol=1e-5, atol=1e-6)
    assert torch.allclose(var, var_exact, rtol=1e-5, atol=1e-6)


def _smooth_batch(n, generator=None):
    X = torch.rand(n, 3, dtype=F64, generator=generator) * 6 - 3
    X[:, 2] *= 10.0  # an irrelevant input on a larger scale
    Y = torch.stack([torch.sin(X[:, 0]), 0.5 * torch.cos(X[:, 1])], dim=1) * 0.8
    return X, Y + 0.02 * torch.randn(Y.shape, dtype=F64, generator=generator)


def test_svgp_learns_a_smooth_function_and_ignores_an_irrelevant_input():
    torch.manual_seed(1)
    gen = torch.Generator().manual_seed(1)
    gp = SparseGP(3, 2, num_inducing=32, memory=2000)
    gp.initialize(*_smooth_batch(1000, gen))
    opt = torch.optim.Adam(gp.parameters(), lr=1e-2)
    for _ in range(400):
        X, Y = _smooth_batch(100, gen)
        gp.update_normalization(X)
        gp.natural_gradient_step(X, Y, 100 / 2000)
        loss = gp.expected_nll(X, Y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    Xs, Ys = _smooth_batch(500, gen)
    with torch.no_grad():
        mean, var = gp.predict(Xs)
    r2 = 1 - ((Ys - mean) ** 2).sum() / ((Ys - Ys.mean(0)) ** 2).sum()
    assert r2 > 0.9, r2.item()
    ls = gp.hyperparameters()[1]
    assert ls[2] > 2 * max(ls[0], ls[1]), ls
    assert (var > 0).all() and (var < gp.prior_variance()).all()


# ---------------------------------------------------------------------- HIDI manager

def _make_manager(**kw):
    """A small HIDI manager; by default its GP is fed the relabelled minibatch (gp_target='relabel'), which
    the tests of the GP itself use; the tests of the GP data pass gp_target='achieved'."""
    defaults = dict(state_dim=6, goal_dim=2, action_dim=2, actor_lr=1e-4, critic_lr=1e-3,
                    candidate_goals=4, correction=True, scale=np.array([10., 10.]),
                    absolute_goal=False, absolute_goal_scale=0, landmark_loss_coeff=20.,
                    planner_start_step=10 ** 9, gp_target='relabel')
    defaults.update(kw)
    return ManagerHIDI(**defaults)


def _make_controller(action_dim=3):
    return Controller(state_dim=6, goal_dim=2, action_dim=action_dim, max_action=1.0,
                      actor_lr=1e-4, critic_lr=1e-3, no_xy=True)


def _fill_manager_buffer(n=64, k=10, seed=0):
    rng = np.random.RandomState(seed)
    buf = utils.ReplayBuffer(maxsize=1000)
    for _ in range(n):
        states = rng.randn(k + 1, 6)
        ags = states[:, :2]
        buf.add(OrderedDict({
            'state': states[0],
            'next_state': states[-1],
            'achieved_goal': ags[0],
            'next_achieved_goal': ags[-1],
            'goal': rng.randn(2),
            'action': rng.uniform(-10, 10, size=2),
            'reward': float(-rng.rand()),
            'done': 0.,
            'state_seq': list(states),
            'actions_seq': list(rng.uniform(-1, 1, size=(k, 3))),
            'achieved_goal_seq': list(ags),
        }))
    return buf


def _smooth_subgoal_buffer(n=200, seed=0):
    """High-level transitions whose subgoals are a smooth function of the state."""
    rng = np.random.RandomState(seed)
    buf = utils.ReplayBuffer(maxsize=1000)
    for _ in range(n):
        s = rng.randn(6)
        buf.add(OrderedDict({
            'state': s, 'next_state': s, 'achieved_goal': s[:2], 'next_achieved_goal': s[:2],
            'goal': np.zeros(2), 'action': 6.0 * np.tanh(s[:2]), 'reward': 0., 'done': 0.,
            'state_seq': [], 'actions_seq': [], 'achieved_goal_seq': []}))
    return buf


def _same(a, b):
    """Equal tensors, with NaN equal to NaN (unmeasured balancer terms)."""
    if a.dtype.is_floating_point:
        return torch.allclose(a.cpu(), b.cpu(), rtol=0.0, atol=0.0, equal_nan=True)
    return torch.equal(a.cpu(), b.cpu())


class _ScalarLog:
    def __init__(self):
        self.values = {}

    def add_scalar(self, tag, value, step):
        self.values.setdefault(tag, []).append(float(value))


def test_hidi_uses_a_diffusion_actor_and_baselines_an_mlp():
    assert isinstance(_make_manager().actor, ManagerActorDM)
    baseline = Manager(state_dim=6, goal_dim=2, action_dim=2, actor_lr=1e-4, critic_lr=1e-3, candidate_goals=4,
                       scale=np.array([10., 10.]), absolute_goal=True, absolute_goal_scale=3.)
    assert isinstance(baseline.actor, ManagerActor)
    # The target actor maps to the same (absolute) subgoal space as the actor.
    assert baseline.actor_target.absolute_goal and baseline.actor_target.absolute_goal_scale == 3.


def test_gp_loss_gradient_matches_proposition_3_2():
    g = torch.randn(5, 2, dtype=torch.float32, requires_grad=True)
    mean = torch.randn(5, 2, dtype=F64)
    variance = torch.rand(5, dtype=F64) + 0.1
    ManagerHIDI.gp_loss(g, mean, variance).backward()
    expected = (g.detach().double() - mean) / variance[:, None] / 5  # averaged over the batch
    assert torch.allclose(g.grad.double(), expected, rtol=1e-5, atol=1e-6)


def test_subgoal_normalisation_round_trip():
    manager = _make_manager(absolute_goal=True, absolute_goal_scale=3.)
    y = torch.rand(8, 2, device=DEV) * 2 - 1
    assert torch.allclose(manager.normalize_subgoal(manager.denormalize_subgoal(y)), y, atol=1e-6)


def test_gradient_balancer_holds_the_ratios():
    balancer = GradientBalancer(momentum=0.0)
    assert not balancer.ready(['dm'])
    balancer.update({'dm': 2.0, 'dpg': 40.0, 'gp': 0.5, 'ld': 0.0})
    w = balancer.weights({'dpg': 2.5, 'gp': 0.5, 'ld': 1.0})
    assert w['dm'] == 1.0
    assert math.isclose(w['dpg'] * 40.0, 2.5 * 2.0) and math.isclose(w['gp'] * 0.5, 0.5 * 2.0)
    assert w['ld'] == 1.0  # no non-zero gradient measured yet: the ratio itself
    assert balancer.ready(['dm', 'dpg', 'gp', 'ld'])
    assert balancer.weights({'dpg': 0.0})['dpg'] == 0.0


def test_manager_training_step_and_subgoal_selection():
    torch.manual_seed(0)
    np.random.seed(0)
    manager = _make_manager(gp_select_var=1.0)   # mu_* everywhere: the selection itself is tested here
    controller = _make_controller()
    buf = _fill_manager_buffer()
    a_net = ANet(2, 16, 8).to(DEV)
    params_before = [p.detach().clone() for p in manager.actor.parameters()]
    gp_before = [p.detach().clone() for p in manager.gp.parameters()]

    out = manager.train('hidi', controller, buf, None, iterations=3, batch_size=32,
                        a_net=a_net, r_margin=1.1, total_timesteps=100)
    for value in out[:4]:
        assert np.isfinite(float(value))
    assert manager.gp_ready() and int(manager.gp.num_updates) == 3
    assert any(not torch.equal(a, b) for a, b in zip(params_before, manager.actor.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(gp_before, manager.gp.parameters()))
    assert manager.gp_failures == 0

    state, goal = np.random.randn(6), np.random.randn(2)
    sample = manager.sample_goal(state, goal)
    assert sample.shape == (2,) and np.all(np.abs(sample) <= 10 + 1e-5)

    manager.epsilon = 1.0
    gp_goal = manager.select_subgoal(state, goal)
    assert np.allclose(gp_goal, manager.gp_mean_subgoal(state, goal))
    assert np.all(np.abs(gp_goal) <= 10 + 1e-5)
    # The GP mean depends on the final goal.
    assert not np.allclose(manager.gp_mean_subgoal(state, goal), manager.gp_mean_subgoal(state, goal + 3.0))

    manager.epsilon = 0.3
    manager.pop_selection_stats()
    for _ in range(2000):
        manager.select_subgoal(state, goal)
    n_gp, n_total = manager.pop_selection_stats()
    assert n_total == 2000 and abs(n_gp / n_total - 0.3) < 0.05


def test_manager_balances_and_monitors_the_loss_terms():
    torch.manual_seed(0)
    np.random.seed(0)
    manager = _make_manager(eta=2.0, psi=0.5, ld_ratio=1.0)
    log = _ScalarLog()
    a_net = ANet(2, 16, 8).to(DEV)
    for step in range(2):
        manager.train('hidi', _make_controller(), _fill_manager_buffer(), None, iterations=1, batch_size=32,
                      a_net=a_net, r_margin=1.1, total_timesteps=100 + step, writer=log)
    v = log.values
    # First update: the balancer has a single measurement, so the gradient norms have exactly the set ratios.
    dm = v['hidi/gnorm_dm'][0]
    assert math.isclose(v['hidi/gnorm_dpg'][0] / dm, 2.0, rel_tol=1e-4)
    # The ratio of L_gp is psi times the confidence of the GP (R^2 on its data, see
    # test_gp_confidence_scales_the_gp_loss_and_gates_eq15); the GP explains none of these random subgoals,
    # so L_gp is left out.
    assert v['hidi/gp_confidence'] == [0.0, 0.0] and 'hidi/gnorm_gp' not in v
    if v['hidi/gnorm_ld'][0] > 0:
        assert math.isclose(v['hidi/gnorm_ld'][0] / dm, 1.0, rel_tol=1e-4)
    shares = [v['hidi/share_' + k][0] for k in ('dm', 'dpg', 'ld')]
    assert math.isclose(sum(shares), 1.0, rel_tol=1e-6)
    for tag in ('hidi/weight_dpg', 'hidi/cos_dm_dpg', 'hidi/sample_std_ratio', 'hidi/q_abs_mean', 'hidi/gp_r2',
                'hidi/gp_var_ratio', 'hidi/gp_lengthscale_min', 'hidi/gp_confidence'):
        assert tag in v and all(np.isfinite(v[tag])), tag
    assert all(0.0 < r for r in v['hidi/gp_var_ratio'])


def test_gp_explains_subgoals_that_depend_on_the_state():
    torch.manual_seed(0)
    np.random.seed(0)
    manager = _make_manager(correction=False, gp_lr=1e-2)
    log = _ScalarLog()
    for step in range(30):
        manager.train('hidi', None, _smooth_subgoal_buffer(), None, iterations=10, batch_size=64,
                      a_net=None, total_timesteps=step, writer=log)
    assert log.values['hidi/gp_r2'][-1] > 0.5, log.values['hidi/gp_r2'][-5:]
    assert log.values['hidi/gp_var_ratio'][-1] < 0.8, log.values['hidi/gp_var_ratio'][-5:]


def _mean_gap_to_gp_mean(manager, states):
    """Mean |g - mu_*(s, G)| in the normalised space between diffusion samples and the GP mean."""
    with torch.no_grad():
        s = torch.as_tensor(states, dtype=torch.float32, device=DEV)
        g = torch.zeros(len(states), 2, device=DEV)
        gen = manager.actor.actor(s, g)
        mean, _ = manager.gp.predict(manager.gp_input(s, g))
    return (gen.double() - mean).abs().mean().item()


def test_gp_loss_pulls_samples_towards_the_gp_mean():
    """Theorem 3.1: with the GP loss the generated subgoals approach mu_*(s) faster."""
    gaps = {}
    states = np.random.RandomState(1).randn(256, 6)
    for psi in (0.0, 1.0):
        torch.manual_seed(0)
        np.random.seed(0)
        # eta = 0 isolates L_dm and L_gp; epsilon > 0 keeps the GP fitted when psi = 0.
        manager = _make_manager(correction=False, eta=0.0, psi=psi, epsilon=0.1, actor_lr=1e-3)
        log = _ScalarLog()
        for step in range(10):
            manager.train('hidi', None, _smooth_subgoal_buffer(), None, iterations=10, batch_size=64,
                          a_net=None, total_timesteps=step, writer=log)
        gaps[psi] = _mean_gap_to_gp_mean(manager, states)
    assert gaps[1.0] < 0.7 * gaps[0.0], gaps


def test_ablation_without_gp_skips_the_gp():
    manager = _make_manager(psi=0.0, epsilon=0.0)
    manager.train('hidi', _make_controller(), _fill_manager_buffer(), None, iterations=2, batch_size=32,
                  a_net=None, total_timesteps=100)
    assert not bool(manager.gp.initialized)
    state, goal = np.random.randn(6), np.random.randn(2)
    assert manager.select_subgoal(state, goal).shape == (2,)


def test_save_and_load_restore_the_gp():
    np.random.seed(0)
    manager = _make_manager()
    manager.train('hidi', _make_controller(), _fill_manager_buffer(), None, iterations=2, batch_size=32,
                  a_net=None, total_timesteps=100)
    state, goal = np.random.randn(6), np.random.randn(2)
    with tempfile.TemporaryDirectory() as d:
        manager.save(d, 'Env', 'hidi', 'v0', 1)
        other = _make_manager()
        other.load(d, 'Env', 'hidi', 'v0', 1)
    assert np.allclose(manager.gp_mean_subgoal(state, goal), other.gp_mean_subgoal(state, goal))
    assert _same(manager.balancer.norms, other.balancer.norms)


# ---------------------------------------------------------------------- GP data: reached subgoals

def _transition(state, goal, ag0, ag1, k=10):
    """A high-level transition from ag0 to ag1 (intermediate achieved goals interpolated)."""
    ags = [ag0 + (ag1 - ag0) * t / k for t in range(k + 1)]
    return OrderedDict({
        'state': state, 'next_state': state, 'achieved_goal': ag0, 'next_achieved_goal': ag1, 'goal': goal,
        'action': np.zeros(2), 'reward': -1., 'done': 0., 'state_seq': [state] * (k + 1),
        'actions_seq': [np.zeros(3)] * k, 'achieved_goal_seq': ags})


def test_hindsight_store_keeps_the_latest_pairs_and_prefers_successful_episodes():
    store = HindsightSubgoals(input_dim=3, target_dim=2, capacity=10)
    for episode, success in enumerate([False, True, False]):
        for j in range(4):
            store.hold(torch.full((3,), float(episode)), torch.full((2,), float(10 * episode + j)))
        assert len(store) == 4 * episode  # held back until the episode ends
        store.end_episode(success)
    assert len(store) == 10 and int(store.ptr) == 2
    # The two oldest pairs of episode 0 were overwritten; four pairs of episode 1 are successful.
    assert store.n_success() == 4 and math.isclose(store.success_fraction(), 0.4)
    assert sorted(store.targets[:, 0].tolist()) == [2., 3., 10., 11., 12., 13., 20., 21., 22., 23.]
    x, y, only_success = store.sample(50, prefer_success=True, min_success=4)
    assert only_success and set(y[:, 0].tolist()) <= {10., 11., 12., 13.}
    x, y, only_success = store.sample(50, prefer_success=True, min_success=5)
    assert not only_success and len(set(y[:, 0].tolist())) > 4
    x, y, _ = store.sample(4, prefer_success=True, min_success=4, distinct=True)
    assert sorted(y[:, 0].tolist()) == [10., 11., 12., 13.]
    other = HindsightSubgoals(input_dim=3, target_dim=2, capacity=10)
    other.hold(torch.zeros(3), torch.zeros(2))
    other.load_state_dict(store.state_dict())
    assert len(other) == 10 and other.n_success() == 4 and other.pending == []


def test_reached_subgoals_are_displacements_or_positions():
    rel = _make_manager(gp_target='achieved')
    t = _transition(np.zeros(6), np.zeros(2), np.array([1., 2.]), np.array([4., 0.]))
    rel.observe_transition(t)
    rel.end_episode(True)
    y = rel.gp_data.targets[0].cpu().numpy()
    assert np.allclose(y, np.array([3., -2.]) / 10.)          # (ag_{t+k} - ag_t) / scale
    absolute = _make_manager(gp_target='achieved', absolute_goal=True, absolute_goal_scale=3.)
    absolute.observe_transition(t)
    absolute.end_episode(False)
    assert np.allclose(absolute.gp_data.targets[0].cpu().numpy(), (np.array([4., 0.]) - 3.) / 10.)
    assert not bool(absolute.gp_data.success[0])
    # A transition without low-level steps (an episode start) is not GP data.
    empty = dict(t, actions_seq=[], achieved_goal_seq=[t['achieved_goal']])
    absolute.observe_transition(empty)
    absolute.end_episode(True)
    assert len(absolute.gp_data) == 1


def _observe_episodes(manager, n_episodes, rng, success_rule):
    """Episodes of 10 transitions; the reached displacement is 4 tanh(state[:2]) in successful episodes and
    random in failed ones."""
    for _ in range(n_episodes):
        success = success_rule(rng)
        for _ in range(10):
            s = rng.randn(6)
            ag0 = s[:2]
            move = 4.0 * np.tanh(s[:2]) if success else rng.uniform(-8, 8, size=2)
            manager.observe_transition(_transition(s, np.zeros(2), ag0, ag0 + move))
        manager.end_episode(success)


def test_gp_confidence_scales_the_gp_loss_and_gates_eq15():
    torch.manual_seed(0)
    np.random.seed(0)
    conf = {}
    for name, rule in (('informative', lambda r: True), ('noise', lambda r: False)):
        manager = _make_manager(gp_target='achieved', gp_window=2000, gp_min_data=200, gp_success=False,
                                gp_lr=1e-2, epsilon=1.0)
        _observe_episodes(manager, 120, np.random.RandomState(0), rule)
        for step in range(20):
            manager.train('hidi', _make_controller(), _fill_manager_buffer(), None, iterations=10, batch_size=64,
                          a_net=None, total_timesteps=step)
        conf[name] = manager.gp_confidence
        assert math.isclose(manager._ratios()['gp'], manager.psi * manager.gp_confidence)
        if name == 'informative':
            # Inside the data mu_* is used (Eq. 15); far outside it, where the GP is uncertain, the diffusion policy.
            near = np.concatenate([[0.5, -0.5], np.zeros(4)])
            far = np.concatenate([[40.0, -40.0], np.full(4, 40.0)])
            assert np.allclose(manager.select_subgoal(near, np.zeros(2), record=False),
                               manager.gp_mean_subgoal(near, np.zeros(2)))
            assert manager.gp_mean_subgoal(far, np.zeros(2), max_var_ratio=manager.gp_select_var) is None
            assert manager.gp_mean_subgoal(far, np.zeros(2)) is not None
    assert conf['informative'] > 0.5 and conf['noise'] < 0.2, conf


def test_gp_waits_for_enough_gp_data():
    torch.manual_seed(0)
    np.random.seed(0)
    manager = _make_manager(gp_target='achieved', gp_min_data=100)
    _observe_episodes(manager, 5, np.random.RandomState(0), lambda r: True)   # 50 pairs < 100
    log = _ScalarLog()
    manager.train('hidi', _make_controller(), _fill_manager_buffer(), None, iterations=2, batch_size=32,
                  a_net=None, total_timesteps=100, writer=log)
    assert not bool(manager.gp.initialized) and 'hidi/gp_loss' not in log.values
    assert log.values['hidi/gp_data_size'] == [50.0]
    assert manager.select_subgoal(np.random.randn(6), np.random.randn(2)).shape == (2,)
    # Many pairs, none from a successful episode: the GP waits (gp_success), unless all pairs may be used.
    for gp_success, fitted in ((True, False), (False, True)):
        manager = _make_manager(gp_target='achieved', gp_min_data=100, gp_success=gp_success)
        _observe_episodes(manager, 20, np.random.RandomState(0), lambda r: False)
        manager.train('hidi', _make_controller(), _fill_manager_buffer(), None, iterations=2, batch_size=32,
                      a_net=None, total_timesteps=100)
        assert bool(manager.gp.initialized) == fitted, gp_success


def test_gp_learns_the_subgoals_reached_in_successful_episodes():
    torch.manual_seed(0)
    np.random.seed(0)
    manager = _make_manager(gp_target='achieved', gp_window=2000, gp_min_data=200, gp_lr=1e-2)
    rng = np.random.RandomState(0)
    _observe_episodes(manager, 120, rng, lambda r: r.rand() < 0.5)
    assert 0.3 < manager.gp_data.success_fraction() < 0.7
    log = _ScalarLog()
    buf = _fill_manager_buffer()
    for step in range(30):
        manager.train('hidi', _make_controller(), buf, None, iterations=10, batch_size=64, a_net=None,
                      total_timesteps=step, writer=log)
    v = log.values
    assert v['hidi/gp_success_batch'][-1] == 1.0
    assert v['hidi/gp_r2'][-1] > 0.8, v['hidi/gp_r2'][-5:]
    assert v['hidi/gp_var_ratio'][-1] < 0.5, v['hidi/gp_var_ratio'][-5:]
    for tag in ('hidi/gp_q_gain', 'hidi/gp_mean_norm', 'hidi/gp_data_success', 'hidi/gp_loss'):
        assert tag in v and all(np.isfinite(v[tag])), tag
    # mu_* is the displacement of the successful episodes, not the average of all episodes.
    s = rng.randn(200, 6)
    mu = np.stack([manager.gp_mean_subgoal(x, np.zeros(2)) for x in s])
    assert np.abs(mu - 4.0 * np.tanh(s[:, :2])).mean() < 0.5, np.abs(mu - 4.0 * np.tanh(s[:, :2])).mean()


def test_gp_data_is_checkpointed_with_the_manager():
    import hidi.checkpoint as checkpoint
    manager = _make_manager(gp_target='achieved', gp_min_data=50)
    _observe_episodes(manager, 8, np.random.RandomState(0), lambda r: r.rand() < 0.5)
    state = checkpoint.torch_state(manager)
    assert 'gp_data' in state
    other = _make_manager(gp_target='achieved', gp_min_data=50)
    checkpoint.load_torch_state(other, state)
    for (ka, va), (kb, vb) in zip(manager.gp_data.state_dict().items(), other.gp_data.state_dict().items()):
        assert ka == kb and _same(va, vb), ka
    with tempfile.TemporaryDirectory() as d:
        manager.save(d, 'Env', 'hidi', 'v0', 1)
        third = _make_manager(gp_target='achieved', gp_min_data=50)
        third.load(d, 'Env', 'hidi', 'v0', 1)
    assert len(third.gp_data) == len(manager.gp_data) == 80


# ---------------------------------------------------------------------- off-policy correction

def _reference_corrections(manager, controller_policy, batch_size, subgoals, x_seq, a_seq, ag_seq):
    """The correction for transitions of equal length, as written before short transitions were handled."""
    first_ag = [x[0] for x in ag_seq]
    last_ag = [x[-1] for x in ag_seq]
    diff_goal = (np.array(last_ag) - np.array(first_ag))[:, np.newaxis, ]
    original_goal = np.array(subgoals)[:, np.newaxis, :]
    random_goals = np.random.normal(loc=diff_goal, scale=.5 * manager.scale[None, None, :manager.action_dim],
                                    size=(batch_size, manager.candidate_goals, original_goal.shape[-1]))
    random_goals = random_goals.clip(-manager.scale[:manager.action_dim], manager.scale[:manager.action_dim])
    candidates = np.concatenate([original_goal, diff_goal, random_goals], axis=1)
    x_seq = np.array(x_seq)[:, :-1, :]
    a_seq = np.array(a_seq)
    seq_len = len(x_seq[0])
    new_batch_sz = seq_len * batch_size
    action_dim, obs_dim, ncands = a_seq[0][0].shape, x_seq[0][0].shape, candidates.shape[1]
    true_actions = a_seq.reshape((new_batch_sz,) + action_dim)
    observations = x_seq.reshape((new_batch_sz,) + obs_dim)
    policy_actions = np.zeros((ncands, new_batch_sz) + action_dim)
    for c in range(ncands):
        candidate = controller_policy.multi_subgoal_transition(np.array(ag_seq)[:, :-1, :], candidates[:, c])
        policy_actions[c] = controller_policy.select_action(observations, candidate.reshape(new_batch_sz, -1))
    difference = (policy_actions - true_actions).reshape((ncands, batch_size, seq_len) + action_dim)
    logprob = -0.5 * np.sum(np.linalg.norm(difference.transpose(1, 0, 2, 3), axis=-1) ** 2, axis=-1)
    return candidates[np.arange(batch_size), np.argmax(logprob, axis=-1)]


def test_off_policy_correction_handles_transitions_shorter_than_k():
    torch.manual_seed(0)
    manager, controller = _make_manager(), _make_controller()
    full = _fill_manager_buffer(n=40, k=10, seed=1)
    batch = full.sample(16)
    np.random.seed(3)
    expected = _reference_corrections(manager, controller, 16, batch[5], batch[8], batch[9], batch[10])
    np.random.seed(3)
    got = manager.off_policy_corrections(controller, 16, batch[5], batch[8], batch[9], batch[10])
    assert np.allclose(got, expected)  # unchanged for transitions of k steps

    # Episode ends that are not multiples of k leave shorter transitions in the buffer.
    mixed = _fill_manager_buffer(n=40, k=10, seed=1)
    for i, k in enumerate((4, 7, 1)):
        short = _fill_manager_buffer(n=1, k=k, seed=10 + i)
        mixed.add(OrderedDict((name, short.storage[j][0]) for j, name in enumerate(utils.ReplayBuffer.FIELDS)))
    batch = mixed.sample(len(mixed))
    assert len({len(a) for a in batch[9]}) > 1  # the minibatch mixes sequence lengths
    corrected = manager.off_policy_corrections(controller, len(mixed), batch[5], batch[8], batch[9], batch[10])
    assert corrected.shape == (len(mixed), 2) and np.isfinite(corrected).all()
    manager.train('hidi', controller, mixed, None, iterations=2, batch_size=len(mixed), a_net=None,
                  total_timesteps=100)


# ---------------------------------------------------------------------- checkpoints and utilities

def test_mark_complete_creates_the_checkpoint_directory():
    import hidi.checkpoint as checkpoint
    with tempfile.TemporaryDirectory() as d:
        target = os.path.join(d, "never_saved")
        checkpoint.mark_complete(target, {'total_timesteps': 10})
        assert checkpoint.is_complete(target)


def test_replay_buffer_state_dict_keeps_the_dtype():
    buf = _fill_manager_buffer(n=10)
    other = utils.ReplayBuffer(maxsize=1000)
    other.load_state_dict(buf.state_dict())
    for a, b in zip(buf.storage, other.storage):
        for x, y in zip(a, b):
            assert np.asarray(x).dtype == np.asarray(y).dtype and np.array_equal(np.asarray(x), np.asarray(y))
    packed = buf.state_dict(float_dtype=np.float32)
    assert packed['columns'][0]['data'].dtype == np.float32


class _Model:
    """Stand-in for a simulated robot model with its own generator."""
    def __init__(self):
        self.np_random = np.random.RandomState()


class _Maze:
    """Stand-in for a maze environment whose seed() does not reach the robot model."""
    def __init__(self):
        self.np_random = np.random.RandomState()
        self.wrapped_env = _Model()

    def seed(self, seed):
        self.np_random.seed(seed)


class _GoalEnv:
    def __init__(self):
        self.base_env = _Maze()

    def seed(self, seed):
        self.base_env.seed(seed)


def _draws(env):
    return env.base_env.np_random.rand(3).tolist() + env.base_env.wrapped_env.np_random.rand(3).tolist()


def test_environment_generators_are_seeded_saved_and_restored():
    import hidi.checkpoint as checkpoint
    a, b = _GoalEnv(), _GoalEnv()
    checkpoint.seed_env(a, 5)
    checkpoint.seed_env(b, 5)
    assert len(checkpoint.env_generators(a)) == 2
    assert _draws(a) == _draws(b)  # the robot model's generator is seeded too
    state = checkpoint.env_rng_state(a)
    expected = _draws(a)
    c = _GoalEnv()
    checkpoint.set_env_rng_state(c, state)
    assert _draws(c) == expected


def test_binary_intrinsic_reward_needs_a_known_success_radius():
    utils.get_reward_function(None, "AntMazeW-v2", binary_reward=True)
    utils.get_reward_function(None, "Pusher-v0", absolute_goal=True)
    try:
        utils.get_reward_function(None, "Pusher-v0", absolute_goal=True, binary_reward=True)
    except ValueError:
        return
    raise AssertionError("expected a ValueError")


# ---------------------------------------------------------------------- baselines and shared utilities

def test_baseline_managers_train():
    from hidi.higl import ManagerGAN
    for cls, algo in [(ManagerGAN, 'saga'), (Manager, 'higl'), (Manager, 'hrac'), (Manager, 'hiro')]:
        np.random.seed(0)
        torch.manual_seed(0)
        manager = cls(state_dim=6, goal_dim=2, action_dim=2, actor_lr=1e-4, critic_lr=1e-3, candidate_goals=4,
                      scale=np.array([10., 10.]), absolute_goal_scale=0, landmark_loss_coeff=20.,
                      goal_loss_coeff=20., planner_start_step=10 ** 9)
        a_net = None if algo == 'hiro' else ANet(2, 16, 8).to(DEV)
        out = manager.train(algo, _make_controller(), _fill_manager_buffer(), None, 2, batch_size=16,
                            a_net=a_net, r_margin=1.1, total_timesteps=10, writer=None)
        assert np.isfinite(float(out[0])) and np.isfinite(float(out[1])), algo


def test_replay_buffer_save_and_load_round_trip():
    buf = _fill_manager_buffer(n=20)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "buffer")
        buf.save(path)
        other = utils.ReplayBuffer(maxsize=1000)
        other.load(path + ".npz")
    assert other.next_idx == buf.next_idx and len(other) == len(buf)
    for a, b in zip(buf.storage, other.storage):
        for x, y in zip(a, b):
            assert np.array_equal(np.asarray(x), np.asarray(y))
    batch = other.sample(8)
    assert batch[0].shape == (8, 6) and len(batch[8]) == 8


def test_replay_buffer_state_dict_round_trip():
    buf = _fill_manager_buffer(n=30)
    # A shorter sequence and a missing goal, as at the end of an episode and in goal-free tasks.
    buf.storage[8][3] = buf.storage[8][3][:4]
    buf.storage[4][5] = None
    other = utils.ReplayBuffer(maxsize=1000)
    other.load_state_dict(buf.state_dict())
    assert other.next_idx == buf.next_idx and len(other) == len(buf)
    for a, b in zip(buf.storage, other.storage):
        for x, y in zip(a, b):
            if x is None:
                assert y is None
            else:
                assert np.allclose(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64), atol=1e-5)
    assert other.storage[8][3].shape == (4, 6)


def test_checkpoint_restores_networks_optimisers_gp_and_rng():
    import hidi.checkpoint as checkpoint
    torch.manual_seed(0)
    np.random.seed(0)
    manager, controller = _make_manager(), _make_controller()
    manager.train('hidi', controller, _fill_manager_buffer(), None, iterations=2, batch_size=32,
                  a_net=None, total_timesteps=100)
    with tempfile.TemporaryDirectory() as d:
        checkpoint.save(d, {'total_timesteps': 100, 'episode_num': 1,
                            'manager': checkpoint.torch_state(manager),
                            'controller': checkpoint.torch_state(controller),
                            'rng': checkpoint.rng_state()})
        expected_draws = (np.random.rand(3), torch.rand(3))
        state = checkpoint.load(d, DEV)
        assert os.path.exists(os.path.join(d, "progress.json"))
    other_manager, other_controller = _make_manager(), _make_controller()
    checkpoint.load_torch_state(other_manager, state['manager'])
    checkpoint.load_torch_state(other_controller, state['controller'])
    assert set(state['manager']) >= {'actor', 'actor_target', 'critic', 'critic_target', 'actor_optimizer',
                                     'critic_optimizer', 'gp', 'gp_optimizer', 'balancer'}
    for a, b in [(manager.actor, other_manager.actor), (manager.gp, other_manager.gp),
                 (manager.balancer, other_manager.balancer), (controller.critic, other_controller.critic)]:
        for (ka, va), (kb, vb) in zip(a.state_dict().items(), b.state_dict().items()):
            assert ka == kb and _same(va, vb), ka
    assert other_manager.actor_optimizer.state_dict()['state'].keys() == manager.actor_optimizer.state_dict()['state'].keys()
    checkpoint.set_rng_state(state['rng'])
    assert np.allclose(np.random.rand(3), expected_draws[0]) and torch.equal(torch.rand(3), expected_draws[1])
    state_x, goal_x = np.random.randn(6), np.random.randn(2)
    assert np.allclose(manager.gp_mean_subgoal(state_x, goal_x), other_manager.gp_mean_subgoal(state_x, goal_x))


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print("ok", name)
    print("{} tests passed".format(len(tests)))
