"""HIDI: hierarchical RL with uncertainty-guided diffusional subgoals.

High-level policy of Wang, Wang and Pajarinen, "Hierarchical Reinforcement
Learning with Uncertainty-Guided Diffusional Subgoals" (ICML 2025,
arXiv:2505.21750). Equation numbers below refer to that paper.

* ``ManagerHIDI``: the high-level policy is the reverse process of a
  conditional diffusion model pi_h(g | s, G) (Sec. 3.1, Eq. 3). It is trained
  with the DDPM loss L_dm on HIRO-relabelled subgoals (Eqs. 5-7), the GP loss
  L_gp (Eq. 30), the deterministic policy gradient L_dpg through the whole
  reverse chain (Eq. 8) and the landmark loss of the HIGL framework (TD3 at both
  levels, off-policy correction and landmark planner, as in HIGL).
* ``GradientBalancer``: the weights of the loss terms, which hold the gradient
  of every term with respect to the policy parameters at a set ratio to the
  gradient of L_dm.
* ``SparseGP``: GP prior over the (state, goal) -> subgoal mapping with the RBF
  kernel of Eq. 10 and M learnable inducing inputs (Sec. 3.2, Appendix A.3), as a
  sparse variational GP.
* ``HindsightSubgoals``: the GP data, the subgoals that recent high-level
  transitions of episodes that reached the goal reached within k steps.
* Subgoal selection (Eq. 15): with probability epsilon the GP predictive mean
  mu_*(s, G) is the subgoal where the GP predictive variance is at most
  ``gp_select_var`` times the prior variance, otherwise a sample of the
  diffusion policy.

Subgoals are modelled in the space in which the diffusion model samples,
y = (g - offset) / scale in [-1, 1]; the GP models the same space.
"""

import math
from collections import OrderedDict, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hidi.higl import Manager, get_tensor, var
from hidi.models import ManagerActorDM

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_LOG_2PI = math.log(2.0 * math.pi)


class GPNumericalError(RuntimeError):
    """Raised when a Cholesky factorisation fails even with added jitter."""


def _safe_cholesky(K, max_tries=6):
    """Cholesky factor of a symmetric PSD matrix, adding diagonal jitter on failure."""
    eye = torch.eye(K.shape[-1], dtype=K.dtype, device=K.device)
    scale = K.diagonal().abs().mean().detach().clamp_min(1e-12)
    jitter = 0.0
    for attempt in range(max_tries):
        L, info = torch.linalg.cholesky_ex(K + jitter * eye)
        if int(info) == 0:
            return L
        jitter = scale * (1e-8 * (10.0 ** attempt))
    raise GPNumericalError("Cholesky factorisation failed after {} attempts".format(max_tries))


def _farthest_point_indices(X, m):
    """Indices of m rows of X chosen by farthest-point sampling (the first one at random)."""
    n = X.shape[0]
    first = int(torch.randint(n, (1,)).item())
    idx = [first]
    dist = ((X - X[first]) ** 2).sum(1)
    for _ in range(min(m, n) - 1):
        i = int(torch.argmax(dist).item())
        idx.append(i)
        dist = torch.minimum(dist, ((X - X[i]) ** 2).sum(1))
    idx = torch.tensor(idx, device=X.device)
    if m > n:
        idx = torch.cat([idx, idx[torch.randint(len(idx), (m - n,), device=X.device)]])
    return idx


def _r2(y, y_hat):
    """Coefficient of determination over all outputs."""
    y, y_hat = y.double(), y_hat.double()
    return (1.0 - ((y - y_hat) ** 2).sum() / ((y - y.mean(0)) ** 2).sum().clamp_min(1e-12)).item()


class SparseGP(nn.Module):
    """Sparse variational GP regression (Titsias, 2009; Hensman et al., 2013) with an ARD RBF kernel (Eq. 10).

    Inputs are standardised with running statistics. The output dimensions are
    independent GPs that share the kernel, the noise variance, the M inducing
    inputs and the posterior covariance; each has its own constant mean. The
    whitened posterior q(v) = N(m, S), u = L_Z v, is kept in natural parameters
    (Lambda = S^-1, eta = S^-1 m). A natural-gradient step with rate gamma on a
    minibatch of B points, scaled as if it held B / gamma points, makes q the
    posterior given an exponentially weighted window of about ``memory`` of the
    latest points. Computations run in float64.
    """

    def __init__(self, input_dim, output_dim, num_inducing=64, memory=5000, jitter=1e-6, min_noise_var=1e-4,
                 norm_momentum=1e-3):
        super().__init__()
        dt = torch.float64
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_inducing = num_inducing
        self.memory = memory
        self.jitter = jitter
        self.min_noise_var = min_noise_var
        self.norm_momentum = norm_momentum

        # Unconstrained parameters; see hyperparameters() for the transforms.
        self.raw_signal_var = nn.Parameter(torch.zeros((), dtype=dt))              # gamma^2
        self.raw_lengthscale = nn.Parameter(torch.zeros(input_dim, dtype=dt))      # ell, one per input dimension
        self.raw_noise_var = nn.Parameter(torch.tensor(math.log(0.1), dtype=dt))  # sigma^2
        self.mean_const = nn.Parameter(torch.zeros(output_dim, dtype=dt))
        self.inducing = nn.Parameter(torch.zeros(num_inducing, input_dim, dtype=dt))  # in standardised inputs

        self.register_buffer("q_prec", torch.eye(num_inducing, dtype=dt))
        self.register_buffer("q_eta", torch.zeros(num_inducing, output_dim, dtype=dt))
        self.register_buffer("x_mean", torch.zeros(input_dim, dtype=dt))
        self.register_buffer("x_std", torch.ones(input_dim, dtype=dt))
        self.register_buffer("initialized", torch.zeros((), dtype=torch.bool))
        self.register_buffer("num_updates", torch.zeros((), dtype=torch.long))

    # ------------------------------------------------------------------ parameters

    def hyperparameters(self):
        signal_var = torch.exp(self.raw_signal_var.clamp(-12.0, 12.0))
        lengthscale = torch.exp(self.raw_lengthscale.clamp(-8.0, 8.0))
        noise_var = self.min_noise_var + torch.exp(self.raw_noise_var.clamp(-15.0, 8.0))
        return signal_var, lengthscale, noise_var

    def prior_variance(self):
        """Predictive variance far from the data: gamma^2 + sigma^2."""
        signal_var, _, noise_var = self.hyperparameters()
        return signal_var + noise_var

    @staticmethod
    def kernel(X1, X2, signal_var, lengthscale):
        """RBF kernel of Eq. 10 with one lengthscale per input dimension."""
        X1 = X1 / lengthscale
        X2 = X2 / lengthscale
        sq = (X1 ** 2).sum(-1)[:, None] + (X2 ** 2).sum(-1)[None, :] - 2.0 * X1 @ X2.t()
        return signal_var * torch.exp(-0.5 * sq.clamp_min(0.0))

    def standardize(self, X):
        return (X.to(self.x_mean.dtype) - self.x_mean) / self.x_std

    def initialize(self, X, Y, fit_steps=200, fit_lr=1e-2):
        """Data-dependent initialisation from a pool of GP data.

        Input statistics from the pool; inducing inputs by farthest-point
        sampling of the standardised pool; lengthscales sqrt(d) for d varying
        input dimensions; signal and noise variance half the target variance;
        constant means the target means. The hyperparameters are then fitted to
        the pool (``fit_steps`` alternating natural-gradient and Adam steps), and q
        is set to the posterior given the pool.
        """
        dt = self.inducing.dtype
        X = X.detach().to(dt)
        Y = Y.detach().to(dt)
        rate = min(1.0, X.shape[0] / self.memory)
        with torch.no_grad():
            self.x_mean.copy_(X.mean(0))
            self.x_std.copy_(X.std(0).clamp_min(1e-3))
            Xn = self.standardize(X)
            Z = Xn[_farthest_point_indices(Xn, self.num_inducing)].clone()
            Z = Z + 1e-3 * torch.randn_like(Z)  # separate repeated inputs
            self.inducing.copy_(Z)
            d_eff = max(1, int((X.std(0) > 1e-6).sum()))
            self.raw_lengthscale.fill_(0.5 * math.log(d_eff))
            var_y = Y.var(0).mean().clamp_min(1e-4)
            self.raw_signal_var.copy_(torch.log(0.5 * var_y))
            self.raw_noise_var.copy_(torch.log((0.5 * var_y).clamp_min(1e-6)))
            self.mean_const.copy_(Y.mean(0))
        optimizer = torch.optim.Adam(self.parameters(), lr=fit_lr)
        for _ in range(fit_steps):
            self.q_prec.copy_(torch.eye(self.num_inducing, dtype=dt, device=X.device))
            self.q_eta.zero_()
            self.natural_gradient_step(X, Y, rate)
            loss = self.expected_nll(X, Y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            self.q_prec.copy_(torch.eye(self.num_inducing, dtype=dt, device=X.device))
            self.q_eta.zero_()
            self.initialized.fill_(True)
        self.natural_gradient_step(X, Y, rate)

    # ------------------------------------------------------------------ algebra

    def _project(self, Xn):
        """A = L_Z^-1 K_ZX for standardised inputs Xn, with the hyperparameters."""
        signal_var, lengthscale, noise_var = self.hyperparameters()
        Z = self.inducing
        eye = torch.eye(Z.shape[0], dtype=Z.dtype, device=Z.device)
        Lz = _safe_cholesky(self.kernel(Z, Z, signal_var, lengthscale) + self.jitter * signal_var * eye)
        A = torch.linalg.solve_triangular(Lz, self.kernel(Z, Xn, signal_var, lengthscale), upper=False)
        return A, signal_var, noise_var

    def _q(self):
        """Cholesky factor of Lambda = S^-1 and the posterior mean m (no gradient: natural-gradient state)."""
        Lq = _safe_cholesky(self.q_prec)
        return Lq, torch.cholesky_solve(self.q_eta, Lq)

    def _latent(self, Xn):
        """Mean (N, P) and variance (N,) of the latent function under q at standardised inputs Xn."""
        A, signal_var, noise_var = self._project(Xn)
        Lq, m = self._q()
        mean = A.t() @ m + self.mean_const
        B = torch.linalg.solve_triangular(Lq, A, upper=False)   # diag(A^T S A) = ||L_q^-1 A||^2
        var_f = (signal_var - (A ** 2).sum(0) + (B ** 2).sum(0)).clamp_min(0.0)
        return mean, var_f, noise_var

    def predict(self, X):
        """Predictive mean (N, P) and variance (N,) of the subgoal at the inputs X (Eqs. 13-14)."""
        mean, var_f, noise_var = self._latent(self.standardize(X))
        return mean, (var_f + noise_var).clamp_min(self.min_noise_var)

    def expected_nll(self, X, Y):
        """-E_q[log p(y | f)] per element: the data term of the variational bound.

        In the whitened parametrisation KL(q(v) || N(0, I)) does not depend on the
        hyperparameters, so this is the loss of the hyperparameters, the inducing
        inputs and the constant means.
        """
        mean, var_f, noise_var = self._latent(self.standardize(X))
        Y = Y.to(mean.dtype)
        ll = -0.5 * (_LOG_2PI + torch.log(noise_var)) - 0.5 * ((Y - mean) ** 2 + var_f[:, None]) / noise_var
        return -ll.mean()

    @torch.no_grad()
    def natural_gradient_step(self, X, Y, rate):
        """Move q towards the posterior given (X, Y), counted as len(X) / rate points, with step size ``rate``."""
        A, _, noise_var = self._project(self.standardize(X))
        R = Y.to(A.dtype) - self.mean_const
        c = 1.0 / (rate * noise_var)
        eye = torch.eye(A.shape[0], dtype=A.dtype, device=A.device)
        prec = (1.0 - rate) * self.q_prec + rate * (eye + c * A @ A.t())
        self.q_prec.copy_(0.5 * (prec + prec.t()))
        self.q_eta.mul_(1.0 - rate).add_(rate * c * A @ R)

    @torch.no_grad()
    def update_normalization(self, X):
        """Exponential moving averages of the input mean and variance."""
        X = X.detach().to(self.x_mean.dtype)
        mom = self.norm_momentum
        new_var = (1.0 - mom) * self.x_std ** 2 + mom * X.var(0)
        self.x_mean.mul_(1.0 - mom).add_(mom * X.mean(0))
        self.x_std.copy_(new_var.sqrt().clamp_min(1e-3))


class HindsightSubgoals(nn.Module):
    """GP data: the latest high-level transitions as (state, final goal) -> reached subgoal pairs.

    The reached subgoal of a transition is where it led within its k steps, in the
    normalised subgoal space: the achieved displacement ag_{t+k} - ag_t for relative
    subgoals, the achieved goal ag_{t+k} for absolute ones. Each pair is flagged
    with whether its episode reached the final goal, so the pairs of the current
    episode are held back until the episode ends. A ring buffer of the latest
    ``capacity`` pairs; its tensors are buffers, so checkpoints, which are written
    between episodes, hold all of it.
    """

    def __init__(self, input_dim, target_dim, capacity):
        super().__init__()
        self.capacity = int(capacity)
        self.register_buffer("inputs", torch.zeros(self.capacity, input_dim))
        self.register_buffer("targets", torch.zeros(self.capacity, target_dim))
        self.register_buffer("success", torch.zeros(self.capacity, dtype=torch.bool))
        self.register_buffer("count", torch.zeros((), dtype=torch.long))
        self.register_buffer("ptr", torch.zeros((), dtype=torch.long))
        self.pending = []
        self._success_idx = None

    def __len__(self):
        return int(self.count)

    def n_success(self):
        return int(self._successful().numel())

    def success_fraction(self):
        return self.n_success() / max(1, len(self))

    def _successful(self):
        if self._success_idx is None:
            self._success_idx = torch.nonzero(self.success[:len(self)]).squeeze(1)
        return self._success_idx

    def hold(self, inp, target):
        """A pair of the current episode, stored when the episode ends."""
        self.pending.append((inp.detach(), target.detach()))

    @torch.no_grad()
    def end_episode(self, success):
        for inp, target in self.pending:
            i = int(self.ptr)
            self.inputs[i] = inp.to(self.inputs)
            self.targets[i] = target.to(self.targets)
            self.success[i] = bool(success)
            self.ptr.fill_((i + 1) % self.capacity)
            self.count.fill_(min(len(self) + 1, self.capacity))
        if self.pending:
            self._success_idx = None
        self.pending = []

    def sample(self, n, prefer_success=True, min_success=1, distinct=False):
        """n pairs, from successful episodes when there are at least min_success of those; returns
        (inputs, targets, whether only successful pairs were used). distinct: without replacement."""
        pool = None
        if prefer_success and self.n_success() >= max(1, min_success):
            pool = self._successful()
        size = len(self) if pool is None else pool.numel()
        if distinct:
            idx = torch.randperm(size, device=self.inputs.device)[:n]
        else:
            idx = torch.randint(size, (n,), device=self.inputs.device)
        if pool is not None:
            idx = pool[idx]
        return self.inputs[idx], self.targets[idx], pool is not None

    def load_state_dict(self, state_dict, strict=True):
        out = super().load_state_dict(state_dict, strict)
        self._success_idx = None
        self.pending = []
        return out


class GradientBalancer(nn.Module):
    """Weights of the terms of the high-level actor loss from the norms of their gradients.

    L_dm is the reference with weight 1. Every other term k gets the weight
    w_k = r_k * ||grad L_dm|| / ||grad L_k||, from exponential moving averages of
    the gradient norms on the policy parameters, so that its gradient is r_k times
    as large as that of L_dm. A term whose gradient is zero (an inactive hinge)
    keeps its previous estimate; until it has one, its weight is r_k.
    """

    NAMES = ('dm', 'dpg', 'gp', 'ld')

    def __init__(self, momentum=0.9, max_weight=1e6):
        super().__init__()
        self.momentum = momentum
        self.max_weight = max_weight
        self.register_buffer("norms", torch.full((len(self.NAMES),), float('nan'), dtype=torch.float64))
        self.register_buffer("seen", torch.zeros(len(self.NAMES), dtype=torch.bool))

    def _norm(self, name):
        return self.norms[self.NAMES.index(name)].item()

    def ready(self, names):
        """Whether every term has been measured at least once."""
        return all(bool(self.seen[self.NAMES.index(k)]) for k in names)

    @torch.no_grad()
    def update(self, norms):
        for name, value in norms.items():
            value = float(value)
            self.seen[self.NAMES.index(name)] = True
            if not math.isfinite(value) or value <= 0.0:
                continue
            i = self.NAMES.index(name)
            old = self.norms[i].item()
            self.norms[i] = value if not math.isfinite(old) else self.momentum * old + (1.0 - self.momentum) * value

    def weights(self, ratios):
        """{'dm': 1, k: w_k} for the ratios {k: r_k}."""
        ref = self._norm('dm')
        out = {'dm': 1.0}
        for name, ratio in ratios.items():
            norm = self._norm(name)
            if ratio <= 0.0:
                out[name] = 0.0
            elif math.isfinite(ref) and math.isfinite(norm) and norm > 0.0:
                out[name] = min(ratio * ref / norm, self.max_weight)
            else:
                out[name] = ratio
        return out


class ManagerHIDI(Manager):
    """HIDI high-level policy: GP-regularised conditional diffusion model with subgoal selection."""

    COSINE_PAIRS = (('dm', 'dpg'), ('dm', 'gp'), ('dpg', 'gp'), ('dm', 'ld'), ('dpg', 'ld'))

    def __init__(self,
                 state_dim,
                 goal_dim,
                 action_dim,
                 actor_lr,
                 critic_lr,
                 candidate_goals,
                 correction=True,
                 scale=10,
                 policy_noise=0.2,
                 noise_clip=0.5,
                 goal_loss_coeff=0,
                 absolute_goal=False,
                 absolute_goal_scale=8.,
                 landmark_loss_coeff=0.,
                 delta=2.0,
                 no_pseudo_landmark=False,
                 automatic_delta_pseudo=False,
                 planner_start_step=50000,
                 planner_cov_sampling='fps',
                 planner_clip_v=-38.,
                 n_landmark_cov=20,
                 planner_initial_sample=1000,
                 planner_goal_thr=-10.,
                 n_timesteps=5,
                 eta=2.5,
                 psi=0.5,
                 epsilon=0.1,
                 gp_lr=3e-4,
                 n_inducing=64,
                 gp_ref_size=5000,
                 ld_ratio=2.5,
                 balance_every=10,
                 gp_target='achieved',
                 gp_window=20000,
                 gp_success=True,
                 gp_min_data=1000,
                 gp_select_var=0.5,
                 ):
        if gp_target not in ('achieved', 'relabel'):
            raise ValueError("gp_target must be 'achieved' or 'relabel', not {!r}".format(gp_target))
        self.n_timesteps = n_timesteps  # used by build_actor() inside Manager.__init__
        super().__init__(state_dim,
                         goal_dim,
                         action_dim,
                         actor_lr,
                         critic_lr,
                         candidate_goals,
                         correction=correction,
                         scale=scale,
                         policy_noise=policy_noise,
                         noise_clip=noise_clip,
                         goal_loss_coeff=goal_loss_coeff,
                         absolute_goal=absolute_goal,
                         absolute_goal_scale=absolute_goal_scale,
                         landmark_loss_coeff=landmark_loss_coeff,
                         delta=delta,
                         no_pseudo_landmark=no_pseudo_landmark,
                         automatic_delta_pseudo=automatic_delta_pseudo,
                         planner_start_step=planner_start_step,
                         planner_cov_sampling=planner_cov_sampling,
                         planner_clip_v=planner_clip_v,
                         n_landmark_cov=n_landmark_cov,
                         planner_initial_sample=planner_initial_sample,
                         planner_goal_thr=planner_goal_thr)
        self.actor = self.actor.to(device)
        self.actor_target = self.actor_target.to(device)
        self.critic = self.critic.to(device)
        self.critic_target = self.critic_target.to(device)

        self.goal_offset = float(absolute_goal_scale) if absolute_goal else 0.0
        self.eta = eta
        self.psi = psi
        self.ld_ratio = ld_ratio
        self.epsilon = epsilon
        self.balance_every = max(1, int(balance_every))
        # The GP serves the GP loss (psi > 0) and the subgoal selection (epsilon > 0).
        self.use_gp = psi > 0 or epsilon > 0

        self.gp = SparseGP(state_dim + goal_dim, action_dim, num_inducing=n_inducing, memory=gp_ref_size).to(device)
        self.gp_optimizer = torch.optim.Adam(self.gp.parameters(), lr=gp_lr)
        self.balancer = GradientBalancer().to(device)
        self.gp_target = gp_target
        self.gp_success = bool(gp_success)
        self.gp_min_data = max(1, int(gp_min_data))
        self.gp_data = HindsightSubgoals(state_dim + goal_dim, action_dim, gp_window).to(device) \
            if gp_target == 'achieved' else None
        self.gp_select_var = float(gp_select_var)
        self.gp_confidence = 0.0

        self.gp_failures = 0
        self.n_decisions = 0
        self.n_gp_selected = 0

    def build_actor(self, state_dim, goal_dim, action_dim, scale, absolute_goal, absolute_goal_scale):
        return ManagerActorDM(state_dim, goal_dim, action_dim, self.n_timesteps, scale=scale,
                              absolute_goal=absolute_goal, absolute_goal_scale=absolute_goal_scale)

    # ------------------------------------------------------------------ helpers

    def normalize_subgoal(self, subgoal):
        """Subgoal -> diffusion/GP space y = (g - offset) / scale, clipped to [-1, 1]."""
        return ((subgoal - self.goal_offset) / self.actor.scale).clamp(-1.0, 1.0)

    def denormalize_subgoal(self, y):
        return self.actor.scale * y + self.goal_offset

    @staticmethod
    def gp_input(state, goal):
        """GP input: the state and the final goal."""
        return torch.cat([state, goal], dim=-1)

    def gp_ready(self):
        return bool(self.gp.initialized) and int(self.gp.num_updates) > 0

    # ------------------------------------------------------------------ acting

    def sample_goal(self, state, goal, to_numpy=True):
        """Subgoal sampled from the diffusion policy pi_h(g | s, G) (Eq. 3)."""
        state = get_tensor(state)
        goal = get_tensor(goal)
        with torch.no_grad():
            subgoal = self.actor(state, goal)
        if to_numpy:
            return subgoal.cpu().data.numpy().squeeze()
        return subgoal.squeeze()

    def gp_mean_subgoal(self, state, goal, to_numpy=True, max_var_ratio=None):
        """GP predictive mean mu_*(s, G) (Eq. 13) in subgoal coordinates, or None before the GP is fitted, or
        when max_var_ratio is given and the predictive variance exceeds that fraction of the prior variance."""
        if not self.gp_ready():
            return None
        state = get_tensor(state)
        goal = get_tensor(goal)
        try:
            with torch.no_grad():
                mean, variance = self.gp.predict(self.gp_input(state, goal))
                prior = self.gp.prior_variance()
        except GPNumericalError:
            self.gp_failures += 1
            return None
        if not torch.isfinite(mean).all():
            return None
        if max_var_ratio is not None and bool((variance > max_var_ratio * prior).any()):
            return None
        subgoal = self.denormalize_subgoal(mean.float().clamp(-1.0, 1.0))
        if to_numpy:
            return subgoal.cpu().data.numpy().squeeze()
        return subgoal.squeeze()

    def select_subgoal(self, state, goal, to_numpy=True, record=True):
        """Subgoal selection of Eq. 15: mu_*(s, G) with probability epsilon where the GP is confident (predictive
        variance at most gp_select_var times the prior variance), otherwise g ~ pi_h(g | s, G).

        record: count the decision in the selection statistics (training rollouts).
        """
        if record:
            self.n_decisions += 1
        if self.epsilon > 0 and np.random.rand() < self.epsilon:
            subgoal = self.gp_mean_subgoal(state, goal, to_numpy, max_var_ratio=self.gp_select_var)
            if subgoal is not None:
                if record:
                    self.n_gp_selected += 1
                return subgoal
        return self.sample_goal(state, goal, to_numpy)

    def pop_selection_stats(self):
        stats = (self.n_gp_selected, self.n_decisions)
        self.n_gp_selected, self.n_decisions = 0, 0
        return stats

    # ------------------------------------------------------------------ GP data

    def observe_transition(self, transition):
        """Record a stored high-level transition as GP data (gp_target='achieved'): the input (state, final goal)
        and the subgoal it reached, held back until end_episode() gives the outcome of the episode."""
        if self.gp_data is None or len(transition['actions_seq']) == 0:
            return
        ag0 = np.asarray(transition['achieved_goal'], dtype=np.float64)
        ag1 = np.asarray(transition['achieved_goal_seq'][-1], dtype=np.float64)
        reached = (ag1 if self.absolute_goal else ag1 - ag0)[:self.action_dim]
        with torch.no_grad():
            inp = self.gp_input(get_tensor(np.asarray(transition['state'], dtype=np.float64)),
                                get_tensor(np.asarray(transition['goal'], dtype=np.float64)))
            target = self.normalize_subgoal(get_tensor(reached))
        self.gp_data.hold(inp.squeeze(0), target.squeeze(0))

    def end_episode(self, success):
        """Store the GP data of the episode that just ended, flagged with whether it reached the goal."""
        if self.gp_data is not None:
            self.gp_data.end_episode(success)

    def _gp_batch(self, n, inputs, y_target):
        """Data of one GP update: (inputs, targets, from successful episodes only), or None while there is not
        enough GP data: gp_min_data pairs of successful episodes (gp_success) or of any episodes.
        gp_target='relabel': the relabelled minibatch of the policy update."""
        if self.gp_data is None:
            return inputs, y_target, False
        available = self.gp_data.n_success() if self.gp_success else len(self.gp_data)
        if available < self.gp_min_data:
            return None
        return self.gp_data.sample(n, self.gp_success, self.gp_min_data)

    # ------------------------------------------------------------------ losses

    @staticmethod
    def gp_loss(gen_norm, mean, variance):
        """L_gp of Eq. 30: -log N(g | mu_*(s, G), sigma_*^2 I) of the generated subgoals, averaged over the batch.

        The gradient with respect to the policy parameters is
        ((g - mu_*) / sigma_*^2)^T dg/dtheta_h (Proposition 3.2), divided by the batch size.
        """
        g = gen_norm.to(mean.dtype)
        nll = 0.5 * (g - mean) ** 2 / variance[:, None] + 0.5 * (_LOG_2PI + torch.log(variance))[:, None]
        return nll.sum(1).mean().to(gen_norm.dtype)

    def _initialize_gp(self, replay_buffer, pool_size=2048):
        """Initialise the GP from a pool of GP data (or of high-level transitions, subgoals as stored)."""
        if self.gp_data is not None:
            inputs, targets, _ = self.gp_data.sample(pool_size, self.gp_success, self.gp_min_data, distinct=True)
        else:
            x, _, _, _, g, sg = replay_buffer.sample(min(len(replay_buffer), pool_size))[:6]
            with torch.no_grad():
                inputs = self.gp_input(get_tensor(x), get_tensor(g))
                targets = self.normalize_subgoal(get_tensor(sg))
        self.gp.initialize(inputs, targets)

    def gp_step(self, inputs, y_target):
        """One update of the GP: input statistics, natural-gradient step on q, Adam step on the hyperparameters."""
        try:
            self.gp.update_normalization(inputs)
            self.gp.natural_gradient_step(inputs, y_target, min(1.0, inputs.shape[0] / self.gp.memory))
            loss = self.gp.expected_nll(inputs, y_target)
        except GPNumericalError:
            self.gp_failures += 1
            return None
        if not torch.isfinite(loss):
            self.gp_failures += 1
            return None
        self.gp_optimizer.zero_grad()
        loss.backward()
        self.gp_optimizer.step()
        self.gp.num_updates += 1
        return loss.item()

    def landmark_losses(self, x, ag, g, state, achieved_goal, gen_subgoal, a_net, r_margin,
                        controller_policy, controller_replay_buffer, novelty_pq):
        """Adjacency (HRAC) and landmark (HIGL) losses on the generated subgoals, as in Manager.train."""
        scaled_norm_direction = var(torch.zeros(self.action_dim))
        gen_abs = gen_subgoal if self.absolute_goal else achieved_goal + gen_subgoal
        goal_loss = torch.clamp(F.pairwise_distance(a_net(achieved_goal), a_net(gen_abs)) - r_margin, min=0.).mean()

        if self.planner is None:  # Planner not ready: dummy landmarks
            selected_landmark = torch.ones(len(state), self.action_dim).to(device) * float("inf")
        else:
            selected_landmark = self.planner(cur_obs=x,
                                             cur_ag=ag,
                                             final_goal=g,
                                             agent=controller_policy,
                                             replay_buffer=controller_replay_buffer,
                                             novelty_pq=novelty_pq)
            if self.automatic_delta_pseudo:
                ag2sel = np.linalg.norm(selected_landmark.cpu().numpy() - ag, axis=1).mean()
                self.set_delta(ag2sel)

        if self.no_pseudo_landmark:
            selected_landmark[selected_landmark == float('inf')] = achieved_goal[selected_landmark == float('inf')]
            batch_landmarks = selected_landmark.clone()
        else:
            batch_landmarks, scaled_norm_direction = self.get_pseudo_landmark(achieved_goal, selected_landmark)
        ld_loss = torch.clamp(F.pairwise_distance(a_net(batch_landmarks), a_net(gen_abs)) - r_margin, min=0.).mean()
        return goal_loss, ld_loss, scaled_norm_direction

    # ------------------------------------------------------------------ balancing and monitoring

    def _ratios(self):
        return {'dpg': self.eta, 'gp': self.psi * self.gp_confidence, 'ld': self.ld_ratio}

    @torch.no_grad()
    def _update_gp_confidence(self, inputs, targets, stats):
        """Confidence of the GP: the R^2 of its predictive mean on a minibatch of its data, clipped to [0, 1]."""
        try:
            mean, _ = self.gp.predict(inputs)
        except GPNumericalError:
            return
        self.gp_confidence = min(1.0, max(0.0, _r2(targets, mean)))
        stats['gp_confidence'] = self.gp_confidence
        stats['gp_confidence_measured'] = 1.0

    def _actor_step(self, terms, measure, stats):
        """One optimiser step on sum_k w_k L_k with the balancer weights; returns the weighted loss.

        On measurement steps the gradient of every term is computed separately: the
        balancer is updated with their norms, the step uses their weighted sum and the
        monitoring statistics are recorded.
        """
        ratios = self._ratios()
        names = ['dm'] + [k for k in terms if k != 'dm' and ratios[k] > 0]
        term_ratios = {k: ratios[k] for k in names if k != 'dm'}
        params = [p for p in self.actor.parameters() if p.requires_grad]
        if measure or not self.balancer.ready(names):
            grads = OrderedDict()
            for k in names:
                parts = torch.autograd.grad(terms[k], params, retain_graph=True, allow_unused=True)
                grads[k] = torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                                      for g, p in zip(parts, params)])
            self.balancer.update({k: v.norm().item() for k, v in grads.items()})
            weights = self.balancer.weights(term_ratios)
            total = sum(weights[k] * grads[k] for k in names)
            self.actor_optimizer.zero_grad()
            offset = 0
            for p in params:
                n = p.numel()
                p.grad = total[offset:offset + n].view_as(p).clone()
                offset += n
            self.actor_optimizer.step()
            self._record_gradients(grads, weights, stats)
        else:
            weights = self.balancer.weights(term_ratios)
            loss = sum(weights[k] * terms[k] for k in names)
            self.actor_optimizer.zero_grad()
            loss.backward()
            self.actor_optimizer.step()
        return sum(weights[k] * terms[k].item() for k in names)

    def _record_gradients(self, grads, weights, stats):
        contrib = {k: weights[k] * g for k, g in grads.items()}
        norms = {k: v.norm().item() for k, v in contrib.items()}
        total = sum(norms.values())
        for k in contrib:
            stats['gnorm_' + k] += norms[k]
            stats['share_' + k] += norms[k] / total if total > 0 else 0.0
            stats['n_grad_' + k] += 1
            if k != 'dm':
                stats['weight_' + k] += weights[k]
        for a, b in self.COSINE_PAIRS:
            if a in contrib and b in contrib:
                va, vb = contrib[a], contrib[b]
                stats['cos_{}_{}'.format(a, b)] += (va @ vb / (va.norm() * vb.norm()).clamp_min(1e-12)).item()
                stats['n_cos_{}_{}'.format(a, b)] += 1

    @torch.no_grad()
    def _monitor_gp(self, inputs, y_target, stats):
        """Fit of the GP to a fresh minibatch before it is used: R^2 and posterior/prior variance ratio."""
        if not self.gp_ready():
            return
        try:
            mean, variance = self.gp.predict(inputs)
        except GPNumericalError:
            return
        stats['gp_r2'] = _r2(y_target, mean)
        stats['gp_var_ratio'] = (variance.mean() / self.gp.prior_variance()).item()
        stats['gp_monitored'] = 1.0

    @torch.no_grad()
    def _monitor_gp_mean(self, state, goal, gp_inputs, q, stats):
        """The GP-mean subgoal of Eq. 15 on the policy minibatch: its critic value relative to the policy's
        subgoal, and its size in the normalised space."""
        try:
            mean, _ = self.gp.predict(gp_inputs)
        except GPNumericalError:
            return
        mu = mean.float().clamp(-1.0, 1.0)
        q_mu = self.critic.Q1(state, goal, self.denormalize_subgoal(mu))
        stats['gp_q_gain'] = (q_mu - q.detach()).mean().item()
        stats['gp_mean_norm'] = mu.norm(dim=1).mean().item()
        stats['gp_mean_monitored'] = 1.0

    @torch.no_grad()
    def _monitor_policy(self, state, goal, y_target, q, stats, n_states=16, n_samples=8):
        """Spread of repeated diffusion samples relative to the spread of the relabelled subgoals, and |Q|."""
        n = min(n_states, state.shape[0])
        s = state[:n].repeat_interleave(n_samples, 0)
        g = goal[:n].repeat_interleave(n_samples, 0)
        samples = self.actor.actor(s, g).view(n, n_samples, -1)
        stats['sample_std_ratio'] = (samples.std(1).mean() / y_target.std(0).mean().clamp_min(1e-6)).item()
        stats['q_abs_mean'] = q.detach().abs().mean().item()
        stats['policy_monitored'] = 1.0

    # ------------------------------------------------------------------ training

    def train(self,
              algo,
              controller_policy,
              replay_buffer,
              controller_replay_buffer,
              iterations,
              batch_size=100,
              discount=0.99,
              tau=0.005,
              a_net=None,
              r_margin=None,
              total_timesteps=None,
              novelty_pq=None,
              writer=None,
              ):
        stats = defaultdict(float)
        avg_scaled_norm_direction = var(torch.zeros(self.action_dim))
        lo = self.goal_offset - self.actor.scale
        hi = self.goal_offset + self.actor.scale

        if a_net is not None and self.planner is None and total_timesteps is not None \
                and total_timesteps >= self.planner_start_step:
            self.init_planner()

        for it in range(iterations):
            x, y, ag, ag_next, g, sgorig, r, d, xobs_seq, a_seq, ag_seq = replay_buffer.sample(batch_size)

            # Relabel subgoals to maximise the likelihood of the low-level actions (Eq. 7).
            if self.correction and not self.absolute_goal:
                sg = self.off_policy_corrections(controller_policy, batch_size, sgorig, xobs_seq, a_seq, ag_seq)
            else:
                sg = sgorig

            state = get_tensor(x)
            next_state = get_tensor(y)
            achieved_goal = get_tensor(ag)
            goal = get_tensor(g)
            subgoal = get_tensor(sg)
            reward = get_tensor(r)
            not_done = get_tensor(1 - d)

            # ---- Critic Q_h: TD3 with target policy smoothing ----
            with torch.no_grad():
                noise = (torch.randn_like(subgoal) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
                next_action = self.actor_target(next_state, goal) + noise
                next_action = torch.max(torch.min(next_action, hi), lo)
                target_Q1, target_Q2 = self.critic_target(next_state, goal, next_action)
                target_Q = reward + not_done * discount * torch.min(target_Q1, target_Q2)

            current_Q1, current_Q2 = self.critic(state, goal, subgoal)
            critic_loss = self.criterion(current_Q1, target_Q) + self.criterion(current_Q2, target_Q)
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            self.critic_optimizer.step()

            # Relabelled subgoals in the normalised space: targets of L_dm.
            y_target = self.normalize_subgoal(subgoal)
            gp_inputs = self.gp_input(state, goal)

            # ---- GP: natural-gradient step on q, Adam step on the hyperparameters (Sec. 3.2, A.3) ----
            gp_ready = False
            gp_batch = self._gp_batch(batch_size, gp_inputs, y_target) if self.use_gp else None
            if gp_batch is not None:
                gp_x, gp_y, from_success = gp_batch
                if not bool(self.gp.initialized):
                    self._initialize_gp(replay_buffer)
                if it == 0:
                    self._monitor_gp(gp_x, gp_y, stats)
                    stats['gp_success_batch'] = float(from_success)
                gp_nll = self.gp_step(gp_x, gp_y)
                if gp_nll is not None:
                    stats['gp_nll'] += gp_nll
                    stats['n_gp_steps'] += 1
                    gp_ready = True
                    if it == 0:
                        self._update_gp_confidence(gp_x, gp_y, stats)

            # ---- High-level policy: L_dm, L_dpg, L_gp and the landmark loss, balanced ----
            gen_norm = self.actor.actor(state, goal)       # g^0 of the reverse chain (Eq. 3), differentiable
            gen_subgoal = self.denormalize_subgoal(gen_norm)
            q = self.critic.Q1(state, goal, gen_subgoal)
            terms = OrderedDict()
            terms['dm'] = self.actor.actor.loss(y_target, state, goal)   # Eqs. 5-6
            terms['dpg'] = -q.mean()                                     # Eq. 8, through the reverse chain

            # L_gp (Eq. 30): NLL of the generated subgoals under the GP predictive distribution.
            if gp_ready and self.psi > 0:
                try:
                    with torch.no_grad():
                        gp_mean, gp_var = self.gp.predict(gp_inputs)
                    if torch.isfinite(gp_mean).all() and torch.isfinite(gp_var).all():
                        terms['gp'] = self.gp_loss(gen_norm, gp_mean, gp_var)
                        stats['gp_loss'] += terms['gp'].item()
                        stats['gp_pred_std'] += gp_var.sqrt().mean().item()
                        stats['gp_mean_gap'] += (gen_norm.detach().double() - gp_mean).abs().mean().item()
                        stats['n_gp_loss'] += 1
                    else:
                        self.gp_failures += 1
                except GPNumericalError:
                    self.gp_failures += 1

            # Landmark-guided loss of the HIGL framework.
            if a_net is not None:
                goal_loss, ld_loss, scaled_norm_direction = self.landmark_losses(
                    x, ag, g, state, achieved_goal, gen_subgoal, a_net, r_margin,
                    controller_policy, controller_replay_buffer, novelty_pq)
                terms['ld'] = ld_loss
                stats['goal_loss'] += goal_loss.item()
                stats['ld_loss'] += ld_loss.item()
                avg_scaled_norm_direction += scaled_norm_direction

            if it == 0:
                self._monitor_policy(state, goal, y_target, q, stats)
                if gp_ready:
                    self._monitor_gp_mean(state, goal, gp_inputs, q, stats)
            actor_loss = self._actor_step(terms, it % self.balance_every == 0, stats)

            stats['actor_loss'] += actor_loss
            stats['critic_loss'] += critic_loss.item()
            stats['dm_loss'] += terms['dm'].item()
            stats['dpg_loss'] += terms['dpg'].item()

            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)
            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

        n = max(iterations, 1)
        if writer is not None and total_timesteps is not None:
            self._write_scalars(writer, stats, n, total_timesteps)

        return stats['actor_loss'] / n, \
            stats['critic_loss'] / n, \
            stats['goal_loss'] / n, \
            stats['ld_loss'] / n, \
            avg_scaled_norm_direction / n

    def _write_scalars(self, writer, stats, n, step):
        writer.add_scalar("hidi/dm_loss", stats['dm_loss'] / n, step)
        writer.add_scalar("hidi/dpg_loss", stats['dpg_loss'] / n, step)
        if stats['n_gp_loss'] > 0:
            k = stats['n_gp_loss']
            writer.add_scalar("hidi/gp_loss", stats['gp_loss'] / k, step)
            writer.add_scalar("hidi/gp_pred_std", stats['gp_pred_std'] / k, step)
            writer.add_scalar("hidi/gp_mean_gap", stats['gp_mean_gap'] / k, step)
        if stats['n_gp_steps'] > 0:
            writer.add_scalar("hidi/gp_nll", stats['gp_nll'] / stats['n_gp_steps'], step)
        if self.use_gp and bool(self.gp.initialized):
            signal_var, lengthscale, noise_var = self.gp.hyperparameters()
            writer.add_scalar("hidi/gp_signal_var", signal_var.item(), step)
            writer.add_scalar("hidi/gp_lengthscale", lengthscale.median().item(), step)
            writer.add_scalar("hidi/gp_lengthscale_min", lengthscale.min().item(), step)
            writer.add_scalar("hidi/gp_noise_var", noise_var.item(), step)
            writer.add_scalar("hidi/gp_failures", self.gp_failures, step)
        if stats['gp_monitored']:
            writer.add_scalar("hidi/gp_r2", stats['gp_r2'], step)
            writer.add_scalar("hidi/gp_var_ratio", stats['gp_var_ratio'], step)
        if stats['policy_monitored']:
            writer.add_scalar("hidi/sample_std_ratio", stats['sample_std_ratio'], step)
            writer.add_scalar("hidi/q_abs_mean", stats['q_abs_mean'], step)
        if stats['gp_confidence_measured']:
            writer.add_scalar("hidi/gp_confidence", stats['gp_confidence'], step)
        if stats['gp_mean_monitored']:
            writer.add_scalar("hidi/gp_q_gain", stats['gp_q_gain'], step)
            writer.add_scalar("hidi/gp_mean_norm", stats['gp_mean_norm'], step)
        if self.gp_data is not None:
            writer.add_scalar("hidi/gp_data_size", len(self.gp_data), step)
            writer.add_scalar("hidi/gp_data_success", self.gp_data.success_fraction(), step)
            if stats['gp_monitored']:
                writer.add_scalar("hidi/gp_success_batch", stats['gp_success_batch'], step)
        for k in GradientBalancer.NAMES:
            m = stats['n_grad_' + k]
            if m > 0:
                writer.add_scalar("hidi/gnorm_" + k, stats['gnorm_' + k] / m, step)
                writer.add_scalar("hidi/share_" + k, stats['share_' + k] / m, step)
                if k != 'dm':
                    writer.add_scalar("hidi/weight_" + k, stats['weight_' + k] / m, step)
        for a, b in self.COSINE_PAIRS:
            m = stats['n_cos_{}_{}'.format(a, b)]
            if m > 0:
                writer.add_scalar("hidi/cos_{}_{}".format(a, b), stats['cos_{}_{}'.format(a, b)] / m, step)

    # ------------------------------------------------------------------ checkpoints

    def _gp_path(self, dir, env_name, algo, version, seed):
        return "{}/{}_{}_{}_{}_ManagerGP.pth".format(dir, env_name, algo, version, seed)

    def save(self, dir, env_name, algo, version, seed):
        super().save(dir, env_name, algo, version, seed)
        torch.save({'gp': self.gp.state_dict(), 'gp_optimizer': self.gp_optimizer.state_dict(),
                    'balancer': self.balancer.state_dict(),
                    'gp_data': self.gp_data.state_dict() if self.gp_data is not None else None},
                   self._gp_path(dir, env_name, algo, version, seed))

    def load(self, dir, env_name, algo, version, seed):
        super().load(dir, env_name, algo, version, seed)
        state = torch.load(self._gp_path(dir, env_name, algo, version, seed), map_location=device)
        self.gp.load_state_dict(state['gp'])
        self.gp_optimizer.load_state_dict(state['gp_optimizer'])
        self.balancer.load_state_dict(state['balancer'])
        if self.gp_data is not None and state.get('gp_data') is not None:
            self.gp_data.load_state_dict(state['gp_data'])
