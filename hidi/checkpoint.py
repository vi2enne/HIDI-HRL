"""Save and restore the complete training state, so that a run continues in a new job.

A checkpoint is written at an episode boundary. It holds the networks, optimisers, GP,
replay buffers (with their original dtypes), adjacency and landmark structures, counters and
the states of every random-number generator, those of the environment included. A resumed run
continues exactly as an uninterrupted one would, up to the nondeterminism of GPU kernels.
"""
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn

CHECKPOINT = "checkpoint.pt"
COMPLETE = "COMPLETE"


def torch_state(obj):
    """State dicts of every network and optimiser held as an attribute of obj."""
    return {name: value.state_dict() for name, value in vars(obj).items()
            if isinstance(value, (nn.Module, torch.optim.Optimizer))}


def load_torch_state(obj, state):
    for name, value in state.items():
        getattr(obj, name).load_state_dict(value)


def rng_state():
    state = {'numpy': np.random.get_state(), 'python': random.getstate(), 'torch': torch.get_rng_state()}
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state):
    np.random.set_state(state['numpy'])
    random.setstate(state['python'])
    # Generator states must be CPU byte tensors; loading with map_location may have moved them.
    torch.set_rng_state(state['torch'].cpu())
    if 'cuda' in state and torch.cuda.is_available() and len(state['cuda']) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


def save(directory, state):
    """Write atomically: a killed job leaves either the previous or the new checkpoint, never a torn file."""
    os.makedirs(directory, exist_ok=True)
    final = os.path.join(directory, CHECKPOINT)
    tmp = "{}.tmp.{}.{}".format(final, os.getpid(), int(time.time() * 1e6))
    torch.save(state, tmp)
    os.replace(tmp, final)
    with open(os.path.join(directory, "progress.json"), "w") as f:
        json.dump({'total_timesteps': int(state['total_timesteps']), 'episode_num': int(state['episode_num']),
                   'saved_at': time.strftime('%Y-%m-%d %H:%M:%S %Z')}, f)


def load(directory, device):
    path = os.path.join(directory, CHECKPOINT)
    if not os.path.exists(path):
        return None
    return torch.load(path, map_location=device, weights_only=False)


def is_complete(directory):
    return directory is not None and os.path.exists(os.path.join(directory, COMPLETE))


def mark_complete(directory, summary):
    """Record that the run reached --max_timesteps; a later --resume then exits immediately."""
    os.makedirs(directory, exist_ok=True)  # a run that finished within one job has not saved a checkpoint yet
    with open(os.path.join(directory, COMPLETE), "w") as f:
        json.dump(summary, f)


# ---------------------------------------------------------------------- environment random number generators

def _env_parts(env):
    """The objects of an environment's wrapper chain, in a fixed (breadth-first) order."""
    parts, seen, queue = [], set(), [env]
    while queue:
        obj = queue.pop(0)
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        parts.append(obj)
        for name in ('env', 'base_env', 'wrapped_env'):
            queue.append(getattr(obj, name, None))
    return parts


def env_generators(env):
    """Every numpy RandomState of the environment: those of the wrappers, the simulated models and the spaces.

    env.seed() does not reach all of them: the maze environments seed only the
    maze, not the robot model whose reset noise uses its own generator.
    """
    generators = []
    for obj in _env_parts(env):
        for owner in (obj, getattr(obj, 'action_space', None), getattr(obj, 'observation_space', None)):
            rs = getattr(owner, 'np_random', None) if owner is not None else None
            if isinstance(rs, np.random.RandomState) and all(rs is not g for g in generators):
                generators.append(rs)
    return generators


def seed_env(env, seed):
    """Seed the environment and every generator it holds (distinct streams), so that a run depends only on seed."""
    env.seed(seed)
    for i, rs in enumerate(env_generators(env)):
        rs.seed((seed + 7919 * (i + 1)) % (2 ** 32))


def env_rng_state(env):
    return [rs.get_state() for rs in env_generators(env)]


def set_env_rng_state(env, states):
    generators = env_generators(env)
    if len(generators) != len(states):
        raise ValueError("the environment has {} generators, the checkpoint {}".format(len(generators), len(states)))
    for rs, state in zip(generators, states):
        rs.set_state(state)
