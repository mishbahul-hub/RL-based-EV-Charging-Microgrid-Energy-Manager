"""Common controller interface.

Every controller (baselines, LP, trained RL agents) implements:
  reset(env)        called after env.reset(); may read the day's data from env
  act(obs, env)     returns an action in the env's [-1, 1] action space
Baselines read the env's state directly (env.remaining, env.laxity_h(), ...);
RL policies use only `obs`, exactly as in training.
"""
from __future__ import annotations

import numpy as np


class Policy:
    name = "policy"

    def reset(self, env) -> None:
        pass

    def act(self, obs: np.ndarray, env) -> np.ndarray:
        raise NotImplementedError


def power_to_action(env, p_ev: np.ndarray, p_bat: float = 0.0) -> np.ndarray:
    """Inverse of env.action_to_power for powers that are already feasible."""
    c = env.cfg
    a_ev = 2.0 * np.asarray(p_ev, dtype=float) / c.ev.p_max_kw - 1.0
    parts = [a_ev]
    if env.has_bat:
        parts.append([p_bat / c.battery.p_max_kw])
    return np.clip(np.concatenate(parts), -1.0, 1.0).astype(np.float32)


class RandomPolicy(Policy):
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def act(self, obs, env):
        return self.rng.uniform(-1, 1, env.action_space.shape).astype(np.float32)
