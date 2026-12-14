"""Uncontrolled charging: every EV charges at full power from the moment it arrives.

The battery stays idle. This is today's situation and shows the problem.
"""
from __future__ import annotations

import numpy as np

from evmg.baselines.base import Policy


class UncontrolledPolicy(Policy):
    name = "uncontrolled"

    def act(self, obs, env):
        a = np.ones(env.action_space.shape, dtype=np.float32)
        if env.has_bat:
            a[-1] = 0.0
        return a
