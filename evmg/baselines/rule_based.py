"""Rule-based controller (simple, industry-style).

EVs, in order of urgency (smallest laxity first):
  * must-charge: if waiting one more step would make the EV miss its target,
    charge at full power (always, even if it overloads the transformer);
  * cheap hours: when the price is in the cheapest 30 % of the day's
    (day-ahead known) prices, charge as much as the transformer headroom allows;
  * solar surplus: otherwise, use PV power that the house does not need.
Battery:
  * charge from PV surplus left after the EVs;
  * in the most expensive 20 % of hours, discharge to cover the local load.
With a 3-band ToD tariff these percentiles are exactly the off-peak and peak bands.
"""
from __future__ import annotations

import numpy as np

from evmg.baselines.base import Policy, power_to_action
from evmg.env import physics


class RuleBasedPolicy(Policy):
    name = "rule"

    def __init__(self, headroom: float = 0.95, cheap_q: float = 0.30, peak_q: float = 0.80):
        self.headroom, self.cheap_q, self.peak_q = headroom, cheap_q, peak_q

    def reset(self, env):
        price = env.day.price[: env.T]
        self.low, self.high = np.quantile(price, self.cheap_q), np.quantile(price, self.peak_q)

    def act(self, obs, env):
        c, t, dt = env.cfg, env.t, env.dt
        caps = physics.ev_power_caps(env.remaining, env.connected, c.ev.p_max_kw, c.ev.eta, dt)
        lax = env.laxity_h()
        house, pv, price = env.house[t], env.pv[t], env.day.price[t]
        limit = self.headroom * env.p_limit
        p_ev = np.zeros(env.n)

        order = np.argsort(np.where(env.connected, lax, np.inf), kind="stable")
        # 1) must-charge EVs
        for i in order:
            if env.connected[i] and lax[i] < dt + 1e-9:
                p_ev[i] = caps[i]
        # 2) cheap hours: fill up to the transformer headroom
        if price <= self.low + 1e-9:
            room = limit - (house - pv) - p_ev.sum()
            for i in order:
                if room <= 0:
                    break
                add = min(caps[i] - p_ev[i], room)
                if add > 0:
                    p_ev[i] += add
                    room -= add
        # 3) solar surplus
        surplus = pv - house - p_ev.sum()
        for i in order:
            if surplus <= 0:
                break
            add = min(caps[i] - p_ev[i], surplus)
            if add > 0:
                p_ev[i] += add
                surplus -= add

        p_bat = 0.0
        if env.has_bat:
            ch_max, dis_max = env.battery_limits()
            if surplus > 0:
                p_bat = min(surplus, ch_max)
            elif price >= self.high - 1e-9:
                p_bat = -min(max(0.0, house + p_ev.sum() - pv), dis_max)
        return power_to_action(env, p_ev, p_bat)
