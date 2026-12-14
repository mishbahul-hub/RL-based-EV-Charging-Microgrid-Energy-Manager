"""Perfect-foresight LP optimum (PuLP 4 + HiGHS).

Given the whole day in advance (prices, PV, house load, every EV's arrival,
departure and energy), it minimises exactly the quantity the RL reward
penalises:

  sum_t [ price*import - export_price*export ]*dt          energy cost
  + lambda_overload * sum_t over_t*dt                      kWh above the transformer limit
  + lambda_unmet    * sum_j unmet_j                        kWh missing at departure
  + lambda_battery  * sum_t (ch_t + dis_t)*dt              battery throughput

subject to the env's physics (power limits, SoC dynamics and bounds, power
balance). No real controller can know the future, so this is the upper bound.
The schedule is replayed through env.step, so its metrics come from the same
code as every other method.
"""
from __future__ import annotations

import numpy as np
import pulp

from evmg.baselines.base import Policy, power_to_action


def solve_day(env, time_limit: int = 60) -> dict:
    c, dt, T = env.cfg, env.dt, env.T
    S = env.sess
    price, house, pv = env.day.price[:T], env.house[:T], env.pv[:T]
    r = c.reward
    lam_over = r.lambda_overload if c.transformer.enforce else 0.0

    m = pulp.LpProblem("microgrid_day", pulp.LpMinimize)
    p = {(j, t): m.add_variable(f"p_{j}_{t}", lowBound=0, upBound=c.ev.p_max_kw)
         for j in range(len(S.energy)) for t in range(S.arr[j], S.dep[j])}
    unmet = [m.add_variable(f"unmet_{j}", lowBound=0) for j in range(len(S.energy))]
    imp = [m.add_variable(f"imp_{t}", lowBound=0) for t in range(T)]
    exp = [m.add_variable(f"exp_{t}", lowBound=0) for t in range(T)]
    over = [m.add_variable(f"over_{t}", lowBound=0) for t in range(T)]
    if env.has_bat:
        b = c.battery
        ch = [m.add_variable(f"ch_{t}", lowBound=0, upBound=b.p_max_kw) for t in range(T)]
        dis = [m.add_variable(f"dis_{t}", lowBound=0, upBound=b.p_max_kw) for t in range(T)]
        soc = [m.add_variable(f"soc_{t}", lowBound=b.soc_min, upBound=b.soc_max) for t in range(T + 1)]
        m += soc[0] == env.soc
    else:
        ch = dis = [0.0] * T

    for j, e in enumerate(S.energy):
        m += pulp.lpSum(c.ev.eta * p[j, t] * dt for t in range(S.arr[j], S.dep[j])) + unmet[j] == float(e)
    for t in range(T):
        ev_t = pulp.lpSum(p[j, t] for j in range(len(S.energy)) if S.arr[j] <= t < S.dep[j])
        m += imp[t] - exp[t] == ev_t + float(house[t]) + ch[t] - dis[t] - float(pv[t])
        m += over[t] >= imp[t] - env.p_limit
        m += over[t] >= exp[t] - env.p_limit
        if env.has_bat:
            m += soc[t + 1] == soc[t] + (b.eta_ch * ch[t] - dis[t] / b.eta_dis) * dt / b.capacity_kwh

    m += (pulp.lpSum((float(price[t]) * imp[t] - c.grid.export_price * exp[t]) * dt for t in range(T))
          + lam_over * pulp.lpSum(over[t] * dt for t in range(T))
          + r.lambda_unmet * pulp.lpSum(unmet)
          + (r.lambda_battery * pulp.lpSum((ch[t] + dis[t]) * dt for t in range(T)) if env.has_bat else 0))

    stats = m.solve(pulp.HiGHS(msg=False, timeLimit=time_limit))
    if stats.status != pulp.LpSolveStatus.Optimal:
        raise RuntimeError(f"LP not optimal on {env.day.date}: {stats.status}")

    sched = np.zeros((len(S.energy), T))
    for (j, t), v in p.items():
        sched[j, t] = v.value() or 0.0
    p_bat = np.array([(ch[t].value() or 0.0) - (dis[t].value() or 0.0) for t in range(T)]) if env.has_bat else np.zeros(T)
    return {"p_sess": sched, "p_bat": p_bat, "objective": pulp.value(m.objective),
            "unmet": np.array([u.value() or 0.0 for u in unmet])}


class LPPolicy(Policy):
    name = "lp"

    def __init__(self, time_limit: int = 60):
        self.time_limit = time_limit

    def reset(self, env):
        self.sol = solve_day(env, self.time_limit)

    def act(self, obs, env):
        t = env.t
        p_ev = np.zeros(env.n)
        for s in range(env.n):
            j = env.slot_sess[s]
            if j >= 0:
                p_ev[s] = self.sol["p_sess"][j, t]
        return power_to_action(env, p_ev, self.sol["p_bat"][t])
