"""Safety layer: plain code between the agent and the microgrid.

It takes the powers the agent asked for and, if they would push the transformer
above its limit, changes them as little as needed:
  1. discharge the battery more (or charge it less);
  2. then reduce EV charging, starting with the EV that has the most slack
     (largest laxity = spare time before it must charge at full power).
If the house load alone exceeds the limit, the result is the best it can do.
For export overload (big PV surplus) it charges the battery more.
The same function is used in the env (config safety.enabled) and in deployment.
"""
from __future__ import annotations

import numpy as np

TOL = 1e-9


def project_action(p_ev: np.ndarray, p_bat: float, house_kw: float, pv_kw: float, p_limit_kw: float,
                   bat_ch_max: float, bat_dis_max: float, laxity_h: np.ndarray) -> tuple[np.ndarray, float, bool]:
    p_ev = np.asarray(p_ev, dtype=float).copy()
    p_grid = p_ev.sum() + house_kw + p_bat - pv_kw
    changed = False

    excess = p_grid - p_limit_kw
    if excess > TOL:
        new_bat = max(p_bat - excess, -bat_dis_max)
        if new_bat < p_bat - TOL:
            excess -= p_bat - new_bat
            p_bat, changed = new_bat, True
        for i in np.argsort(-np.asarray(laxity_h), kind="stable"):
            if excess <= TOL:
                break
            cut = min(p_ev[i], excess)
            if cut > TOL:
                p_ev[i] -= cut
                excess -= cut
                changed = True
    elif -p_grid - p_limit_kw > TOL:
        deficit = -p_grid - p_limit_kw
        new_bat = min(p_bat + deficit, bat_ch_max)
        if new_bat > p_bat + TOL:
            p_bat, changed = new_bat, True
    return p_ev, float(p_bat), changed
