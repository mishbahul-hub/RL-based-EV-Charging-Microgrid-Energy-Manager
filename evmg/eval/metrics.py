"""Run a controller through one episode and summarise it with the report metrics."""
from __future__ import annotations

import numpy as np

from evmg.baselines.base import Policy


def run_episode(env, policy: Policy, date: str) -> dict:
    obs, _ = env.reset(options={"date": date})
    policy.reset(env)
    done, ret = False, 0.0
    while not done:
        obs, r, done, _, _ = env.step(policy.act(obs, env))
        ret += r
    return summarize(env, ret)


def summarize(env, ret: float) -> dict:
    L, c, dt = env.log, env.cfg, env.dt
    required = float(env.sess.energy.sum())
    unmet = float(L["unmet_kwh"].sum())
    pv_total = float(L["pv"].sum() * dt)
    export = float(np.maximum(-L["p_grid"], 0).sum() * dt)
    cap = c.battery.capacity_kwh if env.has_bat else 1.0
    return {
        "date": env.day.date,
        "return": ret,
        "cost_inr": float(L["cost"].sum()),
        "peak_loading_pct": float(L["loading"].max()),
        "overload_steps": int((L["overload_kwh"] > 1e-9).sum()),
        "overload_kwh": float(L["overload_kwh"].sum()),
        "ev_required_kwh": required,
        "ev_unmet_kwh": unmet,
        "ev_delivered_pct": 100.0 * (required - unmet) / required if required > 0 else 100.0,
        "pv_kwh": pv_total,
        "pv_self_consumption_pct": 100.0 * (pv_total - export) / pv_total if pv_total > 0 else 100.0,
        "grid_import_kwh": float(np.maximum(L["p_grid"], 0).sum() * dt),
        "battery_cycles": float(L["bat_kwh"].sum() / (2 * cap)) if env.has_bat else 0.0,
        "n_sessions": int(len(env.sess.energy)),
        "n_rejected": int(env.sess.n_rejected),
        "safety_steps": int(L["safety"].sum()),
    }
