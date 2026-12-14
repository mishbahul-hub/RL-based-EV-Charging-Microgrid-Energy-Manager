"""Evaluate every method on the same test days.

  python -m evmg.eval.evaluate --config configs/full.yaml
  python -m evmg.eval.evaluate --config configs/full.yaml --runs "runs/sac_full_s*" "runs/ppo_full_s*" --with-safety

Writes results/<config name>/:
  metrics.csv           one row per (method, seed, test day)
  trajectories/*.npz    full step-by-step logs of a typical test day (for the 24-h plots)
  summary.md / .tex     the results table (see report.py)
  *.png                 figures (see plots.py)
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from evmg.baselines.base import RandomPolicy
from evmg.baselines.lp_optimal import LPPolicy
from evmg.baselines.rule_based import RuleBasedPolicy
from evmg.baselines.uncontrolled import UncontrolledPolicy
from evmg.config import load_config, resolve
from evmg.env.microgrid_env import MicrogridEnv
from evmg.eval.metrics import run_episode

BASELINES = {"uncontrolled": UncontrolledPolicy, "rule": RuleBasedPolicy, "lp": LPPolicy, "random": RandomPolicy}


def typical_day(df: pd.DataFrame) -> str:
    """The test day whose uncontrolled cost is the median: a fair 'typical day' for plots."""
    unc = df[df.method == "uncontrolled"].set_index("date")["cost_inr"]
    return str((unc - unc.median()).abs().idxmin())


def evaluate(config: str, methods: list[str], run_patterns: list[str], split: str = "test",
             with_safety: bool = False, pf_days: int = 5, out: str | None = None, max_days: int | None = None):
    cfg = load_config(config)
    out_dir = resolve(out) if out else resolve("results") / cfg.name
    (out_dir / "trajectories").mkdir(parents=True, exist_ok=True)

    # (label, seed, policy, env) for every controller
    controllers = []
    env = MicrogridEnv(cfg, split=split)
    for m in methods:
        controllers.append((m, 0, BASELINES[m](), env))
    run_dirs = sorted({d for pat in run_patterns for d in glob.glob(str(resolve(pat)))})
    if run_dirs:
        from evmg.agents.policies import SB3Policy
    for d in run_dirs:
        variants = [False, True] if with_safety else [False]
        for safe in variants:
            pol = SB3Policy(d, safety=safe)
            if pol.cfg.name != cfg.name:
                print(f"skip {d}: trained on config '{pol.cfg.name}', not '{cfg.name}'")
                break
            label = pol.name + ("+safety" if safe else "")
            controllers.append((label, pol.seed, pol, MicrogridEnv(pol.cfg, split=split, data=env.data)))

    dates = env.dates[:max_days] if max_days else env.dates
    rows = []
    for label, seed, pol, e in controllers:
        for d in tqdm(dates, desc=f"{label} s{seed}", leave=False):
            r = run_episode(e, pol, d)
            rows.append({"method": label, "seed": seed, **r})
    df = pd.DataFrame(rows)

    # step-by-step logs of a typical day + pandapower on a few days (first seed of each method)
    day = typical_day(df) if "uncontrolled" in methods else dates[0]
    pf_dates = dates[:pf_days]
    pf_rows = []
    seen = set()
    for label, seed, pol, e in controllers:
        if label in seen:
            continue
        seen.add(label)
        run_episode(e, pol, day)
        np.savez(out_dir / "trajectories" / f"{label}.npz", date=day, dt=e.dt, start_hour=e.cfg.episode.start_hour,
                 p_limit=e.p_limit, **{k: v for k, v in e.log.items()})
        if pf_days:
            from evmg.env.grid import powerflow_day
            for d in tqdm(pf_dates, desc=f"powerflow {label}", leave=False):
                run_episode(e, pol, d)
                pf = powerflow_day(e.cfg, e.log)
                pf_rows.append({"method": label, "seed": seed, "date": d,
                                "pp_peak_loading_pct": pf["pp_loading"].max(),
                                "pp_overload_steps": int((pf["pp_loading"] > 100).sum()),
                                "pp_min_voltage_pu": pf["pp_vmin"].min()})
    if pf_rows:
        df = df.merge(pd.DataFrame(pf_rows), on=["method", "seed", "date"], how="left")
    df.to_csv(out_dir / "metrics.csv", index=False)
    print(f"wrote {out_dir / 'metrics.csv'} ({len(df)} rows, typical day {day})")
    return df, out_dir


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/full.yaml")
    p.add_argument("--methods", default="uncontrolled,rule,lp", help="comma-separated baselines")
    p.add_argument("--runs", nargs="*", default=[], help="glob patterns of run folders")
    p.add_argument("--split", default="test")
    p.add_argument("--with-safety", action="store_true", help="also evaluate each RL run with the safety layer")
    p.add_argument("--pf-days", type=int, default=5, help="test days to run pandapower load flow on (0 = off)")
    p.add_argument("--max-days", type=int, default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--no-plots", action="store_true")
    a = p.parse_args()
    methods = [m for m in a.methods.split(",") if m]
    df, out_dir = evaluate(a.config, methods, a.runs, a.split, a.with_safety, a.pf_days, a.out, a.max_days)
    from evmg.eval import report
    report.write(df, out_dir)
    if not a.no_plots:
        from evmg.eval import plots
        plots.make_all(df, out_dir, run_dirs=sorted({d for pat in a.runs for d in glob.glob(str(resolve(pat)))}))


if __name__ == "__main__":
    main()
