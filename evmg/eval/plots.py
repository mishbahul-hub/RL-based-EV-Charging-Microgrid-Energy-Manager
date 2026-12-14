"""Figures for the report (matplotlib, PNG).

  training_curves.png  validation reward vs timesteps, mean ± std over seeds (one line per algorithm)
  metrics_bars.png     one panel per metric, one bar per method (± std over seeds)
  day_<date>.png       24-h power flows of a typical test day, one panel per method, price on top
  loading_<date>.png   transformer loading over the same day, one panel per method, 100 % limit line

Colours follow the validated reference palette; there is never a second y-axis.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evmg.eval.report import ORDER, per_seed  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
HOUSE_GRAY, TEXT, TEXT2, GRID = "#b4b4b4", "#191919", "#666666", "#e6e6e6"
ALGO_COLOR = {"sac": BLUE, "ppo": ORANGE}
LABELS = {"uncontrolled": "Uncontrolled", "rule": "Rule-based", "lp": "LP optimum", "random": "Random",
          "sac": "SAC", "ppo": "PPO", "sac+safety": "SAC + safety", "ppo+safety": "PPO + safety"}

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": TEXT2,
    "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "font.size": 9,
    "axes.titlesize": 10, "axes.titleweight": "bold", "lines.linewidth": 2, "legend.frameon": False,
})


def _order(methods) -> list[str]:
    return [m for m in ORDER if m in methods] + [m for m in methods if m not in ORDER]


def training_curves(run_dirs: list[str], out: Path) -> Path | None:
    curves: dict[str, list] = {}
    for d in run_dirs:
        f = Path(d) / "evaluations.npz"
        if not f.exists():
            continue
        algo = json.loads((Path(d) / "run_info.json").read_text())["algo"]
        ev = np.load(f)
        curves.setdefault(algo, []).append((ev["timesteps"], ev["results"].mean(axis=1)))
    if not curves:
        return None
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for algo, runs in curves.items():
        n = min(len(t) for t, _ in runs)
        t = runs[0][0][:n]
        y = np.stack([r[:n] for _, r in runs])
        m, s = y.mean(0), y.std(0)
        c = ALGO_COLOR.get(algo, TEXT2)
        ax.plot(t, m, color=c)
        if len(runs) > 1:
            ax.fill_between(t, m - s, m + s, color=c, alpha=0.18, linewidth=0)
        ax.annotate(f"{algo.upper()} ({len(runs)} seed{'s' * (len(runs) > 1)})", (t[-1], m[-1]),
                    xytext=(4, 0), textcoords="offset points", va="center", color=TEXT, fontsize=8)
    ax.set_xlabel("training timesteps")
    ax.set_ylabel("validation return per day")
    ax.set_title("Learning curves (mean ± std over seeds)", loc="left")
    ax.margins(x=0.12)
    path = out / "training_curves.png"
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


BAR_METRICS = [("cost_inr", "Cost (Rs./day)"), ("peak_loading_pct", "Peak loading (%)"),
               ("overload_steps", "Overload steps/day"), ("ev_delivered_pct", "EV energy delivered (%)"),
               ("pv_self_consumption_pct", "PV self-consumption (%)"), ("battery_cycles", "Battery cycles/day")]


def metric_bars(df: pd.DataFrame, out: Path) -> Path:
    g = per_seed(df)
    methods = _order(g.method.unique())
    mean = g.groupby("method").mean(numeric_only=True).loc[methods]
    std = g.groupby("method").std(numeric_only=True).reindex(methods).fillna(0.0)
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6))
    x = np.arange(len(methods))
    for ax, (col, title) in zip(axes.ravel(), BAR_METRICS):
        ax.bar(x, mean[col], width=0.6, color=BLUE, yerr=std[col], capsize=2,
               error_kw=dict(ecolor=TEXT2, elinewidth=1))
        ax.set_title(title, loc="left")
        ax.set_xticks(x, [LABELS.get(m, m) for m in methods], rotation=30, ha="right")
        ax.grid(axis="x", visible=False)
        if col == "peak_loading_pct":
            ax.axhline(100, color=TEXT2, linestyle="--", linewidth=1)
        lo, hi = mean[col].min(), mean[col].max()
        if col in ("ev_delivered_pct", "pv_self_consumption_pct") and lo > 50:
            ax.set_ylim(max(0, lo - 3 * (hi - lo + 1)), hi + 0.25 * (hi - lo + 1))
        else:
            ax.set_ylim(top=hi * 1.15 if hi > 0 else 1)
        for xi, v in zip(x, mean[col]):
            ax.annotate(f"{v:.1f}" if abs(v) < 100 else f"{v:.0f}", (xi, v), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=7, color=TEXT)
    fig.suptitle(f"Test-day averages per method ({df['date'].nunique()} days)", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    path = out / "metrics_bars.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _load_traj(out: Path) -> dict[str, dict]:
    trajs = {}
    for f in glob.glob(str(out / "trajectories" / "*.npz")):
        trajs[Path(f).stem] = dict(np.load(f, allow_pickle=True))
    return {m: trajs[m] for m in _order(trajs)}


def _hours(tr: dict) -> np.ndarray:
    T = len(tr["house"])
    return float(tr["start_hour"]) + np.arange(T + 1) * float(tr["dt"])


def _hour_ticks(ax, h0: float):
    ticks = np.arange(h0, h0 + 25, 3)
    ax.set_xticks(ticks, [f"{int(t % 24):02d}" for t in ticks])
    ax.set_xlim(h0, h0 + 24)


def _step(y: np.ndarray) -> np.ndarray:
    return np.append(y, y[-1])


def day_plot(out: Path) -> Path | None:
    trajs = _load_traj(out)
    if not trajs:
        return None
    first = next(iter(trajs.values()))
    date, h = str(first["date"]), _hours(first)
    n = len(trajs)
    fig, axes = plt.subplots(n + 1, 1, figsize=(9, 1.2 + 2.0 * n), sharex=True,
                             gridspec_kw=dict(height_ratios=[0.6] + [1] * n))
    ax = axes[0]
    ax.step(h, _step(first["price"]), where="post", color=TEXT2)
    ax.set_ylabel("Rs./kWh")
    ax.set_title(f"Typical test day {date}: ToD price", loc="left")
    ymax = max(max(tr["house"].max() + tr["p_ev_total"].max() + max(tr["p_bat"].max(), 0), tr["pv"].max())
               for tr in trajs.values()) * 1.08
    ymin = min(min(tr["p_bat"].min(), 0) for tr in trajs.values()) * 1.15
    for ax, (m, tr) in zip(axes[1:], trajs.items()):
        house, ev = tr["house"], tr["p_ev_total"]
        ch, dis = np.maximum(tr["p_bat"], 0), np.minimum(tr["p_bat"], 0)
        ax.stackplot(h, _step(house), _step(ev), _step(ch), step="post",
                     colors=[HOUSE_GRAY, BLUE, AQUA], edgecolor="white", linewidth=0.5,
                     labels=["house load", "EV charging", "battery charging"])
        if dis.min() < 0:
            ax.fill_between(h, _step(dis), 0, step="post", color=AQUA, alpha=0.55, linewidth=0,
                            label="battery discharging")
        ax.step(h, _step(tr["pv"]), where="post", color=YELLOW, label="PV output")
        ax.step(h, _step(tr["p_grid"]), where="post", color=TEXT, linewidth=1.2, label="grid import")
        ax.axhline(float(tr["p_limit"]), color=TEXT2, linestyle="--", linewidth=1, label="transformer limit")
        cost = tr["cost"].sum()
        ax.set_title(f"{LABELS.get(m, m)}  ·  Rs. {cost:,.0f}  ·  peak {tr['loading'].max():.0f} %", loc="left")
        ax.set_ylabel("kW")
        ax.set_ylim(ymin, ymax)
    handles, labels = axes[1].get_legend_handles_labels()
    for ax in axes[2:]:  # add 'battery discharging' if only a later panel has it
        for hd, lb in zip(*ax.get_legend_handles_labels()):
            if lb not in labels:
                handles.append(hd); labels.append(lb)
    _hour_ticks(axes[-1], float(first["start_hour"]))
    axes[-1].set_xlabel("hour of day")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.legend(handles, labels, ncol=7, fontsize=7, loc="lower center", frameon=False)
    path = out / f"day_{date}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def loading_plot(out: Path) -> Path | None:
    trajs = _load_traj(out)
    if not trajs:
        return None
    first = next(iter(trajs.values()))
    date, h = str(first["date"]), _hours(first)
    n = len(trajs)
    cols = 2 if n > 3 else 1
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 1.9 * rows + 0.5), sharex=True, sharey=True,
                             squeeze=False)
    ymax = max(tr["loading"].max() for tr in trajs.values()) * 1.1
    for ax, (m, tr) in zip(axes.ravel(), trajs.items()):
        ax.step(h, _step(tr["loading"]), where="post", color=BLUE)
        ax.axhline(100, color=TEXT2, linestyle="--", linewidth=1)
        over = tr["loading"] > 100
        if over.any():
            ax.fill_between(h, 100, _step(np.maximum(tr["loading"], 100)), step="post", color=ORANGE,
                            alpha=0.5, linewidth=0)
        ax.set_title(f"{LABELS.get(m, m)}: peak {tr['loading'].max():.0f} %", loc="left")
        ax.set_ylim(0, max(ymax, 110))
        _hour_ticks(ax, float(first["start_hour"]))
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("loading (%)")
    fig.suptitle(f"Transformer loading on {date} (dashed = 100 % rating, orange = overload)", x=0.01,
                 ha="left", fontweight="bold")
    fig.tight_layout()
    path = out / f"loading_{date}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def make_all(df: pd.DataFrame, out_dir: Path, run_dirs: list[str] | None = None) -> list[Path]:
    paths = [metric_bars(df, out_dir), day_plot(out_dir), loading_plot(out_dir)]
    if run_dirs:
        paths.append(training_curves(run_dirs, out_dir))
    paths = [p for p in paths if p]
    for p in paths:
        print(f"wrote {p}")
    return paths
