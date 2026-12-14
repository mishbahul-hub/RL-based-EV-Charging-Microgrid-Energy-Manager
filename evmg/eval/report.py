"""Results table: mean per test day, then mean +/- std across training seeds."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = [  # (metrics.csv column, table header, decimals)
    ("cost_inr", "Cost (Rs./day)", 0),
    ("savings_pct", "Saving vs uncontrolled (%)", 1),
    ("lp_gap_closed_pct", "Share of LP saving (%)", 1),
    ("peak_loading_pct", "Peak loading (%)", 1),
    ("overload_steps", "Overload steps/day", 2),
    ("ev_delivered_pct", "EV energy delivered (%)", 2),
    ("pv_self_consumption_pct", "PV self-consumption (%)", 1),
    ("battery_cycles", "Battery cycles/day", 2),
    ("pp_peak_loading_pct", "Peak loading, load flow (%)", 1),
    ("pp_min_voltage_pu", "Min voltage (pu)", 3),
]
ORDER = ["uncontrolled", "random", "rule", "ppo", "ppo+safety", "sac", "sac+safety", "lp"]


def per_seed(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (method, seed): day-averaged metrics plus savings relative to the baselines."""
    cols = [c for c, _, _ in COLUMNS if c in df.columns]
    g = df.groupby(["method", "seed"])[cols].mean().reset_index()
    cost_by_method = df.groupby(["method", "seed"])["cost_inr"].sum()
    unc = df[df.method == "uncontrolled"]["cost_inr"].sum() if "uncontrolled" in df.method.values else np.nan
    lp = df[df.method == "lp"]["cost_inr"].sum() if "lp" in df.method.values else np.nan
    totals = cost_by_method.reindex(list(zip(g.method, g.seed))).to_numpy()
    g["savings_pct"] = 100 * (unc - totals) / unc
    g["lp_gap_closed_pct"] = 100 * (unc - totals) / (unc - lp) if lp == lp and unc != lp else np.nan
    return g


def summary(df: pd.DataFrame) -> pd.DataFrame:
    g = per_seed(df)
    cols = [c for c, _, _ in COLUMNS if c in g.columns]
    mean = g.groupby("method")[cols].mean()
    std = g.groupby("method")[cols].std().fillna(0.0)
    n = g.groupby("method").size().rename("seeds")
    order = [m for m in ORDER if m in mean.index] + [m for m in mean.index if m not in ORDER]
    return mean.loc[order], std.loc[order], n.loc[order]


def _fmt(m, s, dec, seeds):
    if pd.isna(m):
        return "-"
    return f"{m:.{dec}f} ± {s:.{dec}f}" if seeds > 1 else f"{m:.{dec}f}"


def write(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    mean, std, n = summary(df)
    cols = [(c, h, d) for c, h, d in COLUMNS if c in mean.columns]
    table = pd.DataFrame({h: [_fmt(mean.at[m, c], std.at[m, c], d, n[m]) for m in mean.index]
                          for c, h, d in cols}, index=mean.index)
    table.insert(0, "Seeds", n)
    days = df["date"].nunique()
    md = [f"# Results on {days} test days", "",
          "Mean per day; ± is the standard deviation across training seeds. "
          "'Share of LP saving' = (C_uncontrolled − C_method) / (C_uncontrolled − C_LP).", "",
          table.to_markdown()]
    (out_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")
    latex = table.rename(columns=lambda h: h.replace("%", r"\%")).to_latex(escape=False).replace("±", r"$\pm$")
    (out_dir / "summary.tex").write_text(latex, encoding="utf-8")
    print("\n".join(md[-1:]))
    return table
