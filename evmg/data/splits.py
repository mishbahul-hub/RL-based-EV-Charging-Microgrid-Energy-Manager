"""Day-level train / validation / test split.

Days are split inside each calendar month (60 / 10 / 30 %), so every split sees
every season. Test days are never used for training or model selection.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_splits(dates: list[str], seed: int = 0, frac=(0.6, 0.1, 0.3)) -> dict[str, list[str]]:
    rng = np.random.default_rng(seed)
    out = {"train": [], "val": [], "test": []}
    by_month: dict[str, list[str]] = {}
    for d in sorted(dates):
        by_month.setdefault(d[:7], []).append(d)
    for month_days in by_month.values():
        days = list(rng.permutation(month_days))
        n = len(days)
        n_val = max(1, int(round(frac[1] * n))) if n >= 5 else 0
        n_test = int(round(frac[2] * n))
        out["val"] += days[:n_val]
        out["test"] += days[n_val:n_val + n_test]
        out["train"] += days[n_val + n_test:]
    return {k: sorted(v) for k, v in out.items()}


def episode_dates(ts: pd.DataFrame) -> list[str]:
    """All dates of the timeseries except the last (an episode window runs into the next day)."""
    days = pd.to_datetime(ts["timestamp"]).dt.strftime("%Y-%m-%d").unique().tolist()
    return days[:-1]
