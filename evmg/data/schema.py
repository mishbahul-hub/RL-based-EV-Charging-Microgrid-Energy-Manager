"""The common data schema and the loader the environment uses.

Every data source writes three files into data/processed/<source>/:

  timeseries.csv  15-min rows: timestamp (local IST, naive), pv_kw_per_kwp, house_kw, price_inr_per_kwh
  sessions.csv    one row per EV visit: session_id, arrival, departure, energy_kwh (local IST, naive)
  splits.json     {"train": [dates], "val": [dates], "test": [dates]}  (dates as "YYYY-MM-DD")

Nothing downstream of this module knows which source produced the data.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

BASE_STEP_H = 0.25  # resolution of timeseries.csv
TS_COLUMNS = ["timestamp", "pv_kw_per_kwp", "house_kw", "price_inr_per_kwh"]
SESSION_COLUMNS = ["session_id", "arrival", "departure", "energy_kwh"]


def validate(ts: pd.DataFrame, sessions: pd.DataFrame) -> None:
    missing = set(TS_COLUMNS) - set(ts.columns)
    if missing:
        raise ValueError(f"timeseries missing columns {missing}")
    missing = set(SESSION_COLUMNS) - set(sessions.columns)
    if missing:
        raise ValueError(f"sessions missing columns {missing}")
    step = pd.Timedelta(hours=BASE_STEP_H)
    diffs = ts["timestamp"].diff().dropna()
    if not (diffs == step).all():
        raise ValueError("timeseries must be continuous at 15-min resolution")
    if ts[TS_COLUMNS[1:]].isna().any().any():
        raise ValueError("timeseries contains NaN")
    if (ts["pv_kw_per_kwp"] < 0).any() or (ts["house_kw"] < 0).any():
        raise ValueError("negative PV or house load")
    if (sessions["departure"] <= sessions["arrival"]).any():
        raise ValueError("session departs before it arrives")
    if (sessions["energy_kwh"] <= 0).any():
        raise ValueError("session with non-positive energy")


def write(folder: Path, ts: pd.DataFrame, sessions: pd.DataFrame, splits: dict) -> None:
    validate(ts, sessions)
    folder.mkdir(parents=True, exist_ok=True)
    ts[TS_COLUMNS].to_csv(folder / "timeseries.csv", index=False, float_format="%.5f")
    sessions[SESSION_COLUMNS].to_csv(folder / "sessions.csv", index=False, float_format="%.4f")
    with open(folder / "splits.json", "w") as f:
        json.dump(splits, f, indent=1)


@dataclass
class DayData:
    """Everything one episode needs, already on the env's time grid.

    Arrays of length `steps + lookahead` start at the episode's window start.
    Session steps: the EV is connected during steps [arr_step, dep_step).
    """
    date: str
    window_start: pd.Timestamp
    price: np.ndarray
    pv_per_kwp: np.ndarray
    house_kw: np.ndarray
    arr_step: np.ndarray
    dep_step: np.ndarray
    energy_kwh: np.ndarray
    session_ids: np.ndarray


class MicrogridData:
    """Loads a processed source once and serves DayData for any date."""

    def __init__(self, folder: Path, dt_hours: float, start_hour: float, lookahead_h: float = 4.0):
        self.folder = Path(folder)
        if not (self.folder / "timeseries.csv").exists():
            raise FileNotFoundError(
                f"No processed data in {self.folder}. Run: python -m evmg.data.build --ev synthetic --pv synthetic"
            )
        ratio = dt_hours / BASE_STEP_H
        if abs(ratio - round(ratio)) > 1e-9:
            raise ValueError("dt_hours must be a multiple of 0.25 h")
        if abs(start_hour / dt_hours - round(start_hour / dt_hours)) > 1e-9:
            raise ValueError("start_hour must be a multiple of dt_hours")
        self.dt = dt_hours
        self.start_hour = start_hour
        self.ratio = int(round(ratio))
        self.steps = int(round(24 / dt_hours))
        self.lookahead = int(np.ceil(lookahead_h / dt_hours))

        ts = pd.read_csv(self.folder / "timeseries.csv", parse_dates=["timestamp"])
        n = (len(ts) // self.ratio) * self.ratio
        ts = ts.iloc[:n]
        self.t0 = ts["timestamp"].iloc[0]
        cols = ["pv_kw_per_kwp", "house_kw", "price_inr_per_kwh"]
        arr = ts[cols].to_numpy().reshape(-1, self.ratio, len(cols)).mean(axis=1)
        self.pv, self.house, self.price = arr[:, 0], arr[:, 1], arr[:, 2]

        self.sessions = pd.read_csv(self.folder / "sessions.csv", parse_dates=["arrival", "departure"])
        # the episode a session belongs to = the window its arrival falls into
        shifted = self.sessions["arrival"] - pd.Timedelta(hours=start_hour)
        self.sessions["episode_date"] = shifted.dt.strftime("%Y-%m-%d")
        self._by_date = {d: g for d, g in self.sessions.groupby("episode_date")}

        with open(self.folder / "splits.json") as f:
            splits = json.load(f)
        self.splits = {k: [d for d in v if self._has_window(d)] for k, v in splits.items()}

    def _window_index(self, date: str) -> int:
        ws = pd.Timestamp(date) + pd.Timedelta(hours=self.start_hour)
        return int(round((ws - self.t0) / pd.Timedelta(hours=self.dt)))

    def _has_window(self, date: str) -> bool:
        i = self._window_index(date)
        return i >= 0 and i + self.steps + self.lookahead <= len(self.price)

    def day(self, date: str) -> DayData:
        i = self._window_index(date)
        j = i + self.steps + self.lookahead
        ws = pd.Timestamp(date) + pd.Timedelta(hours=self.start_hour)
        g = self._by_date.get(date)
        if g is None or g.empty:
            arr = dep = np.zeros(0, dtype=int)
            energy = np.zeros(0)
            ids = np.zeros(0, dtype=object)
        else:
            step = pd.Timedelta(hours=self.dt)
            arr = np.ceil(((g["arrival"] - ws) / step).to_numpy() - 1e-9).astype(int)
            dep = np.floor(((g["departure"] - ws) / step).to_numpy() + 1e-9).astype(int)
            arr = np.clip(arr, 0, self.steps)
            dep = np.clip(dep, 0, self.steps)
            keep = dep > arr
            order = np.argsort(arr[keep], kind="stable")
            arr, dep = arr[keep][order], dep[keep][order]
            energy = g["energy_kwh"].to_numpy()[keep][order]
            ids = g["session_id"].to_numpy()[keep][order]
        return DayData(
            date=date, window_start=ws,
            price=self.price[i:j].copy(), pv_per_kwp=self.pv[i:j].copy(), house_kw=self.house[i:j].copy(),
            arr_step=arr, dep_step=dep, energy_kwh=energy.astype(float), session_ids=ids,
        )
