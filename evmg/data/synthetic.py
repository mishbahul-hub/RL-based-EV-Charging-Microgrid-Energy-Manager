"""Synthetic but realistic data for a hostel microgrid in Silchar, Assam.

Used until the real datasets are available. Deterministic for a given seed.

Assumptions (state them in the report):
* PV: Haurwitz clear-sky GHI for Silchar, times a daily clearness factor drawn
  around monthly means (wet monsoon June-September), with intra-day cloud noise.
  1 kWp delivers GHI/1000 * performance ratio 0.80.
* House load: hostel profile with a morning peak and a large evening peak
  (about 40 kW at 20:00), seasonal and day-to-day variation.
* EVs: evening "home" sessions (arrive 17-23 h, leave 06-08:45 h next day) and
  daytime "staff" sessions (arrive 09-11 h, leave 15-19 h). Energy from lognormal
  distributions, capped so it is deliverable at 7.2 kW within the dwell time.
  The session times are designed for an episode window starting at 09:00.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pvlib

from evmg.data.schema import BASE_STEP_H
from evmg.data.tariff import Tariff

SILCHAR = dict(latitude=24.83, longitude=92.78, altitude=25, tz="Asia/Kolkata")

# Monthly mean daily clearness (fraction of clear-sky energy), Jan..Dec
MONTHLY_CLEARNESS = [0.80, 0.78, 0.72, 0.62, 0.55, 0.45, 0.45, 0.48, 0.52, 0.65, 0.78, 0.80]
# Hostel load shape by hour (peak = 1.0)
HOUSE_SHAPE = [0.40, 0.36, 0.34, 0.33, 0.33, 0.38, 0.50, 0.62, 0.60, 0.50, 0.45, 0.44,
               0.46, 0.46, 0.44, 0.44, 0.50, 0.65, 0.82, 0.95, 1.00, 0.95, 0.78, 0.55]
HOUSE_PEAK_KW = 40.0
SEASON_FACTOR = [0.92, 0.92, 1.00, 1.08, 1.12, 1.12, 1.12, 1.12, 1.08, 1.00, 0.95, 0.92]
PERFORMANCE_RATIO = 0.80
REF_P_MAX_KW = 7.2
REF_ETA = 0.92


def _timestamps(start: str, n_days: int) -> pd.DatetimeIndex:
    return pd.date_range(start, periods=int(n_days * 24 / BASE_STEP_H), freq=f"{int(BASE_STEP_H * 60)}min")


def pv_profile(times: pd.DatetimeIndex, rng: np.random.Generator) -> np.ndarray:
    loc = pvlib.location.Location(**SILCHAR)
    ghi = loc.get_clearsky(times.tz_localize(SILCHAR["tz"]), model="haurwitz")["ghi"].to_numpy()
    n_days = len(times) // 96
    clear_pv = (ghi / 1000.0 * PERFORMANCE_RATIO).reshape(n_days, 96)
    months = times[::96].month.to_numpy() - 1
    out = np.empty_like(clear_pv)
    for d in range(n_days):
        mean_k = MONTHLY_CLEARNESS[months[d]]
        conc = 12.0
        k_day = rng.beta(mean_k * conc, (1 - mean_k) * conc)
        # intra-day cloud noise: AR(1), stronger on cloudy days
        sigma = 0.25 * (1 - k_day) + 0.03
        z = np.empty(96)
        z[0] = rng.normal()
        for t in range(1, 96):
            z[t] = 0.85 * z[t - 1] + np.sqrt(1 - 0.85 ** 2) * rng.normal()
        out[d] = clear_pv[d] * np.clip(k_day * (1 + sigma * z), 0.03, 1.0)
    return out.ravel()


def house_profile(times: pd.DatetimeIndex, rng: np.random.Generator) -> np.ndarray:
    hours = times.hour + times.minute / 60.0
    shape = np.interp(hours, np.arange(25), HOUSE_SHAPE + HOUSE_SHAPE[:1])
    n_days = len(times) // 96
    season = np.array(SEASON_FACTOR)[times.month - 1]
    weekend = np.where(times.dayofweek >= 5, 0.95, 1.0)
    daily = np.repeat(rng.normal(1.0, 0.05, n_days), 96)
    noise = rng.normal(1.0, 0.04, len(times))
    return np.clip(HOUSE_PEAK_KW * shape * season * weekend * daily * noise, 0.0, None)


def _cap_energy(energy: np.ndarray, dwell_h: np.ndarray) -> np.ndarray:
    return np.minimum(energy, 0.9 * REF_ETA * REF_P_MAX_KW * dwell_h)


def sessions(start: str, n_days: int, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for d in range(n_days):
        day = pd.Timestamp(start) + pd.Timedelta(days=d)
        weekend = day.dayofweek >= 5
        # evening home sessions
        for _ in range(min(rng.poisson(5.5 if weekend else 6.5), 9)):
            arr_h = float(np.clip(rng.normal(19.0, 1.2), 17.0, 23.0))
            dep_h = 24.0 + float(np.clip(rng.normal(7.6, 0.6), 6.0, 8.75))
            energy = float(np.clip(rng.lognormal(np.log(12.0), 0.45), 3.0, 35.0))
            rows.append((day, arr_h, dep_h, energy, "home"))
        # daytime staff sessions
        for _ in range(min(rng.poisson(1.0 if weekend else 3.0), 5)):
            arr_h = float(np.clip(rng.normal(9.75, 0.4), 9.0, 11.0))
            dep_h = float(np.clip(rng.normal(17.0, 0.7), 15.0, 19.0))
            energy = float(np.clip(rng.lognormal(np.log(8.0), 0.45), 3.0, 25.0))
            rows.append((day, arr_h, dep_h, energy, "staff"))
    df = pd.DataFrame(rows, columns=["day", "arr_h", "dep_h", "energy_kwh", "kind"])
    df["arrival"] = (df["day"] + pd.to_timedelta(df["arr_h"], unit="h")).dt.round("1min")
    df["departure"] = (df["day"] + pd.to_timedelta(df["dep_h"], unit="h")).dt.round("1min")
    dwell = (df["departure"] - df["arrival"]).dt.total_seconds() / 3600
    df["energy_kwh"] = _cap_energy(df["energy_kwh"].to_numpy(), dwell.to_numpy()).round(3)
    df = df.sort_values("arrival").reset_index(drop=True)
    df["session_id"] = [f"S{i:05d}" for i in range(len(df))]
    return df[["session_id", "arrival", "departure", "energy_kwh", "kind"]]


# IEX day-ahead market shape (Rs./kWh energy component) by hour: cheap solar hours, evening peak
IEX_SHAPE = [4.6, 4.3, 4.1, 4.0, 4.1, 4.5, 5.2, 5.4, 4.6, 3.6, 3.0, 2.8,
             2.7, 2.8, 3.0, 3.6, 4.8, 6.8, 8.6, 9.6, 9.4, 8.2, 6.4, 5.2]
IEX_SEASON = [1.00, 0.95, 1.00, 1.10, 1.20, 1.10, 0.85, 0.85, 0.95, 1.05, 0.95, 1.00]
IEX_CAP = 10.0            # market price cap (Rs./kWh)
NETWORK_ADDER = 2.5       # wheeling + network charges added to the energy price (Rs./kWh)


def dynamic_prices(times: pd.DatetimeIndex, rng: np.random.Generator) -> np.ndarray:
    """Synthetic IEX-like 15-min retail prices: market energy price (shape x season x daily level x noise,
    with occasional scarcity days that hit the cap) plus a fixed network adder."""
    hours = times.hour + times.minute / 60.0
    shape = np.interp(hours, np.arange(25), IEX_SHAPE + IEX_SHAPE[:1])
    n_days = len(times) // 96
    season = np.array(IEX_SEASON)[times.month - 1]
    level = np.repeat(rng.lognormal(0.0, 0.18, n_days), 96)
    spike = np.repeat(np.where(rng.random(n_days) < 0.08, rng.uniform(1.2, 1.6, n_days), 1.0), 96)
    evening = (hours >= 17) & (hours < 23)
    z = np.empty(len(times))
    z[0] = rng.normal()
    for t in range(1, len(times)):
        z[t] = 0.8 * z[t - 1] + np.sqrt(1 - 0.8 ** 2) * rng.normal()
    energy = shape * season * level * np.where(evening, spike, 1.0) * (1 + 0.08 * z)
    return np.round(np.clip(energy, 1.0, IEX_CAP) + NETWORK_ADDER, 3)


def generate(tariff: Tariff, start: str = "2025-01-01", n_days: int = 366, seed: int = 0, price: str = "tod"):
    """Return (timeseries, sessions) DataFrames in the common schema.

    price="tod": the ToD tariff file; price="dynamic": synthetic IEX-like day-ahead prices."""
    rng = np.random.default_rng(seed)
    times = _timestamps(start, n_days)
    ts = pd.DataFrame({
        "timestamp": times,
        "pv_kw_per_kwp": pv_profile(times, rng),
        "house_kw": house_profile(times, rng),
        "price_inr_per_kwh": tariff.price_series(times),
    })
    sess = sessions(start, n_days, rng)
    if price == "dynamic":   # drawn last, so PV, load and sessions are identical to the ToD dataset
        ts["price_inr_per_kwh"] = dynamic_prices(times, np.random.default_rng(seed + 7919))
    elif price != "tod":
        raise ValueError(f"unknown price mode {price}")
    return ts, sess
