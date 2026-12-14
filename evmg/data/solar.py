"""Real solar data for Silchar -> PV output per kWp at 15-min resolution.

Two sources:
* PVGIS (EU JRC): free, no key. Hourly PV output of a 1 kWp system (ERA5
  reanalysis). Not run yet in this project.
* NREL NSRDB (Himawari, covers India): needs NREL_API_KEY and NREL_EMAIL in
  .env. NOT YET TESTED: the endpoint below is NREL's Himawari download API;
  check it against https://developer.nrel.gov/docs/solar/nsrdb/ when the key
  arrives.
"""
from __future__ import annotations

import io
import os

import numpy as np
import pandas as pd
import pvlib
import requests

from evmg.data.synthetic import PERFORMANCE_RATIO, SILCHAR

NREL_HIMAWARI_URL = "https://developer.nrel.gov/api/nsrdb/v2/solar/himawari-download.csv"


def _to_target_year(series: pd.Series, target_start: str, n_days: int) -> np.ndarray:
    """Hourly local-time series of one year -> 15-min array covering n_days from target_start."""
    s = series.sort_index()
    s = s[~s.index.duplicated()]
    year = s.index[len(s) // 2].year
    # map onto the target year by day-of-year, repeating the year if needed
    fifteen = s.resample("15min").interpolate("time").reindex(
        pd.date_range(f"{year}-01-01", f"{year}-12-31 23:45", freq="15min")).interpolate().bfill().ffill()
    if len(fifteen) > 365 * 96:  # drop 29 Feb so every year has 365 days
        fifteen = fifteen[~((fifteen.index.month == 2) & (fifteen.index.day == 29))]
    values = fifteen.to_numpy()
    start_doy = pd.Timestamp(target_start).dayofyear - 1
    reps = int(np.ceil((start_doy * 96 + n_days * 96) / len(values))) + 1
    tiled = np.tile(values, reps)
    return np.clip(tiled[start_doy * 96: start_doy * 96 + n_days * 96], 0.0, None)


def pvgis(target_start: str, n_days: int, year: int = 2020, tilt: float = 25.0) -> np.ndarray:
    result = pvlib.iotools.get_pvgis_hourly(
        SILCHAR["latitude"], SILCHAR["longitude"], start=year, end=year,
        raddatabase="PVGIS-ERA5", pvcalculation=True, peakpower=1.0, loss=14,
        surface_tilt=tilt, surface_azimuth=180, timeout=120,
    )
    data = result[0] if isinstance(result, tuple) else result
    p_kw = data["P"] / 1000.0  # W from a 1 kWp system -> kW per kWp
    p_kw.index = p_kw.index.tz_convert(SILCHAR["tz"]).tz_localize(None)
    return _to_target_year(p_kw, target_start, n_days)


def nrel(target_start: str, n_days: int, year: int = 2019) -> np.ndarray:
    key, email = os.environ.get("NREL_API_KEY", ""), os.environ.get("NREL_EMAIL", "")
    if not key or not email:
        raise RuntimeError("NREL_API_KEY / NREL_EMAIL are not set. Copy .env.example to .env and fill them in.")
    params = {
        "api_key": key, "email": email, "names": str(year), "interval": "60", "utc": "false",
        "attributes": "ghi", "wkt": f"POINT({SILCHAR['longitude']} {SILCHAR['latitude']})",
        "leap_day": "false",
    }
    r = requests.get(NREL_HIMAWARI_URL, params=params, timeout=300)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text), skiprows=2)
    idx = pd.to_datetime(df[["Year", "Month", "Day", "Hour", "Minute"]])
    ghi = pd.Series(df["GHI"].to_numpy(dtype=float), index=idx)
    return _to_target_year(ghi / 1000.0 * PERFORMANCE_RATIO, target_start, n_days)
