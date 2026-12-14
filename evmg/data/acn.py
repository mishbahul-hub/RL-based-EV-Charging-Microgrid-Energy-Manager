"""ACN-Data (Caltech / JPL) EV sessions -> common schema.

Needs ACN_API_TOKEN in .env (register at https://ev.caltech.edu/dataset).
NOT YET TESTED against the live API: run `python -m evmg.data.build --ev acn ...`
once the token exists and check the printed summary.

Mapping to the Indian context (state this in the report):
* Wall-clock times are kept in the site's local time (America/Los_Angeles) and
  reused as IST wall-clock times.
* A block of source days is shifted onto the target calendar, keeping weekdays.
* Energy can be scaled with `energy_scale` (smaller Indian EV batteries).
* ACN is workplace data (arrive 06-10 h). Use an episode start_hour of about 5
  in the config so sessions are not cut by the episode window.
"""
from __future__ import annotations

import os

import pandas as pd
import requests

API = "https://ev.caltech.edu/api/v1/"


def _token() -> str:
    tok = os.environ.get("ACN_API_TOKEN", "").strip()
    if not tok:
        raise RuntimeError("ACN_API_TOKEN is not set. Copy .env.example to .env and add the token.")
    return tok


def fetch_sessions(site: str, start: pd.Timestamp, end: pd.Timestamp, timeout: int = 60) -> pd.DataFrame:
    fmt = "%a, %d %b %Y %H:%M:%S GMT"
    where = (f'connectionTime>="{start.tz_localize("UTC").strftime(fmt)}" and '
             f'connectionTime<="{end.tz_localize("UTC").strftime(fmt)}"')
    url = f"{API}sessions/{site}"
    params = {"where": where, "sort": "connectionTime"}
    items = []
    auth = (_token(), "")
    while url:
        r = requests.get(url, params=params, auth=auth, timeout=timeout)
        r.raise_for_status()
        payload = r.json()
        items += payload.get("_items", [])
        nxt = payload.get("_links", {}).get("next", {}).get("href")
        url, params = (API + nxt if nxt else None), None
    if not items:
        raise RuntimeError("ACN API returned no sessions for that range")
    df = pd.DataFrame(items)
    tz = "America/Los_Angeles"
    out = pd.DataFrame({
        "arrival": pd.to_datetime(df["connectionTime"], utc=True).dt.tz_convert(tz).dt.tz_localize(None),
        "departure": pd.to_datetime(df["disconnectTime"], utc=True).dt.tz_convert(tz).dt.tz_localize(None),
        "energy_kwh": df["kWhDelivered"].astype(float),
    })
    return out.dropna()


def to_target_calendar(df: pd.DataFrame, source_start: str, target_start: str, n_days: int,
                       energy_scale: float = 1.0) -> pd.DataFrame:
    src0, tgt0 = pd.Timestamp(source_start), pd.Timestamp(target_start)
    # align weekdays: move the source start forward to the target's weekday
    src0 = src0 + pd.Timedelta(days=(tgt0.dayofweek - src0.dayofweek) % 7)
    shift = tgt0 - src0
    df = df[(df["arrival"] >= src0) & (df["arrival"] < src0 + pd.Timedelta(days=n_days))].copy()
    df["arrival"] += shift
    df["departure"] += shift
    df["energy_kwh"] *= energy_scale
    df = df[(df["departure"] > df["arrival"]) & (df["energy_kwh"] > 0.1)].sort_values("arrival")
    df = df.reset_index(drop=True)
    df["session_id"] = [f"A{i:05d}" for i in range(len(df))]
    return df[["session_id", "arrival", "departure", "energy_kwh"]]


def load(site: str, source_start: str, target_start: str, n_days: int, energy_scale: float = 1.0) -> pd.DataFrame:
    src0 = pd.Timestamp(source_start)
    raw = fetch_sessions(site, src0 - pd.Timedelta(days=1), src0 + pd.Timedelta(days=n_days + 8))
    return to_target_calendar(raw, source_start, target_start, n_days, energy_scale)
