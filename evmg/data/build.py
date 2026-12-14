"""Build a processed dataset in the common schema.

Examples:
  python -m evmg.data.build                                  # all synthetic -> data/processed/synthetic
  python -m evmg.data.build --price dynamic                  # IEX-like prices -> data/processed/synthetic_dynamic
  python -m evmg.data.build --pv pvgis                       # real Silchar PV (no key) + synthetic rest
  python -m evmg.data.build --ev acn --pv nrel --acn-start 2019-01-01   # needs keys in .env
House load is always synthetic; prices always come from the tariff file.
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

from evmg.config import resolve
from evmg.data import schema, splits, synthetic
from evmg.data.tariff import Tariff


def _load_dotenv() -> None:
    path = resolve(".env")
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def build(ev: str = "synthetic", pv: str = "synthetic", name: str | None = None, start: str = "2025-01-01",
          n_days: int = 366, seed: int = 0, tariff_path: str = "configs/tariff_assam.yaml",
          acn_site: str = "caltech", acn_start: str = "2019-01-01", energy_scale: float = 1.0,
          pv_year: int = 2020, out_dir: str = "data/processed", price: str = "tod"):
    _load_dotenv()
    tariff = Tariff.load(tariff_path)
    ts, sessions = synthetic.generate(tariff, start=start, n_days=n_days, seed=seed, price=price)

    if pv == "pvgis":
        from evmg.data import solar
        ts["pv_kw_per_kwp"] = solar.pvgis(start, n_days, year=pv_year)
    elif pv == "nrel":
        from evmg.data import solar
        ts["pv_kw_per_kwp"] = solar.nrel(start, n_days, year=pv_year)
    elif pv != "synthetic":
        raise ValueError(f"unknown pv source {pv}")

    if ev == "acn":
        from evmg.data import acn
        sessions = acn.load(acn_site, acn_start, start, n_days, energy_scale)
    elif ev != "synthetic":
        raise ValueError(f"unknown ev source {ev}")

    name = name or ("synthetic" if ev == pv == "synthetic" else f"{ev}_{pv}")
    if price != "tod" and not name.endswith(price):
        name = f"{name}_{price}"
    sp = splits.make_splits(splits.episode_dates(ts), seed=seed)
    folder = resolve(out_dir) / name
    schema.write(folder, ts, sessions, sp)
    return folder, ts, sessions, sp


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ev", default="synthetic", choices=["synthetic", "acn"])
    p.add_argument("--pv", default="synthetic", choices=["synthetic", "pvgis", "nrel"])
    p.add_argument("--name", default=None, help="output folder name under data/processed/")
    p.add_argument("--start", default="2025-01-01")
    p.add_argument("--days", type=int, default=366)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tariff", default="configs/tariff_assam.yaml")
    p.add_argument("--acn-site", default="caltech")
    p.add_argument("--acn-start", default="2019-01-01")
    p.add_argument("--energy-scale", type=float, default=1.0)
    p.add_argument("--pv-year", type=int, default=2020)
    p.add_argument("--price", default="tod", choices=["tod", "dynamic"],
                   help="tod = tariff file; dynamic = synthetic IEX-like day-ahead prices")
    a = p.parse_args()
    folder, ts, sessions, sp = build(a.ev, a.pv, a.name, a.start, a.days, a.seed, a.tariff,
                                     a.acn_site, a.acn_start, a.energy_scale, a.pv_year, price=a.price)
    daily_pv = ts["pv_kw_per_kwp"].sum() * schema.BASE_STEP_H / (len(ts) / 96)
    per_day = sessions.groupby(pd.to_datetime(sessions["arrival"]).dt.date).size()
    print(f"Wrote {folder}")
    print(f"  timeseries rows: {len(ts)}  | mean PV yield: {daily_pv:.2f} kWh/kWp/day"
          f"  | house peak: {ts['house_kw'].max():.1f} kW")
    print(f"  sessions: {len(sessions)}  | per day mean {per_day.mean():.1f}"
          f"  | energy mean {sessions['energy_kwh'].mean():.1f} kWh (max {sessions['energy_kwh'].max():.1f})")
    print(f"  splits: " + ", ".join(f"{k}={len(v)}" for k, v in sp.items()))
    print(f"  price range: {ts['price_inr_per_kwh'].min():.2f}-{ts['price_inr_per_kwh'].max():.2f} Rs./kWh")


if __name__ == "__main__":
    main()
