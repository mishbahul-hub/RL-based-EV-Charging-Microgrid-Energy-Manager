import numpy as np
import pandas as pd

from evmg.config import resolve
from evmg.data import schema, splits, synthetic
from evmg.data.tariff import Tariff


def test_synthetic_is_deterministic_and_valid():
    tariff = Tariff.load("configs/tariff_assam.yaml")
    ts1, s1 = synthetic.generate(tariff, n_days=10, seed=3)
    ts2, s2 = synthetic.generate(tariff, n_days=10, seed=3)
    pd.testing.assert_frame_equal(ts1, ts2)
    pd.testing.assert_frame_equal(s1, s2)
    schema.validate(ts1, s1)
    # PV is zero at night, house load peaks in the evening
    hours = ts1["timestamp"].dt.hour
    assert ts1.loc[(hours < 4) | (hours > 20), "pv_kw_per_kwp"].max() == 0
    assert ts1.groupby(hours)["house_kw"].mean().idxmax() in (19, 20, 21)


def test_energy_is_deliverable():
    tariff = Tariff.load("configs/tariff_assam.yaml")
    _, s = synthetic.generate(tariff, n_days=30, seed=1)
    dwell = (s["departure"] - s["arrival"]).dt.total_seconds() / 3600
    assert (s["energy_kwh"] <= synthetic.REF_ETA * synthetic.REF_P_MAX_KW * dwell + 1e-6).all()


def test_tariff_bands():
    t = Tariff.load("configs/tariff_assam.yaml")
    p = t.price_at_hours(np.array([3.0, 10.0, 18.0, 23.5]))
    assert p[0] < p[1] < p[2] and p[3] == p[0]


def test_splits_disjoint_and_complete():
    dates = [d.strftime("%Y-%m-%d") for d in pd.date_range("2025-01-01", periods=365)]
    sp = splits.make_splits(dates, seed=0)
    all_days = sp["train"] + sp["val"] + sp["test"]
    assert len(all_days) == len(set(all_days)) == 365
    assert abs(len(sp["test"]) / 365 - 0.3) < 0.03


def test_loader_resamples_to_hourly():
    d15 = schema.MicrogridData(resolve("data/processed/synthetic"), 0.25, 9.0)
    d60 = schema.MicrogridData(resolve("data/processed/synthetic"), 1.0, 9.0)
    date = d15.splits["test"][0]
    a, b = d15.day(date), d60.day(date)
    assert np.allclose(a.house_kw[:96].reshape(24, 4).mean(1), b.house_kw[:24])
    assert (a.dep_step > a.arr_step).all()
