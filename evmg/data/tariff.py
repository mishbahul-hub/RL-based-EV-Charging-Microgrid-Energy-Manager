"""Time-of-Day tariff: hour of day -> price (Rs./kWh)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import yaml

from evmg.config import resolve


def _in_band(hour: np.ndarray, start: float, end: float) -> np.ndarray:
    if start <= end:
        return (hour >= start) & (hour < end)
    return (hour >= start) | (hour < end)  # band wraps past midnight


@dataclass
class Tariff:
    name: str
    normal_rate: float
    bands: list[dict]
    solar_discount: dict

    @classmethod
    def load(cls, path: str) -> "Tariff":
        with open(resolve(path)) as f:
            raw = yaml.safe_load(f)
        return cls(raw["name"], raw["normal_rate"], raw["bands"], raw.get("solar_discount", {"enabled": False}))

    def price_at_hours(self, hour: np.ndarray) -> np.ndarray:
        """Price for fractional hours of day (0 <= hour < 24)."""
        hour = np.asarray(hour, dtype=float) % 24.0
        price = np.full(hour.shape, self.normal_rate, dtype=float)
        for band in self.bands:
            price[_in_band(hour, band["start"], band["end"])] = band["rate"]
        sd = self.solar_discount
        if sd.get("enabled"):
            price[_in_band(hour, sd["start"], sd["end"])] *= sd["factor"]
        return price

    def price_series(self, timestamps: pd.DatetimeIndex) -> np.ndarray:
        hours = timestamps.hour + timestamps.minute / 60.0
        return self.price_at_hours(np.asarray(hours))
