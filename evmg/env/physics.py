"""Pure physics functions shared by the env, the baselines, the LP and the tests.

Sign convention: battery power p_bat > 0 means charging (drawn from the bus),
p_bat < 0 means discharging (fed to the bus). All powers are measured on the bus
side, in kW. Energies in kWh, time in hours.
"""
from __future__ import annotations

import numpy as np

from evmg.config import BatteryCfg


def ev_power_caps(remaining_kwh: np.ndarray, connected: np.ndarray, p_max: float, eta: float, dt: float) -> np.ndarray:
    """Max bus-side power per slot: rated power, but no more than the energy still needed."""
    cap = np.minimum(p_max, np.maximum(remaining_kwh, 0.0) / (eta * dt))
    return np.where(connected, cap, 0.0)


def battery_limits(soc: float, b: BatteryCfg, dt: float) -> tuple[float, float]:
    """(max charge power, max discharge power), both >= 0, that keep SoC inside [soc_min, soc_max]."""
    p_ch = min(b.p_max_kw, max(0.0, (b.soc_max - soc) * b.capacity_kwh / (b.eta_ch * dt)))
    p_dis = min(b.p_max_kw, max(0.0, (soc - b.soc_min) * b.capacity_kwh * b.eta_dis / dt))
    return p_ch, p_dis


def battery_step(soc: float, p_bat: float, b: BatteryCfg, dt: float) -> float:
    """SoC_{t+1} = SoC_t + eta*P*dt/E when charging, SoC_t + P*dt/(eta*E) when discharging."""
    if p_bat >= 0:
        return soc + b.eta_ch * p_bat * dt / b.capacity_kwh
    return soc + p_bat * dt / (b.eta_dis * b.capacity_kwh)


def grid_power(p_ev_total: float, house_kw: float, p_bat: float, pv_kw: float) -> float:
    """Power balance at the transformer: P_grid = sum P_EV + P_house + P_bat - P_PV (>0 = import)."""
    return p_ev_total + house_kw + p_bat - pv_kw


def loading_pct(p_grid: float, s_rated_kva: float, pf: float) -> float:
    """Fast transformer loading formula: |S| / S_rated * 100 with S = P / pf."""
    return abs(p_grid) / (s_rated_kva * pf) * 100.0


def energy_cost(p_grid: float, price: float, export_price: float, dt: float) -> float:
    """Rs. paid for imports minus Rs. earned for exports during one step."""
    return price * max(p_grid, 0.0) * dt - export_price * max(-p_grid, 0.0) * dt


def overload_kwh(p_grid: float, p_limit_kw: float, dt: float) -> float:
    """Energy drawn (or fed) above the transformer limit during one step."""
    return max(0.0, abs(p_grid) - p_limit_kw) * dt
