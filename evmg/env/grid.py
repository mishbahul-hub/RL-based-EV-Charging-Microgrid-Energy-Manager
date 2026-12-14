"""pandapower model of the microgrid, used at evaluation time only.

  11 kV external grid -- 63 kVA 11/0.415 kV transformer -- LV main bus (battery)
       |-- 150 m cable -- hostel bus (house load + rooftop PV)
       |--  80 m cable -- EV charger bus (all EV chargers)

For a recorded schedule (env.log) it runs one AC load flow per step and
returns the true transformer loading (from current, so reactive power and
voltage are included) and the lowest bus voltage. Training uses the fast
formula in physics.loading_pct instead, because a load flow per step is slow.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandapower as pp

from evmg.config import Config

HOUSE_PF = 0.95
EV_PF = 0.99


def _q(p_mw: float, pf: float) -> float:
    return p_mw * np.tan(np.arccos(pf))


def build_net(cfg: Config):
    net = pp.create_empty_network(name="hostel_microgrid")
    mv = pp.create_bus(net, vn_kv=11.0, name="MV")
    lv = pp.create_bus(net, vn_kv=0.415, name="LV main")
    hostel = pp.create_bus(net, vn_kv=0.415, name="hostel")
    evbus = pp.create_bus(net, vn_kv=0.415, name="EV chargers")
    pp.create_ext_grid(net, mv, vm_pu=1.0, name="APDCL grid")
    pp.create_transformer_from_parameters(
        net, mv, lv, sn_mva=cfg.transformer.s_rated_kva / 1000.0, vn_hv_kv=11.0, vn_lv_kv=0.415,
        vkr_percent=1.4, vk_percent=4.5, pfe_kw=0.18, i0_percent=0.5, name="DT 63 kVA")
    pp.create_line(net, lv, hostel, length_km=0.15, std_type="NAYY 4x150 SE", name="hostel feeder")
    pp.create_line(net, lv, evbus, length_km=0.08, std_type="NAYY 4x150 SE", name="EV feeder")
    idx = {
        "house": pp.create_load(net, hostel, p_mw=0.0, q_mvar=0.0, name="hostel load"),
        "ev": pp.create_load(net, evbus, p_mw=0.0, q_mvar=0.0, name="EV chargers"),
        "pv": pp.create_sgen(net, hostel, p_mw=0.0, q_mvar=0.0, name="rooftop PV"),
        "bat": pp.create_storage(net, lv, p_mw=0.0, max_e_mwh=cfg.battery.capacity_kwh / 1000.0, name="battery"),
    }
    return net, idx


def powerflow_day(cfg: Config, log: dict) -> dict:
    """Run a load flow for every step of an episode log; return per-step loading and min voltage."""
    net, idx = build_net(cfg)
    T = len(log["house"])
    loading = np.zeros(T)
    vmin = np.zeros(T)
    for t in range(T):
        house, ev = log["house"][t] / 1000.0, log["p_ev_total"][t] / 1000.0
        net.load.at[idx["house"], "p_mw"] = house
        net.load.at[idx["house"], "q_mvar"] = _q(house, HOUSE_PF)
        net.load.at[idx["ev"], "p_mw"] = ev
        net.load.at[idx["ev"], "q_mvar"] = _q(ev, EV_PF)
        net.sgen.at[idx["pv"], "p_mw"] = log["pv"][t] / 1000.0
        net.storage.at[idx["bat"], "p_mw"] = log["p_bat"][t] / 1000.0   # >0 = charging (load)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pp.runpp(net, numba=False, init="results" if t else "auto")
        loading[t] = float(net.res_trafo.loading_percent.iloc[0])
        vmin[t] = float(net.res_bus.vm_pu.min())
    return {"pp_loading": loading, "pp_vmin": vmin}
