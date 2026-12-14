"""Configuration: YAML files -> typed dataclasses.

A config file may name a `base:` config; its keys are merged on top of the base
(nested dictionaries merge key by key). Relative paths are resolved against the
project root, so scripts work from any working directory (and on Colab).
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


@dataclass
class DataCfg:
    source: str = "synthetic"
    dir: str = "data/processed"

    @property
    def path(self) -> Path:
        return resolve(self.dir) / self.source


@dataclass
class EpisodeCfg:
    start_hour: float = 9.0
    dt_hours: float = 0.25

    @property
    def steps(self) -> int:
        return int(round(24.0 / self.dt_hours))


@dataclass
class EVCfg:
    n_slots: int = 8
    p_max_kw: float = 7.2
    eta: float = 0.92
    max_sessions_per_day: int | None = None


@dataclass
class PVCfg:
    kwp: float = 30.0


@dataclass
class HouseCfg:
    scale: float = 1.0


@dataclass
class BatteryCfg:
    enabled: bool = True
    capacity_kwh: float = 30.0
    p_max_kw: float = 15.0
    eta_ch: float = 0.95
    eta_dis: float = 0.95
    soc_min: float = 0.10
    soc_max: float = 0.90
    soc_init: float = 0.50


@dataclass
class TransformerCfg:
    s_rated_kva: float = 63.0
    pf: float = 0.95
    enforce: bool = True

    @property
    def p_limit_kw(self) -> float:
        return self.s_rated_kva * self.pf


@dataclass
class GridCfg:
    export_price: float = 0.0


@dataclass
class RewardCfg:
    cost_scale: float = 100.0
    lambda_overload: float = 50.0
    lambda_unmet: float = 40.0
    lambda_battery: float = 1.5
    laxity_shaping: float = 0.0
    subtract_base_cost: bool = True


@dataclass
class SafetyCfg:
    enabled: bool = False


@dataclass
class ObsCfg:
    price_lookahead_h: list = field(default_factory=lambda: [1, 2, 3, 4])
    pv_lookahead_h: list = field(default_factory=lambda: [1, 2])


@dataclass
class Config:
    name: str = "full"
    data: DataCfg = field(default_factory=DataCfg)
    episode: EpisodeCfg = field(default_factory=EpisodeCfg)
    ev: EVCfg = field(default_factory=EVCfg)
    pv: PVCfg = field(default_factory=PVCfg)
    house: HouseCfg = field(default_factory=HouseCfg)
    battery: BatteryCfg = field(default_factory=BatteryCfg)
    transformer: TransformerCfg = field(default_factory=TransformerCfg)
    grid: GridCfg = field(default_factory=GridCfg)
    tariff: str = "configs/tariff_assam.yaml"
    reward: RewardCfg = field(default_factory=RewardCfg)
    safety: SafetyCfg = field(default_factory=SafetyCfg)
    obs: ObsCfg = field(default_factory=ObsCfg)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)


_SECTIONS = {
    "data": DataCfg, "episode": EpisodeCfg, "ev": EVCfg, "pv": PVCfg, "house": HouseCfg,
    "battery": BatteryCfg, "transformer": TransformerCfg, "grid": GridCfg,
    "reward": RewardCfg, "safety": SafetyCfg, "obs": ObsCfg,
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _read_yaml(path: Path) -> dict:
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    base = raw.pop("base", None)
    if base:
        raw = _merge(_read_yaml(resolve(base)), raw)
    return raw


def from_dict(raw: dict) -> Config:
    kwargs: dict[str, Any] = {}
    for key, value in raw.items():
        if key in _SECTIONS:
            kwargs[key] = _SECTIONS[key](**(value or {}))
        elif key in ("name", "tariff"):
            kwargs[key] = value
        else:
            raise KeyError(f"Unknown config key: {key}")
    return Config(**kwargs)


def load_config(path: str | Path = "configs/full.yaml", **overrides: Any) -> Config:
    """Load a YAML config. `overrides` use dotted keys, e.g. load_config(p, **{"ev.n_slots": 4})."""
    raw = _read_yaml(resolve(path))
    for dotted, value in overrides.items():
        node = raw
        *parents, leaf = dotted.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    return from_dict(raw)
