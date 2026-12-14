"""MQTT message contract between the laptop controller and the ESP32 (or its emulator).

Topic microgrid/sensors (ESP32 -> laptop, every 1 s), JSON:
  {"ts": 1712345678.1, "seq": 41, "bus_v": 12.05, "failsafe": false,
   "pv":      {"v": 12.1, "i": 0.40, "p": 4.8},
   "grid":    {"v": 12.0, "i": 1.20, "p": 14.4},
   "battery": {"v": 11.9, "i": -0.30, "p": -3.6, "soc": 0.62},      # p > 0 = charging
   "ev": [{"v": 11.6, "i": 0.55, "p": 6.4, "soc": 0.41}, ...]}       # one entry per EV pack

Topic microgrid/cmd (laptop -> ESP32, once per control step), JSON:
  {"ts": 1712345678.0, "seq": 12, "step": 40,
   "ev_duty": [0.0, 0.85, ...],      # PWM duty per EV buck converter, 0..1
   "bat_power_w": -3.6,              # battery set-point, > 0 charge, < 0 discharge
   "pv_emulation_w": 5.1,            # solar-emulation set-point (replayed profile)
   "grid_on": true}

Units: volts, amps, watts on the 12 V model. scaling.py converts to the simulation's kW.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field

TOPIC_SENSORS = "microgrid/sensors"
TOPIC_CMD = "microgrid/cmd"


@dataclass
class Branch:
    v: float = 0.0
    i: float = 0.0
    p: float = 0.0
    soc: float | None = None


@dataclass
class SensorMsg:
    ts: float
    seq: int
    bus_v: float
    pv: Branch
    grid: Branch
    battery: Branch
    ev: list[Branch]
    failsafe: bool = False

    def to_json(self) -> str:
        d = asdict(self)
        for b in [d["pv"], d["grid"]] + []:
            b.pop("soc", None)
        return json.dumps(d)

    @classmethod
    def from_json(cls, text: str | bytes) -> "SensorMsg":
        d = json.loads(text)
        return cls(ts=float(d["ts"]), seq=int(d["seq"]), bus_v=float(d["bus_v"]),
                   pv=Branch(**d["pv"]), grid=Branch(**d["grid"]), battery=Branch(**d["battery"]),
                   ev=[Branch(**e) for e in d["ev"]], failsafe=bool(d.get("failsafe", False)))


@dataclass
class CmdMsg:
    seq: int
    step: int
    ev_duty: list[float]
    bat_power_w: float = 0.0
    pv_emulation_w: float = 0.0
    grid_on: bool = True
    ts: float = field(default_factory=time.time)

    def __post_init__(self):
        self.ev_duty = [min(1.0, max(0.0, float(x))) for x in self.ev_duty]

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text: str | bytes) -> "CmdMsg":
        return cls(**json.loads(text))
