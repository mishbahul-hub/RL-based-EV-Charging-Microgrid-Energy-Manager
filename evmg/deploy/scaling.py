"""Map the simulated microgrid (kW, 15-min steps) onto the 12 V demo model (W, seconds).

Power: 1 kW in the simulation = W_PER_KW watts on the bench (default 1 W). So a
7.2 kW charger is a 7.2 W channel (0.6 A at 12 V), and the 30 kWh battery maps
to a 30 Wh pack (12 V x 2.5 Ah): the same ratio as the guide's hardware.

Time: one simulated step lasts `step_seconds` of wall-clock time (default 3 s,
so a 24-h day plays in under 5 minutes with 15-min steps).

Because time is compressed, the real packs only move a little during a demo.
The controller therefore keeps a digital twin of the day: it advances the
simulated EV and battery energy with the power the hardware actually measured
during the step (converted back to kW), so the agent still reacts to reality.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Scaling:
    w_per_kw: float = 1.0
    step_seconds: float = 3.0
    bus_v: float = 12.0

    def kw_to_w(self, kw: float) -> float:
        return kw * self.w_per_kw

    def w_to_kw(self, w: float) -> float:
        return w / self.w_per_kw

    def amps(self, kw: float) -> float:
        return self.kw_to_w(kw) / self.bus_v
