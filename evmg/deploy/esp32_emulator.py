"""A software stand-in for the ESP32 + 12 V hardware, speaking the same MQTT contract.

  python -m evmg.deploy.esp32_emulator --broker localhost --n-ev 8

What it models (on the 12 V scale):
* each EV channel: a 3S Li-ion pack behind a PWM buck converter. Charging power =
  duty x rated channel power, small converter loss and sensor noise; it stops when
  the pack is full (as the BMS would). SoC by coulomb counting.
* home battery: follows the signed power set-point within its rating and SoC limits.
* PV: follows the solar-emulation set-point.
* grid: whatever balances the 12 V bus.
* FAIL-SAFE: if no command arrives for `timeout_s` (10 s), every EV duty is
  forced to 0 and the battery goes idle until a new command arrives.
The real ESP32 firmware must behave the same way (see firmware/README.md).
"""
from __future__ import annotations

import argparse
import threading
import time

import numpy as np

from evmg.deploy.messages import TOPIC_CMD, TOPIC_SENSORS, Branch, CmdMsg, SensorMsg


class Emulator:
    def __init__(self, bus, n_ev: int = 8, ev_rated_w: float = 7.2, ev_capacity_wh: float = 30.0,
                 bat_rated_w: float = 15.0, bat_capacity_wh: float = 30.0, bus_v: float = 12.0,
                 timeout_s: float = 10.0, seed: int = 0, clock=time.time):
        self.bus, self.n_ev, self.clock = bus, n_ev, clock
        self.ev_rated_w, self.ev_cap_wh = ev_rated_w, ev_capacity_wh
        self.bat_rated_w, self.bat_cap_wh = bat_rated_w, bat_capacity_wh
        self.bus_v, self.timeout_s = bus_v, timeout_s
        self.rng = np.random.default_rng(seed)
        self.ev_soc = np.full(n_ev, 0.3)
        self.bat_soc = 0.5
        self.duty = np.zeros(n_ev)
        self.bat_set_w = 0.0
        self.pv_set_w = 0.0
        self.last_cmd_time: float | None = None
        self.last_tick = clock()
        self.seq = 0
        self.failsafe = True
        bus.subscribe(TOPIC_CMD, self._on_cmd)

    def _on_cmd(self, topic: str, payload: str) -> None:
        cmd = CmdMsg.from_json(payload)
        duty = np.zeros(self.n_ev)
        duty[: min(self.n_ev, len(cmd.ev_duty))] = cmd.ev_duty[: self.n_ev]
        self.duty, self.bat_set_w, self.pv_set_w = duty, float(cmd.bat_power_w), float(cmd.pv_emulation_w)
        self.last_cmd_time = self.clock()

    def _noise(self, x: float, rel: float = 0.01) -> float:
        return float(x * (1 + rel * self.rng.normal()))

    def tick(self) -> SensorMsg:
        """Advance the physics to now and publish one sensor message."""
        now = self.clock()
        dt_h = max(0.0, now - self.last_tick) / 3600.0
        self.last_tick = now
        self.failsafe = self.last_cmd_time is None or (now - self.last_cmd_time) > self.timeout_s
        duty = np.zeros(self.n_ev) if self.failsafe else self.duty
        bat_set = 0.0 if self.failsafe else self.bat_set_w

        ev_p = duty * self.ev_rated_w * 0.97                       # 3 % converter loss
        ev_p = np.where(self.ev_soc >= 0.999, 0.0, ev_p)           # BMS stops a full pack
        self.ev_soc = np.minimum(1.0, self.ev_soc + 0.95 * ev_p * dt_h / self.ev_cap_wh)

        bat_p = float(np.clip(bat_set, -self.bat_rated_w, self.bat_rated_w))
        if (bat_p > 0 and self.bat_soc >= 0.9) or (bat_p < 0 and self.bat_soc <= 0.1):
            bat_p = 0.0
        self.bat_soc += (0.95 * bat_p if bat_p > 0 else bat_p / 0.95) * dt_h / self.bat_cap_wh

        pv_p = max(0.0, self.pv_set_w)
        grid_p = ev_p.sum() + bat_p - pv_p
        v = self.bus_v
        ev = [Branch(v=round(self._noise(11.1 + 1.5 * s, 0.002), 3), i=round(self._noise(p / v), 4),
                     p=round(self._noise(p), 4), soc=round(float(s), 4)) for p, s in zip(ev_p, self.ev_soc)]
        self.seq += 1
        msg = SensorMsg(
            ts=now, seq=self.seq, bus_v=round(self._noise(v, 0.002), 3), failsafe=self.failsafe,
            pv=Branch(v=v, i=round(pv_p / v, 4), p=round(self._noise(pv_p), 4)),
            grid=Branch(v=v, i=round(grid_p / v, 4), p=round(self._noise(grid_p), 4)),
            battery=Branch(v=round(11.1 + 1.5 * self.bat_soc, 3), i=round(bat_p / v, 4),
                           p=round(self._noise(bat_p), 4), soc=round(self.bat_soc, 4)),
            ev=ev,
        )
        self.bus.publish(TOPIC_SENSORS, msg.to_json())
        return msg

    def serve_forever(self, period_s: float = 1.0, stop: threading.Event | None = None) -> None:
        stop = stop or threading.Event()
        was_failsafe = None
        while not stop.is_set():
            msg = self.tick()
            if msg.failsafe != was_failsafe:
                print(f"[emulator] {'FAIL-SAFE: no command, EV charging OFF' if msg.failsafe else 'commands OK'}", flush=True)
                was_failsafe = msg.failsafe
            stop.wait(period_s)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--broker", default="localhost")
    p.add_argument("--port", type=int, default=1883)
    p.add_argument("--n-ev", type=int, default=8)
    p.add_argument("--timeout", type=float, default=10.0)
    a = p.parse_args()
    from evmg.deploy.bus import MqttBus
    bus = MqttBus(a.broker, a.port, client_id="esp32-emulator")
    print(f"[emulator] {a.n_ev} EV channels, publishing on {TOPIC_SENSORS} every 1 s (Ctrl+C to stop)", flush=True)
    try:
        Emulator(bus, n_ev=a.n_ev, timeout_s=a.timeout).serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        bus.close()


if __name__ == "__main__":
    main()
