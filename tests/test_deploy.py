import sqlite3

import numpy as np
import pytest

from evmg.baselines.rule_based import RuleBasedPolicy
from evmg.config import load_config
from evmg.deploy.bus import LocalBus
from evmg.deploy.controller import Controller
from evmg.deploy.esp32_emulator import Emulator
from evmg.deploy.messages import TOPIC_CMD, TOPIC_SENSORS, Branch, CmdMsg, SensorMsg
from evmg.deploy.scaling import Scaling


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_messages_round_trip():
    cmd = CmdMsg(seq=3, step=7, ev_duty=[0.2, 1.5, -1], bat_power_w=-2.0, pv_emulation_w=4.0)
    back = CmdMsg.from_json(cmd.to_json())
    assert back.ev_duty == [0.2, 1.0, 0.0] and back.bat_power_w == -2.0
    s = SensorMsg(ts=1.0, seq=1, bus_v=12.0, pv=Branch(12, 0.1, 1.2), grid=Branch(12, 1, 12),
                  battery=Branch(12, 0, 0, 0.5), ev=[Branch(11.5, 0.5, 5.8, 0.4)])
    assert SensorMsg.from_json(s.to_json()) == SensorMsg.from_json(s.to_json())
    assert SensorMsg.from_json(s.to_json()).ev[0].p == 5.8


def test_emulator_failsafe_after_timeout():
    bus, clock = LocalBus(), FakeClock()
    emu = Emulator(bus, n_ev=2, clock=clock, timeout_s=10.0)
    assert emu.tick().failsafe                       # no command yet
    bus.publish(TOPIC_CMD, CmdMsg(seq=1, step=0, ev_duty=[1.0, 0.5]).to_json())
    clock.t += 5
    msg = emu.tick()
    assert not msg.failsafe and msg.ev[0].p > 6.0 and 3.0 < msg.ev[1].p < 4.0
    clock.t += 6                                     # 11 s since the last command
    msg = emu.tick()
    assert msg.failsafe and all(e.p == 0.0 for e in msg.ev)
    bus.publish(TOPIC_CMD, CmdMsg(seq=2, step=1, ev_duty=[1.0, 0.0]).to_json())
    assert not emu.tick().failsafe                   # recovers on the next command


def test_controller_runs_a_compressed_day_end_to_end(tmp_path):
    cfg = load_config("configs/full.yaml")
    bus, clock = LocalBus(), FakeClock()
    emu = Emulator(bus, n_ev=cfg.ev.n_slots, clock=clock)
    received = []
    bus.subscribe(TOPIC_SENSORS, lambda t, p: received.append(p))

    def wait(seconds):  # fake time: the emulator publishes once per simulated second
        for _ in range(int(seconds)):
            clock.t += 1
            emu.tick()

    ctl = Controller(bus, RuleBasedPolicy(), cfg, "2025-07-23", Scaling(step_seconds=3), wait=wait,
                     db_path=tmp_path / "demo.sqlite")
    summary = ctl.run(verbose=False)
    assert len(received) == 3 * ctl.twin.T
    # the twin followed the hardware: measured EV energy ~ 97 % of commanded (converter loss)
    L = ctl.twin.log
    assert L["p_ev_total"].sum() > 0
    db = sqlite3.connect(tmp_path / "demo.sqlite")
    rows = db.execute("SELECT cmd_ev_kw, meas_ev_kw, n_msgs, failsafe FROM steps").fetchall()
    assert len(rows) == ctl.twin.T
    cmd = np.array([r[0] for r in rows]); meas = np.array([r[1] for r in rows])
    active = cmd > 0.5
    assert np.allclose(meas[active] / cmd[active], 0.97, atol=0.05)
    assert all(r[2] == 3 and r[3] == 0 for r in rows)
    # safety layer on: no overload caused by EV charging; rule-based is far cheaper than uncontrolled
    assert summary["cost_inr"] < summary["uncontrolled_cost_inr"]
    assert summary["unmet_kwh"] < 1.0
    assert db.execute("SELECT COUNT(*) FROM slots").fetchone()[0] == ctl.twin.T * cfg.ev.n_slots


def test_controller_without_sensor_data_charges_nothing(tmp_path):
    cfg = load_config("configs/full.yaml")
    bus = LocalBus()                                 # no emulator: hardware is silent
    ctl = Controller(bus, RuleBasedPolicy(), cfg, "2025-07-23", Scaling(step_seconds=0), wait=lambda s: None,
                     db_path=tmp_path / "x.sqlite")
    for _ in range(5):
        row = ctl.step()
        assert row["meas_ev_kw"] == pytest.approx(0.0) and row["n_msgs"] == 0
