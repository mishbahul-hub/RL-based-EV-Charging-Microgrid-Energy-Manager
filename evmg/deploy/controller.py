"""Laptop-side controller: trained policy + safety layer + MQTT, driving the 12 V model.

  # with a broker (Mosquitto) and the emulator or the real ESP32:
  python -m evmg.deploy.controller --run runs/sac_full_s0 --date 2025-07-23
  # no broker needed: emulator runs inside this process
  python -m evmg.deploy.controller --run runs/sac_full_s0 --local
  # a baseline instead of a trained run:
  python -m evmg.deploy.controller --policy rule --config configs/full.yaml --local

Every control step (one simulated 15-min step = --step-seconds of wall time):
  1. build the observation from the digital twin of the demo day (price, PV and
     house load are replayed from data; EVs and battery follow the measurements);
  2. policy -> action -> kW -> safety layer (always on here);
  3. publish the command (PWM duties, battery set-point, solar-emulation set-point);
  4. collect sensor messages for the step, average the measured powers;
  5. advance the twin with the MEASURED powers and log the step to SQLite
     (the Streamlit dashboard reads that file).
If this program stops, the ESP32 fail-safe switches EV charging off after 10 s.
"""
from __future__ import annotations

import argparse
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

from evmg.baselines.lp_optimal import LPPolicy
from evmg.baselines.rule_based import RuleBasedPolicy
from evmg.baselines.uncontrolled import UncontrolledPolicy
from evmg.config import Config, load_config, resolve
from evmg.deploy.messages import TOPIC_CMD, TOPIC_SENSORS, CmdMsg, SensorMsg
from evmg.deploy.scaling import Scaling
from evmg.env.microgrid_env import MicrogridEnv

DEFAULT_DB = "deploy_logs/demo.sqlite"
HOLD_SECONDS = 2.5   # reuse a sensor reading this recent when a step receives none
BASELINES = {"rule": RuleBasedPolicy, "uncontrolled": UncontrolledPolicy, "lp": LPPolicy}

SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE steps (step INTEGER PRIMARY KEY, hour REAL, price REAL, pv_kw REAL, house_kw REAL,
  cmd_ev_kw REAL, meas_ev_kw REAL, cmd_bat_kw REAL, meas_bat_kw REAL, p_grid_kw REAL, loading_pct REAL,
  soc REAL, cost REAL, cum_cost REAL, ref_cum_cost REAL, unmet_kwh REAL, safety INTEGER,
  n_msgs INTEGER, failsafe INTEGER, wall_ts REAL);
CREATE TABLE slots (step INTEGER, slot INTEGER, connected INTEGER, remaining_kwh REAL, hours_left REAL,
  power_kw REAL, PRIMARY KEY (step, slot));
"""


class Controller:
    def __init__(self, bus, policy, cfg: Config, date: str, scaling: Scaling | None = None,
                 hw_evs: int | None = None, hw_battery: bool = True, safety: bool = True,
                 db_path: str | Path = DEFAULT_DB, wait=time.sleep, policy_name: str = ""):
        self.bus, self.policy, self.cfg, self.wait = bus, policy, cfg, wait
        self.scaling = scaling or Scaling()
        self.safety = safety
        self.twin = MicrogridEnv(cfg, split="test")
        self.twin.reset(options={"date": date})
        self.policy.reset(self.twin)
        self.hw_evs = self.twin.n if hw_evs is None else min(hw_evs, self.twin.n)
        self.hw_battery = hw_battery and self.twin.has_bat
        self.ref_cum = self._reference_cost(date)
        self.cum_cost = 0.0
        self.seq = 0
        self._msgs: list[SensorMsg] = []
        self._last: tuple[float, SensorMsg] | None = None   # (receive time, message)
        self._lock = threading.Lock()
        bus.subscribe(TOPIC_SENSORS, self._on_sensor)
        self.db = self._open_db(resolve(db_path), {
            "policy": policy_name or getattr(policy, "name", "policy"), "date": date, "config": cfg.name,
            "dt_hours": cfg.episode.dt_hours, "start_hour": cfg.episode.start_hour,
            "step_seconds": self.scaling.step_seconds, "p_limit_kw": self.twin.p_limit,
            "n_slots": self.twin.n, "hw_evs": self.hw_evs, "started": time.time()})

    def _reference_cost(self, date: str) -> np.ndarray:
        env = MicrogridEnv(self.cfg, split="test", data=self.twin.data)
        env.reset(options={"date": date})
        pol = UncontrolledPolicy()
        done, obs = False, None
        while not done:
            obs, _, done, _, _ = env.step(pol.act(obs, env))
        return np.cumsum(env.log["cost"])

    @staticmethod
    def _open_db(path: Path, meta: dict) -> sqlite3.Connection:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path.unlink()
        db = sqlite3.connect(str(path), check_same_thread=False)
        db.executescript(SCHEMA)
        db.executemany("INSERT INTO meta VALUES (?, ?)", [(k, str(v)) for k, v in meta.items()])
        db.commit()
        return db

    def _on_sensor(self, topic: str, payload: str) -> None:
        msg = SensorMsg.from_json(payload)
        with self._lock:
            self._msgs.append(msg)
            self._last = (time.time(), msg)

    def _measured(self, msgs: list[SensorMsg], cmd_ev: np.ndarray, cmd_bat: float):
        s = self.scaling
        ev = cmd_ev.copy()
        bat = cmd_bat
        if msgs:
            for i in range(min(self.hw_evs, len(msgs[-1].ev))):
                ev[i] = s.w_to_kw(float(np.mean([m.ev[i].p for m in msgs])))
            if self.hw_battery:
                bat = s.w_to_kw(float(np.mean([m.battery.p for m in msgs])))
        else:  # hardware silent: assume nothing flowed on hardware channels
            ev[: self.hw_evs] = 0.0
            if self.hw_battery:
                bat = 0.0
        return ev, bat

    def step(self) -> dict:
        tw, s, t = self.twin, self.scaling, self.twin.t
        obs = tw._obs()
        p_ev, p_bat = tw.action_to_power(self.policy.act(obs, tw))
        intervened = False
        if self.safety:
            p_ev, p_bat, intervened = tw.safety_project(p_ev, p_bat)

        self.seq += 1
        duty = (p_ev / self.cfg.ev.p_max_kw).tolist()
        cmd = CmdMsg(seq=self.seq, step=t, ev_duty=duty, bat_power_w=s.kw_to_w(p_bat),
                     pv_emulation_w=s.kw_to_w(float(tw.pv[t])))
        with self._lock:
            self._msgs.clear()
        self.bus.publish(TOPIC_CMD, cmd.to_json())
        self.wait(s.step_seconds)
        with self._lock:
            msgs = [m for m in self._msgs if not m.failsafe]
            failsafe = any(m.failsafe for m in self._msgs)
            if not self._msgs and self._last and time.time() - self._last[0] <= HOLD_SECONDS                     and not self._last[1].failsafe:
                msgs = [self._last[1]]   # step shorter than the sensor period: hold the latest reading

        meas_ev, meas_bat = self._measured(msgs, p_ev, p_bat)
        hour = tw.hour_of_day(t)
        remaining_before = tw.remaining.copy()
        hours_left = tw.time_left_h()
        connected = tw.connected.copy()
        _, _, done, _, info = tw.apply_powers(meas_ev, meas_bat, intervened)
        self.cum_cost += info["cost"]
        row = dict(step=t, hour=hour, price=float(tw.day.price[t]), pv_kw=float(tw.pv[t]),
                   house_kw=float(tw.house[t]), cmd_ev_kw=float(p_ev.sum()), meas_ev_kw=float(tw.log["p_ev_total"][t]),
                   cmd_bat_kw=float(p_bat), meas_bat_kw=float(tw.log["p_bat"][t]), p_grid_kw=float(info["p_grid"]),
                   loading_pct=float(info["loading"]), soc=float(tw.soc), cost=float(info["cost"]),
                   cum_cost=self.cum_cost, ref_cum_cost=float(self.ref_cum[t]), unmet_kwh=float(info["unmet_kwh"]),
                   safety=int(intervened), n_msgs=len(msgs), failsafe=int(failsafe), wall_ts=time.time())
        self.db.execute(f"INSERT INTO steps ({','.join(row)}) VALUES ({','.join('?' * len(row))})", list(row.values()))
        self.db.executemany("INSERT INTO slots VALUES (?, ?, ?, ?, ?, ?)", [
            (t, i, int(connected[i]), float(remaining_before[i]), float(hours_left[i]), float(tw.log["p_ev"][t][i]))
            for i in range(tw.n)])
        self.db.commit()
        row["done"] = done
        return row

    def run(self, verbose: bool = True) -> dict:
        done = False
        while not done:
            row = self.step()
            done = row["done"]
            if verbose:
                print(f"step {row['step']:3d}  {int(row['hour']):02d}:{int(row['hour'] % 1 * 60):02d}  "
                      f"EV {row['meas_ev_kw']:5.1f} kW  bat {row['meas_bat_kw']:+5.1f} kW  "
                      f"load {row['loading_pct']:5.1f}%  cost Rs.{row['cum_cost']:7.0f} "
                      f"(uncontrolled Rs.{row['ref_cum_cost']:7.0f}){'  SAFETY' if row['safety'] else ''}"
                      f"{'  NO SENSOR DATA' if row['n_msgs'] == 0 else ''}")
        L = self.twin.log
        summary = {"cost_inr": float(L["cost"].sum()), "uncontrolled_cost_inr": float(self.ref_cum[-1]),
                   "unmet_kwh": float(L["unmet_kwh"].sum()), "peak_loading_pct": float(L["loading"].max())}
        if verbose:
            print(f"done: cost Rs.{summary['cost_inr']:.0f} vs uncontrolled Rs.{summary['uncontrolled_cost_inr']:.0f}, "
                  f"unmet {summary['unmet_kwh']:.2f} kWh, peak loading {summary['peak_loading_pct']:.0f} %")
        return summary


def make_policy(run: str | None, policy: str | None, config: str):
    if run:
        from evmg.agents.policies import SB3Policy
        pol = SB3Policy(resolve(run))
        return pol, pol.cfg, pol.run_name
    pol = BASELINES[policy or "rule"]()
    return pol, load_config(config), pol.name


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", help="trained run folder (runs/...)")
    p.add_argument("--policy", choices=list(BASELINES), help="use a baseline instead of a trained run")
    p.add_argument("--config", default="configs/full.yaml", help="config for --policy (a run uses its own)")
    p.add_argument("--date", default=None, help="demo day (default: first test day)")
    p.add_argument("--step-seconds", type=float, default=3.0)
    p.add_argument("--hw-evs", type=int, default=None, help="EV slots wired to hardware (rest are simulated)")
    p.add_argument("--no-hw-battery", action="store_true", help="battery is simulated, not on hardware")
    p.add_argument("--no-safety", action="store_true")
    p.add_argument("--broker", default="localhost")
    p.add_argument("--port", type=int, default=1883)
    p.add_argument("--local", action="store_true", help="run the ESP32 emulator in-process (no broker)")
    p.add_argument("--db", default=DEFAULT_DB)
    a = p.parse_args()

    if a.step_seconds < 2.0:
        print("warning: --step-seconds below 2 s is shorter than two sensor periods (1 s); measured powers "
              "will lag the commands and EVs may miss energy. Use >= 2 s for demos.")
    pol, cfg, name = make_policy(a.run, a.policy, a.config)
    date = a.date or MicrogridEnv(cfg, split="test").dates[0]
    stop = threading.Event()
    if a.local:
        from evmg.deploy.bus import LocalBus
        from evmg.deploy.esp32_emulator import Emulator
        bus = LocalBus()
        emu = Emulator(bus, n_ev=cfg.ev.n_slots)
        threading.Thread(target=emu.serve_forever, kwargs={"stop": stop}, daemon=True).start()
    else:
        from evmg.deploy.bus import MqttBus
        bus = MqttBus(a.broker, a.port, client_id="laptop-controller")
    print(f"controller: {name} on {date}, {a.step_seconds:g} s per step, safety {'off' if a.no_safety else 'on'}")
    ctl = Controller(bus, pol, cfg, date, Scaling(step_seconds=a.step_seconds), a.hw_evs,
                     not a.no_hw_battery, not a.no_safety, a.db, policy_name=name)
    try:
        ctl.run()
    except KeyboardInterrupt:
        print("stopped: the ESP32 fail-safe will switch EV charging off within 10 s")
    finally:
        stop.set()
        bus.close()


if __name__ == "__main__":
    main()
