"""The microgrid environment (Gymnasium).

One episode = one 24-h window (default 09:00 -> 09:00 next day) of one date from
the chosen split. At every step the agent sets the charging power of each EV slot
and the home-battery power; the env applies physics, computes the reward and
moves time forward.

Order inside step(t):
  1. action -> kW (rated power, energy still needed, battery SoC limits)
  2. optional safety layer (transformer limit)
  3. power balance, cost, transformer loading
  4. EV energy and battery SoC update
  5. t -> t+1: EVs whose departure step is t+1 leave (their missing energy is
     the "unmet" penalty of this step); new EVs arrive into free slots.
"""
from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from evmg.config import Config, load_config
from evmg.data.schema import DayData, MicrogridData
from evmg.env import physics
from evmg.env.safety import project_action

_DATA_CACHE: dict[tuple, MicrogridData] = {}
PRICE_NORM = 10.0     # Rs./kWh
ENERGY_NORM = 30.0    # kWh


def get_data(cfg: Config) -> MicrogridData:
    look = max(list(cfg.obs.price_lookahead_h) + list(cfg.obs.pv_lookahead_h) + [0]) + cfg.episode.dt_hours
    key = (str(cfg.data.path), cfg.episode.dt_hours, cfg.episode.start_hour, look)
    if key not in _DATA_CACHE:
        _DATA_CACHE[key] = MicrogridData(cfg.data.path, cfg.episode.dt_hours, cfg.episode.start_hour, look)
    return _DATA_CACHE[key]


@dataclass
class Sessions:
    """EV sessions accepted for this episode (fixed at reset: they do not depend on actions)."""
    arr: np.ndarray        # first connected step
    dep: np.ndarray        # departure step (not connected from this step on)
    energy: np.ndarray     # kWh wanted (capped to what is deliverable)
    slot: np.ndarray       # slot index
    ids: np.ndarray
    n_rejected: int        # arrivals that found no free slot


class MicrogridEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: Config | str = "configs/full.yaml", split: str = "train",
                 data: MicrogridData | None = None, sequential: bool = False):
        """sequential=True: each reset() takes the next date of the split in order (for evaluation)."""
        super().__init__()
        self.sequential = sequential
        self._next = 0
        self.cfg = load_config(config) if isinstance(config, str) else config
        c = self.cfg
        self.data = data or get_data(c)
        self.split = split
        self.dates = list(self.data.splits[split])
        if not self.dates:
            raise ValueError(f"split '{split}' has no usable days")
        self.dt = c.episode.dt_hours
        self.T = c.episode.steps
        self.n = c.ev.n_slots
        self.has_bat = c.battery.enabled
        self.p_limit = c.transformer.p_limit_kw
        self.price_la = [int(round(h / self.dt)) for h in c.obs.price_lookahead_h]
        self.pv_la = [int(round(h / self.dt)) for h in c.obs.pv_lookahead_h]

        obs_dim = 2 + 1 + len(self.price_la) + 1 + len(self.pv_la) + 3 + 4 * self.n
        self.observation_space = gym.spaces.Box(-10.0, 10.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(self.n + int(self.has_bat),), dtype=np.float32)
        self.day: DayData | None = None

    # ------------------------------------------------------------------ setup
    def _accept_sessions(self, day: DayData) -> Sessions:
        c = self.cfg
        idx = np.arange(len(day.arr_step))
        k = c.ev.max_sessions_per_day
        if k is not None and len(idx) > k:
            rng = np.random.default_rng(int(day.date.replace("-", "")))   # same subset for every method
            idx = np.sort(rng.choice(idx, size=k, replace=False))
        free_at = np.zeros(self.n, dtype=int)  # step from which each slot is free
        arr, dep, energy, slot, ids = [], [], [], [], []
        rejected = 0
        for i in idx:
            a, d = int(day.arr_step[i]), int(day.dep_step[i])
            free = np.flatnonzero(free_at <= a)
            if len(free) == 0:
                rejected += 1
                continue
            s = int(free[0])
            free_at[s] = d
            deliverable = c.ev.eta * c.ev.p_max_kw * (d - a) * self.dt
            arr.append(a); dep.append(d); slot.append(s); ids.append(day.session_ids[i])
            energy.append(min(float(day.energy_kwh[i]), deliverable))
        return Sessions(np.array(arr, dtype=int), np.array(dep, dtype=int), np.array(energy, dtype=float),
                        np.array(slot, dtype=int), np.array(ids, dtype=object), rejected)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        if "date" in options:
            date = options["date"]
        elif "day_index" in options:
            date = self.dates[options["day_index"] % len(self.dates)]
        elif self.sequential:
            date = self.dates[self._next % len(self.dates)]
            self._next += 1
        else:
            date = self.dates[self.np_random.integers(len(self.dates))]
        c = self.cfg
        self.day = self.data.day(date)
        self.sess = self._accept_sessions(self.day)
        self.house = self.day.house_kw * c.house.scale
        self.pv = self.day.pv_per_kwp * c.pv.kwp
        self.t = 0
        self.soc = c.battery.soc_init if self.has_bat else 0.0
        self.slot_sess = np.full(self.n, -1, dtype=int)   # session index in each slot, -1 = empty
        self.remaining = np.zeros(self.n)
        self.last_loading = physics.loading_pct(self.house[0] - self.pv[0], c.transformer.s_rated_kva, c.transformer.pf)
        self.unmet_total = 0.0
        self._arrivals(0)
        self.log = {k: np.zeros(self.T) for k in
                    ("p_ev_total", "p_bat", "house", "pv", "p_grid", "price", "soc", "loading",
                     "cost", "base_cost", "overload_kwh", "unmet_kwh", "bat_kwh", "reward", "safety")}
        self.log["p_ev"] = np.zeros((self.T, self.n))
        return self._obs(), {"date": date}

    def _arrivals(self, t: int) -> None:
        for j in np.flatnonzero(self.sess.arr == t):
            s = self.sess.slot[j]
            self.slot_sess[s] = j
            self.remaining[s] = self.sess.energy[j]

    def _departures(self, t: int) -> float:
        unmet = 0.0
        for s in range(self.n):
            j = self.slot_sess[s]
            if j >= 0 and self.sess.dep[j] == t:
                unmet += max(0.0, self.remaining[s])
                self.slot_sess[s] = -1
                self.remaining[s] = 0.0
        return unmet

    # ---------------------------------------------------------------- helpers
    @property
    def connected(self) -> np.ndarray:
        return self.slot_sess >= 0

    def time_left_h(self) -> np.ndarray:
        dep = np.where(self.connected, self.sess.dep[np.maximum(self.slot_sess, 0)] if len(self.sess.dep) else 0, self.t)
        return (dep - self.t) * self.dt

    def laxity_h(self) -> np.ndarray:
        """Spare hours before the EV must charge at full power to finish (negative = already late)."""
        need_h = self.remaining / (self.cfg.ev.eta * self.cfg.ev.p_max_kw)
        return np.where(self.connected, self.time_left_h() - need_h, 0.0)

    def hour_of_day(self, t: int | None = None) -> float:
        t = self.t if t is None else t
        return (self.cfg.episode.start_hour + t * self.dt) % 24.0

    def battery_limits(self) -> tuple[float, float]:
        if not self.has_bat:
            return 0.0, 0.0
        return physics.battery_limits(self.soc, self.cfg.battery, self.dt)

    def _obs(self) -> np.ndarray:
        t = min(self.t, self.T - 1)
        ang = 2 * np.pi * self.hour_of_day(t) / 24.0
        price = self.day.price
        parts = [
            [np.sin(ang), np.cos(ang)],
            [price[t] / PRICE_NORM],
            [price[t + k] / PRICE_NORM for k in self.price_la],
            [self.pv[t] / self.p_limit],
            [self.pv[t + k] / self.p_limit for k in self.pv_la],
            [self.house[t] / self.p_limit, self.soc, self.last_loading / 100.0],
        ]
        slots = np.stack([
            self.connected.astype(float),
            self.remaining / ENERGY_NORM,
            self.time_left_h() / 24.0,
            self.laxity_h() / 24.0,
        ], axis=1).ravel()
        obs = np.concatenate([np.concatenate([np.asarray(p, dtype=float) for p in parts]), slots])
        return np.clip(obs, -10, 10).astype(np.float32)

    # ------------------------------------------------------------------- step
    def action_to_power(self, action: np.ndarray) -> tuple[np.ndarray, float]:
        """Scale [-1, 1] actions to feasible kW (before the safety layer)."""
        c = self.cfg
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        want = (a[: self.n] + 1.0) / 2.0 * c.ev.p_max_kw
        caps = physics.ev_power_caps(self.remaining, self.connected, c.ev.p_max_kw, c.ev.eta, self.dt)
        p_ev = np.minimum(want, caps)
        p_bat = 0.0
        if self.has_bat:
            ch_max, dis_max = self.battery_limits()
            p_bat = float(np.clip(a[self.n] * c.battery.p_max_kw, -dis_max, ch_max))
        return p_ev, p_bat

    def safety_project(self, p_ev: np.ndarray, p_bat: float) -> tuple[np.ndarray, float, bool]:
        ch_max, dis_max = self.battery_limits()
        return project_action(p_ev, p_bat, self.house[self.t], self.pv[self.t], self.p_limit, ch_max, dis_max,
                              self.laxity_h())

    def step(self, action):
        p_ev, p_bat = self.action_to_power(action)
        intervened = False
        if self.cfg.safety.enabled:
            p_ev, p_bat, intervened = self.safety_project(p_ev, p_bat)
        return self.apply_powers(p_ev, p_bat, intervened)

    def apply_powers(self, p_ev: np.ndarray, p_bat: float, intervened: bool = False):
        """Advance one step with given bus-side powers (kW). Powers are clipped to what is feasible.

        step() uses this after scaling the action; the deployment controller uses it with the powers the
        hardware actually measured, so the digital twin follows reality."""
        c, t, dt = self.cfg, self.t, self.dt
        caps = physics.ev_power_caps(self.remaining, self.connected, c.ev.p_max_kw, c.ev.eta, dt)
        p_ev = np.clip(np.asarray(p_ev, dtype=float), 0.0, caps)
        if self.has_bat:
            ch_max, dis_max = self.battery_limits()
            p_bat = float(np.clip(p_bat, -dis_max, ch_max))
        else:
            p_bat = 0.0
        house, pv, price = self.house[t], self.pv[t], self.day.price[t]

        p_grid = physics.grid_power(p_ev.sum(), house, p_bat, pv)
        cost = physics.energy_cost(p_grid, price, c.grid.export_price, dt)
        over = physics.overload_kwh(p_grid, self.p_limit, dt)
        loading = physics.loading_pct(p_grid, c.transformer.s_rated_kva, c.transformer.pf)
        bat_kwh = abs(p_bat) * dt

        self.remaining = np.maximum(self.remaining - c.ev.eta * p_ev * dt, 0.0)
        if self.has_bat:
            self.soc = float(np.clip(physics.battery_step(self.soc, p_bat, c.battery, dt),
                                     c.battery.soc_min - 1e-9, c.battery.soc_max + 1e-9))

        self.t += 1
        unmet = self._departures(self.t)
        self.unmet_total += unmet
        if self.t < self.T:
            self._arrivals(self.t)
        self.last_loading = loading

        r = c.reward
        # cost the site would pay with no EVs and no battery: outside the agent's control
        base_cost = physics.energy_cost(house - pv, price, c.grid.export_price, dt)
        shaping = r.laxity_shaping * float(np.sum(np.maximum(0.0, -self.laxity_h()))) * dt
        penalty = ((cost - base_cost if r.subtract_base_cost else cost)
                   + (r.lambda_overload * over if c.transformer.enforce else 0.0)
                   + r.lambda_unmet * unmet + r.lambda_battery * bat_kwh + shaping)
        reward = -penalty / r.cost_scale

        L = self.log
        for k, v in (("p_ev_total", p_ev.sum()), ("p_bat", p_bat), ("house", house), ("pv", pv),
                     ("p_grid", p_grid), ("price", price), ("soc", self.soc), ("loading", loading),
                     ("cost", cost), ("base_cost", base_cost), ("overload_kwh", over), ("unmet_kwh", unmet), ("bat_kwh", bat_kwh),
                     ("reward", reward), ("safety", float(intervened))):
            L[k][t] = v
        L["p_ev"][t] = p_ev

        terminated = self.t >= self.T
        info = {"cost": cost, "overload_kwh": over, "unmet_kwh": unmet, "bat_kwh": bat_kwh,
                "loading": loading, "p_grid": p_grid, "safety": intervened}
        if terminated:  # episode totals, logged to TensorBoard to catch reward hacking
            info["ep_metrics"] = {
                "cost_inr": float(L["cost"].sum()),
                "unmet_kwh": float(L["unmet_kwh"].sum()),
                "overload_kwh": float(L["overload_kwh"].sum()),
                "peak_loading_pct": float(L["loading"].max()),
                "battery_kwh": float(L["bat_kwh"].sum()),
            }
        return self._obs(), float(reward), terminated, False, info
