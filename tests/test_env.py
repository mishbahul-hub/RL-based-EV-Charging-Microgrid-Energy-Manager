import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from evmg.config import BatteryCfg, load_config
from evmg.env import physics
from evmg.env.microgrid_env import MicrogridEnv
from evmg.env.safety import project_action


def test_soc_update_matches_formula():
    b = BatteryCfg(capacity_kwh=10, eta_ch=0.9, eta_dis=0.9)
    assert physics.battery_step(0.5, 2.0, b, 0.5) == pytest.approx(0.5 + 0.9 * 2 * 0.5 / 10)
    assert physics.battery_step(0.5, -2.0, b, 0.5) == pytest.approx(0.5 - 2 * 0.5 / (0.9 * 10))


def test_power_balance_and_loading():
    p = physics.grid_power(10.0, 20.0, -5.0, 8.0)
    assert p == pytest.approx(17.0)
    assert physics.loading_pct(p, 20.0, 0.85) == pytest.approx(100.0)
    assert physics.overload_kwh(70.0, 60.0, 0.25) == pytest.approx(2.5)
    assert physics.energy_cost(-3.0, 7.0, 2.0, 1.0) == pytest.approx(-6.0)


@pytest.mark.parametrize("cfg", ["configs/small.yaml", "configs/full.yaml"])
def test_env_api_and_random_rollouts(cfg):
    env = MicrogridEnv(cfg)
    check_env(env, warn=False)
    c = env.cfg
    for ep in range(20):
        obs, _ = env.reset(seed=ep)
        done, steps = False, 0
        while not done:
            obs, r, done, trunc, info = env.step(env.action_space.sample())
            steps += 1
            assert np.isfinite(obs).all() and np.isfinite(r)
            assert (env.remaining >= -1e-9).all()
            if env.has_bat:
                assert c.battery.soc_min - 1e-6 <= env.soc <= c.battery.soc_max + 1e-6
        assert steps == env.T
        # delivered energy never exceeds what was asked
        delivered = (env.log["p_ev"].sum() * c.ev.eta * env.dt)
        assert delivered <= env.sess.energy.sum() + 1e-6
        # with per-step bookkeeping, required = delivered + unmet
        assert env.sess.energy.sum() == pytest.approx(delivered + env.log["unmet_kwh"].sum(), abs=1e-6)


def test_full_power_charging_meets_every_ev():
    env = MicrogridEnv("configs/full.yaml", split="test")
    for d in env.dates[:10]:
        env.reset(options={"date": d})
        done = False
        while not done:
            _, _, done, _, _ = env.step(np.ones(env.action_space.shape))
        assert env.log["unmet_kwh"].sum() == pytest.approx(0.0, abs=1e-6)


def test_sessions_never_share_a_slot():
    env = MicrogridEnv("configs/full.yaml", split="train")
    for d in env.dates[:30]:
        env.reset(options={"date": d})
        S = env.sess
        for s in range(env.n):
            idx = np.flatnonzero(S.slot == s)
            for a, b in zip(idx[:-1], idx[1:]):
                assert S.dep[a] <= S.arr[b]


def test_safety_layer_keeps_limit_when_feasible():
    rng = np.random.default_rng(0)
    for _ in range(500):
        p_ev = rng.uniform(0, 7.2, 8)
        house, pv = rng.uniform(10, 50), rng.uniform(0, 20)
        lax = rng.uniform(-1, 10, 8)
        new_ev, new_bat, _ = project_action(p_ev, 5.0, house, pv, 60.0, 15.0, 15.0, lax)
        p_grid = new_ev.sum() + house + new_bat - pv
        if house - pv - 15.0 <= 60.0:          # feasible with zero EV power and full discharge
            assert p_grid <= 60.0 + 1e-6
        assert (new_ev >= -1e-12).all() and (new_ev <= p_ev + 1e-12).all()
        assert -15.0 - 1e-9 <= new_bat <= 5.0 + 1e-9


def test_safety_cuts_most_slack_first():
    new_ev, _, changed = project_action(np.array([7.0, 7.0]), 0.0, 50.0, 0.0, 60.0, 0.0, 0.0,
                                        np.array([0.5, 5.0]))
    assert changed and new_ev[0] == pytest.approx(7.0) and new_ev[1] == pytest.approx(3.0)


def test_safety_in_env_removes_overload():
    cfg = load_config("configs/full.yaml", **{"safety.enabled": True})
    env = MicrogridEnv(cfg, split="test")
    for d in env.dates[:15]:
        env.reset(options={"date": d})
        done = False
        while not done:
            _, _, done, _, _ = env.step(np.ones(env.action_space.shape))
        # remaining overload can only come from the house load itself (battery empty)
        over = env.log["overload_kwh"] > 1e-9
        assert (env.log["p_ev_total"][over] < 1e-6).all() or not over.any()
