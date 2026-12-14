import pytest

from evmg.baselines.lp_optimal import LPPolicy
from evmg.baselines.rule_based import RuleBasedPolicy
from evmg.baselines.uncontrolled import UncontrolledPolicy
from evmg.env.microgrid_env import MicrogridEnv
from evmg.eval.metrics import run_episode


@pytest.mark.parametrize("cfg", ["configs/small.yaml", "configs/full.yaml"])
def test_lp_replay_matches_lp_objective(cfg):
    """The LP schedule, replayed through env.step, must score exactly what the LP computed."""
    env = MicrogridEnv(cfg, split="test")
    lp = LPPolicy()
    for d in env.dates[:8]:
        res = run_episode(env, lp, d)
        offset = env.log["base_cost"].sum() if env.cfg.reward.subtract_base_cost else 0.0
        lp_value = lp.sol["objective"] - offset
        replay = -res["return"] * env.cfg.reward.cost_scale
        assert replay == pytest.approx(lp_value, rel=1e-3, abs=1e-2)


def test_method_ordering_on_test_days():
    env = MicrogridEnv("configs/full.yaml", split="test")
    for d in env.dates[:10]:
        lp = run_episode(env, LPPolicy(), d)
        rule = run_episode(env, RuleBasedPolicy(), d)
        unc = run_episode(env, UncontrolledPolicy(), d)
        assert lp["return"] >= rule["return"] - 1e-6
        assert lp["return"] >= unc["return"] - 1e-6
        assert rule["ev_unmet_kwh"] == pytest.approx(0.0, abs=1e-6)
        assert unc["ev_unmet_kwh"] == pytest.approx(0.0, abs=1e-6)
