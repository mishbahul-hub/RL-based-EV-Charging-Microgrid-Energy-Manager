"""Wrap a trained SB3 run as a Policy, so evaluation treats it like any baseline."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from evmg.baselines.base import Policy
from evmg.config import Config, from_dict
from evmg.env.microgrid_env import MicrogridEnv

ALGOS = {"sac": SAC, "ppo": PPO}


def run_config(run_dir: Path) -> Config:
    with open(Path(run_dir) / "config.yaml") as f:
        return from_dict(yaml.safe_load(f))


class SB3Policy(Policy):
    def __init__(self, run_dir: str | Path, which: str = "best", safety: bool | None = None):
        run_dir = Path(run_dir)
        with open(run_dir / "run_info.json") as f:
            self.info = json.load(f)
        self.cfg = run_config(run_dir)
        if safety is not None:
            self.cfg.safety.enabled = safety
        algo = self.info["algo"]
        model_file = run_dir / ("best_model.zip" if which == "best" else "final_model.zip")
        norm_file = run_dir / ("vecnorm_best.pkl" if which == "best" else "vecnorm_final.pkl")
        if which == "best" and not norm_file.exists():
            norm_file = run_dir / "vecnorm_final.pkl"
        self.model = ALGOS[algo].load(str(model_file), device="cpu")
        venv = DummyVecEnv([lambda: MicrogridEnv(self.cfg, split="test")])
        self.vecnorm = VecNormalize.load(str(norm_file), venv)
        self.vecnorm.training = False
        self.vecnorm.norm_reward = False
        self.name = f"{algo}"
        self.seed = self.info["seed"]
        self.run_name = run_dir.name

    def normalize(self, obs: np.ndarray) -> np.ndarray:
        return self.vecnorm.normalize_obs(obs[None, :].astype(np.float32))[0]

    def act(self, obs, env=None):
        action, _ = self.model.predict(self.normalize(obs), deterministic=True)
        return action
