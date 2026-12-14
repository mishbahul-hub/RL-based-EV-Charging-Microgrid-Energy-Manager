"""Train SAC or PPO (Stable-Baselines3) on the microgrid env.

  python -m evmg.agents.train --algo sac --config configs/small.yaml --seed 0 --timesteps 50000
  python -m evmg.agents.train --algo ppo --config configs/full.yaml --seed 1 --timesteps 500000

Output folder runs/<algo>_<config name>_s<seed>/ holds:
  config.yaml, run_info.json        what was trained
  best_model.zip, vecnorm_best.pkl  best model on the validation split (use this for evaluation)
  final_model.zip, vecnorm_final.pkl
  tb/                               TensorBoard logs (rollout/, eval/, metrics/ for cost, unmet, overload)
  evaluations.npz                   validation rewards over time
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

from evmg.config import Config, load_config, resolve
from evmg.env.microgrid_env import MicrogridEnv

ALGOS = {"sac": SAC, "ppo": PPO}

DEFAULT_HPARAMS = {
    "sac": dict(learning_rate=3e-4, batch_size=256, buffer_size=200_000, gamma=0.99,
                learning_starts=5_000, train_freq=1, gradient_steps=1, tau=0.005,
                policy_kwargs=dict(net_arch=[256, 256])),
    "ppo": dict(learning_rate=3e-4, n_steps=768, batch_size=256, n_epochs=10, gamma=0.99,
                gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]))),
}
DEFAULT_N_ENVS = {"sac": 4, "ppo": 8}


class SaveVecNormalize(BaseCallback):
    """Called by EvalCallback on a new best model: save the matching normalisation statistics."""

    def __init__(self, path: Path):
        super().__init__()
        self.path = path

    def _on_step(self) -> bool:
        self.model.get_vec_normalize_env().save(str(self.path))
        return True


class EpisodeMetrics(BaseCallback):
    """Log per-episode cost, unmet energy, overload and battery use (not only the reward)."""

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            m = info.get("ep_metrics")
            if m:
                for k, v in m.items():
                    self.logger.record_mean(f"metrics/{k}", v)
        return True


def make_envs(cfg: Config, n_envs: int, seed: int):
    train_env = make_vec_env(lambda: MicrogridEnv(cfg, split="train"), n_envs=n_envs, seed=seed)
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, gamma=0.99, clip_obs=10.0)
    eval_env = make_vec_env(lambda: MicrogridEnv(cfg, split="val", sequential=True), n_envs=1, seed=seed + 10_000)
    eval_env = VecNormalize(eval_env, training=False, norm_obs=True, norm_reward=False, clip_obs=10.0)
    return train_env, eval_env


def train(algo: str, config: str, seed: int = 0, timesteps: int = 500_000, n_envs: int | None = None,
          eval_freq: int = 10_000, run_dir: str | None = None, overrides: dict | None = None,
          hparams: dict | None = None, progress_bar: bool = False) -> Path:
    cfg = load_config(config, **(overrides or {}))
    n_envs = n_envs or DEFAULT_N_ENVS[algo]
    out = resolve(run_dir) if run_dir else resolve("runs") / f"{algo}_{cfg.name}_s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    cfg.save(out / "config.yaml")

    train_env, eval_env = make_envs(cfg, n_envs, seed)
    n_val = len(eval_env.venv.envs[0].unwrapped.dates)
    hp = {**DEFAULT_HPARAMS[algo], **(hparams or {})}
    model = ALGOS[algo]("MlpPolicy", train_env, seed=seed, device="cpu", verbose=0,
                        tensorboard_log=str(out / "tb"), **hp)

    eval_cb = EvalCallback(
        eval_env, n_eval_episodes=n_val, eval_freq=max(eval_freq // n_envs, 1),
        best_model_save_path=str(out), log_path=str(out), deterministic=True,
        callback_on_new_best=SaveVecNormalize(out / "vecnorm_best.pkl"),
    )
    info = {"algo": algo, "config": str(config), "config_name": cfg.name, "seed": seed,
            "timesteps": timesteps, "n_envs": n_envs, "hparams": {k: str(v) for k, v in hp.items()},
            "overrides": overrides or {}}
    with open(out / "run_info.json", "w") as f:
        json.dump(info, f, indent=1)

    t0 = time.time()
    model.learn(timesteps, callback=CallbackList([eval_cb, EpisodeMetrics()]), tb_log_name="run",
                progress_bar=progress_bar)
    model.save(out / "final_model")
    train_env.save(str(out / "vecnorm_final.pkl"))
    info["train_seconds"] = round(time.time() - t0, 1)
    info["best_val_reward"] = float(eval_cb.best_mean_reward)
    with open(out / "run_info.json", "w") as f:
        json.dump(info, f, indent=1)
    print(f"[{out.name}] done in {info['train_seconds']:.0f}s, best validation reward {info['best_val_reward']:.3f}")
    return out


def _parse_overrides(items: list[str]) -> dict:
    out = {}
    for item in items:
        k, v = item.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", choices=list(ALGOS), default="sac")
    p.add_argument("--config", default="configs/full.yaml")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seeds", type=int, nargs="*", help="train several seeds one after another")
    p.add_argument("--timesteps", type=int, default=500_000)
    p.add_argument("--n-envs", type=int, default=None)
    p.add_argument("--eval-freq", type=int, default=10_000)
    p.add_argument("--run-dir", default=None)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help='config overrides, e.g. --set reward.lambda_unmet=60 safety.enabled=true')
    p.add_argument("--progress", action="store_true")
    a = p.parse_args()
    for seed in (a.seeds or [a.seed]):
        train(a.algo, a.config, seed, a.timesteps, a.n_envs, a.eval_freq,
              a.run_dir if not a.seeds else None, _parse_overrides(a.set), progress_bar=a.progress)


if __name__ == "__main__":
    main()
