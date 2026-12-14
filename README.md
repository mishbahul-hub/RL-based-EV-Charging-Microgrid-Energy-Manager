# RL-based EV Charging & Microgrid Energy Manager (software)

A reinforcement-learning agent (SAC; PPO for comparison) schedules EV charging and a home battery in a
hostel microgrid in Silchar. Its goals are a low energy bill, no transformer overload, and every EV
charged by departure. It is compared with uncontrolled charging, a rule-based controller and a
perfect-foresight LP optimum. The trained policy then drives a 12 V hardware model, or its software
emulator, over MQTT.

```
data (synthetic | ACN + NREL/PVGIS)  ->  Gymnasium env (+ safety layer, pandapower)  ->  SAC / PPO (SB3)
      ->  evaluation vs uncontrolled / rule / LP  ->  controller + MQTT + ESP32 (emulator) + Streamlit
```

## Setup

Uses [uv](https://docs.astral.sh/uv/) and Python 3.12. uv installs Python 3.12 if it is missing.

```bash
uv sync --all-extras          # all dependencies, including deploy (MQTT, Streamlit) and dev (pytest)
uv run python -m evmg.data.build                  # synthetic dataset, ToD prices
uv run python -m evmg.data.build --price dynamic  # same data with IEX-like dynamic prices
uv run pytest                                     # 21 tests, about 15 s
```

Prefix every command below with `uv run`, or activate `.venv` first.

## Workflow

| Step | Command |
|---|---|
| Build data | `python -m evmg.data.build [--price dynamic] [--pv pvgis] [--ev acn --pv nrel]` |
| Baselines only | `python -m evmg.eval.evaluate --config configs/full.yaml` |
| Train (local smoke) | `python -m evmg.agents.train --algo sac --config configs/small.yaml --timesteps 100000` |
| Train (full, Colab) | `notebooks/colab_train.ipynb` (SAC + PPO × 5 seeds, runs saved to Drive) |
| Evaluate everything | `python -m evmg.eval.evaluate --config configs/full.yaml --runs "runs/sac_full_s*" "runs/ppo_full_s*" --with-safety --pf-days 10` |
| TensorBoard | `tensorboard --logdir runs` |
| Demo, no broker | `python -m evmg.deploy.controller --run runs/sac_full_s0 --local` |
| Demo, with MQTT | `mosquitto -c configs/mosquitto.conf -v`, then `python -m evmg.deploy.esp32_emulator`, then `python -m evmg.deploy.controller --run runs/sac_full_s0` |
| Dashboard | `streamlit run evmg/deploy/dashboard.py` |

`evaluate` writes `results/<config>/`:
- `metrics.csv`, one row per method, seed and test day
- `summary.md` and `summary.tex`, the results table with mean ± std over seeds
- `training_curves.png`, `metrics_bars.png`, and `day_<date>.png` / `loading_<date>.png` for a typical day

Training options:
- Change any config value from the command line, e.g. `--set reward.lambda_unmet=60 safety.enabled=true`.
- Train several seeds in one go with `--seeds 0 1 2 3 4`.

## Configs (curriculum)

| Config | Setup |
|---|---|
| `configs/small.yaml` | Stage 1: 2 EV slots, 1-h steps, no battery, no transformer limit |
| `configs/full.yaml` | Stage 2: 8 slots at 7.2 kW, 15-min steps, 30 kWp PV, 30 kWh / 15 kW battery, 63 kVA transformer, ToD tariff |
| `configs/full_dynamic.yaml` | Stage 2 with IEX-like day-ahead prices (build the data with `--price dynamic` first) |
| `configs/tariff_assam.yaml` | ToD bands and rates. **The rates are placeholders:** replace them with the current APDCL / AERC tariff order |

## Project layout

```
evmg/config.py           YAML -> dataclasses (a config may name a `base:` config)
evmg/data/               schema (common format), synthetic generator, tariff, ACN / PVGIS / NREL loaders, splits, build CLI
evmg/env/                MicrogridEnv (Gymnasium), physics (pure functions), safety layer, pandapower grid
evmg/baselines/          uncontrolled, rule-based, LP optimum (PuLP 4 + HiGHS), common Policy interface
evmg/agents/             train.py (SB3 SAC/PPO + VecNormalize + EvalCallback on validation days), policies.py
evmg/eval/               metrics, evaluate CLI, report table, plots
evmg/deploy/             MQTT messages, transports, ESP32 emulator, controller (digital twin), Streamlit dashboard
firmware/README.md       MQTT contract the real ESP32 firmware must follow
notebooks/colab_train.ipynb
tests/                   data, physics, env, safety, LP consistency, deployment loop
```

## Design decisions (worth stating in the report)

- **Episode window 09:00 → 09:00.** Evening home sessions (arrive 17–23 h, leave 06–09 h) stay inside one
  episode, and so does cheap overnight charging. A midnight-to-midnight day would cut them in half.
  For ACN workplace data, set `episode.start_hour` to about 5.
- **Data split by whole days**, stratified by month: 60 % train, 10 % validation (model selection), 30 % test
  (reported only).
- **Reward** = −(energy cost + λ₁·kWh above transformer limit + λ₂·kWh unmet at departure + λ₃·battery kWh) / scale.
  The λ values are in rupees, so every term is a cost.
- **Reward variance reduction** (`subtract_base_cost: true`): the reward counts only the *extra* cost caused by
  EV and battery decisions. The house-only cost depends on data alone, not on actions, so subtracting it
  leaves the optimal policy unchanged. It removes day-to-day noise that otherwise swamps the learning signal.
- **The LP uses exactly the reward's objective**, and its schedule is replayed through `env.step`. A test checks
  that the replay matches the LP's own objective (relative error about 1e-9). So "share of LP saving" is an
  honest upper-bound comparison.
- **Safety layer** (`evmg/env/safety.py`): first more battery discharge, then cut the EV with the most slack.
  It is always on in deployment, and evaluation can report RL with and without it (`--with-safety`).
- **Digital twin in the demo.** Time is compressed (one 15-min step plays in about 3 s), so the real packs hardly
  move. The controller advances the simulated EV and battery energy with the power the hardware *measured*,
  so the agent still reacts to what the hardware really delivers. If the controller stops, the ESP32
  fail-safe switches charging off after 10 s.
- **Fast loading formula in training, pandapower AC load flow in evaluation.** On an uncontrolled day the two
  correlate at 0.999, and the load flow peak is about 2 points higher.

## Results so far (synthetic data, 107 test days)

| Method | Cost, ToD (Rs./day) | Share of LP saving, ToD | Share of LP saving, dynamic prices |
|---|---|---|---|
| Uncontrolled | 3,980 (overloads 76 % of days, peak 116 %) | 0 % | 0 % |
| Rule-based | 3,681 | 99 % | 75 % |
| LP optimum | 3,678 | 100 % | 100 % |

On the small config, SAC trained for 100k steps (about 4 minutes on a laptop CPU) reaches the rule-based cost
and the LP within 0.2 %, with a much lower peak loading (50 % vs 86 %).

**Under a flat 3-band ToD tariff, a well-designed rule is already near-optimal**, so RL cannot show a cost
advantage there. Under dynamic (IEX-like) prices the rule captures only 75 % of the achievable saving, which
leaves real room for a learned controller. See "Next steps".

## Data sources and status

| Source | Status |
|---|---|
| Synthetic (EV sessions, PV, hostel load) | Working; deterministic from a seed |
| ToD tariff | Working; **placeholder rates** |
| PVGIS solar for Silchar (`--pv pvgis`) | Implemented; no key needed; **not run yet** (needs internet) |
| ACN-Data EV sessions (`--ev acn`) | Implemented; **untested until `ACN_API_TOKEN` is set in `.env`** |
| NREL NSRDB Himawari (`--pv nrel`) | Implemented; **untested until the key is set; check the endpoint URL** |

## Installing Mosquitto (Windows)

Install it from https://mosquitto.org/download/ (or `winget install EclipseFoundation.Mosquitto`). Then run
`mosquitto -c configs/mosquitto.conf -v`. The `--local` flag of the controller needs no broker.
