# Arm world model — the reward-free half of FPagent on a MuJoCo SO-101

This document covers the arm adaptation that lives in `arm_world_model.py` and
`arm_collect_rollouts.py`: the perceptual encoder and the ensemble dynamics model
learning what a six-joint command does to the arm. No reward head, no viability
head, no planner — active inference's expected-free-energy machinery is out of
scope here, so `--w_rew` is irrelevant to this path.

Motivation: FPagent's world model is env-agnostic in principle, but the reference
Gymnasium envs offer a 2-D action space and a 64×64 frame is the whole observation.
An arm needs 6 joint targets, a camera framing choice, and episode boundaries that
the FIFO buffer does not otherwise know about.

## 1. Pipeline

```
MuJoCo twin (SO-101)                         torch env
  arm_collect_rollouts.py   ──rollouts.npz──▶  arm_world_model.py
  15 Hz random-walk commands                   encoder + 5-model ensemble
  1 camera → crop → 64×64                      dyn loss + SIGReg
```

Three commands, all from directories that make `FPagent` importable:

```bash
# 1. Collect (simulator venv; needs unisim_so101, mujoco, pillow — no torch)
cd ~/SO101-simulator && MUJOCO_GL=egl .venv/bin/python \
    ~/Projects_ema/FPagent/arm_collect_rollouts.py \
    --episodes 10 --steps-per-episode 1000 \
    --output /media/hdd-1/fpagent_arm_data/rollouts_v1

# 2. Train the world model (torch env; only torch + numpy are required)
cd ~/Projects_ema && /home/ares/miniconda3/envs/behavior/bin/python \
    -m FPagent.arm_world_model \
    --data /media/hdd-1/fpagent_arm_data/rollouts_v1/rollouts.npz \
    --train_steps 8000 --batch_size 128 --action_history 1 --device cuda

# 3. Re-measure a saved checkpoint without retraining
cd ~/Projects_ema && /home/ares/miniconda3/envs/behavior/bin/python \
    -m FPagent.arm_world_model \
    --data /media/hdd-1/fpagent_arm_data/rollouts_v1/rollouts.npz --evaluate_only
```

Both scripts write outside the repo by design (house rule: bulky artifacts on the
HDD). Nothing in this directory is needed at runtime.

## 2. What is trained, and what is deliberately not

| Component | Included | Note |
|---|---|---|
| `PixelEncoder` → 64-D latent | yes | single shared encoder, no EMA teacher |
| `PredictorEnsemble` (5 models) | yes | action-conditioned, residual `z_t + Δ` |
| SIGReg anti-collapse | yes | Epps–Pulley isotropic Gaussian test on `z_t` |
| stop-gradient forward loss | yes | target `E(o_{t+1}).detach()` |
| Viability classifier | **no** | needs terminal flags the arm data has no concept of |
| Reward predictor | **no** | goal-agnostic by request |
| CEM/MPPI planner | **no** | nothing to optimise without a prior preference |

`arm_world_model.py` therefore bypasses `Agent.train_step`, which always updates the
auxiliary heads, and drives the encoder + ensemble directly. Batch layout it accepts
is `obs / next_obs / actions / dones / episode` (see §5).

## 3. Action history

`--action_history K` feeds the last K commands to each predictor instead of just the
current one, windowing `[a_{t-K+1}, …, a_t]` and clamping at episode starts so no
window crosses a boundary (`action_windows()`). `K=1` reproduces the plain
`P(z_t, a_t)` formulation; `K=4` makes the predictor input `latent_dim + 24`.

Rationale: with a PD-servo arm, one target is nearly redundant with where the arm
already is, so a single-step action carries little information about the next frame.
A short window encodes direction and whether a move is starting or settling.

## 4. Reference environment and versions

| Item | Value |
|---|---|
| Sim side | Python 3.12.9, `mujoco 3.16.0`, `numpy 2.5.4`, `pillow 12.3.0` |
| Training side | Python 3.10.19, `torch 2.6.0+cu124`, `numpy 1.26.4` |
| Reference hardware | RTX 3090 24 GB (training only), 56 threads, 94 GB RAM, Ubuntu 24.04 |
| Rendering | `MUJOCO_GL=egl`; no GPU → `osmesa` (`libosmesa6`) or Mesa software EGL |
| Collection cost | 0.028 s per control step (physics + two 256² renders) |
| Training cost | 34–40 it/s at batch 128 on GPU; ~6 it/s on CPU at batch 32 |
| Data size | ~3.7 KB per transition (10 000 transitions ≈ 37 MB) |
| Checkpoint | 5.9 MB (latent 64, ensemble 5) |

The two environments are separate because the simulator pins `numpy 2.x` and predates
the ML stack; the simulator and the trainer must not share a process, and the
collector must not run in the torch env.

## 5. Data contract

`arm_collect_rollouts.py` emits one compressed archive plus a metadata file:

```
rollouts.npz
  obs        (N, 64, 64, 3) uint8    frame at step t
  next_obs   (N, 64, 64, 3) uint8    frame at step t+1
  actions    (N, 6) float32          normalised joint targets in [-1, 1]
  joints     (N, 6) float32          realised joint angles, radians
  dones      (N,) float32            1.0 on each episode's last step
  episode    (N,) int32              episode id
meta.json    camera, crop, render_size, out_size, control_hz, sim_timestep_s,
             episodes, steps_per_episode, samples, action_keys,
             action_limits_native, mean_abs_pixel_change_per_step, seed, walk_sigma
```

Conventions that matter downstream:

- **Control rate 15 Hz**, `timestep = 0.005` → 13 physics steps per control step.
- **Action** = 5 joint angles in degrees + gripper percent, normalised per joint over
  the arm's own ranges (`shoulder_pan ±110°`, `shoulder_lift −110.5…100°`,
  `elbow_flex ±96.8°`, `wrist_flex ±95°`, `wrist_roll −157.2…162.8°`, `gripper 0–100`).
- **Observation** = render 256×256, keep the central 62 %, bilinear resize to 64×64.
  Without the crop the arm is a few dozen pixels and nothing is learnable.
- **Exploration** = correlated random walk, `a_{t+1} = clip(a_t + N(0, 0.12))`.
- Pairs whose successor belongs to the next episode are excluded from training, so
  the world model never sees a transition that did not happen.

## 6. Metrics

`evaluate()` reports three things on held-out episodes: `val_dyn` (MSE in latent
space), `retrieval` (rank the predicted latent against *every* held-out successor
latent — chance is `1/N`), and `retrieval_shuffled` (same, with command windows
permuted, isolating how much the prediction depends on the command). Always read
`std_mean` alongside: SIGReg holds the encoder at `std ≈ 1.0`, and while it is still
collapsed (`std ≈ 0.01`, dynamics loss ≈ 0) the loss is meaningless. Collapse escapes
around step 300–500 of training.

Measured on 10 000 rollouts (7992 train / 1998 held-out pairs), 8000 steps, chance
0.05 %, `copy z_t` baseline exactly at chance:

| `--action_history` | retrieval | shuffled | gap | `val_dyn` | `std` | off-diag |
|---|---|---|---|---|---|---|
| 1 | 4.49 % | 3.71 % | 0.78 pp | 0.705 | 0.98 | 0.120 |
| 2 | 4.49 % | 3.91 % | 0.59 pp | 0.715 | 0.99 | 0.129 |
| 4 | 4.49 % | 4.10 % | 0.39 pp | 0.698 | 0.98 | 0.115 |
| 8 | 5.66 % | 5.08 % | 0.59 pp | 0.710 | 1.02 | 0.128 |

Reading: the model learns real action-conditioned dynamics — ≈82× chance, and a
`copy z_t` predictor is worthless — but history does **not** improve it convincingly.
h=8 is nominally best yet within one standard error (~1 pp on 512 queried frames), and
`val_dyn` is flat at ≈0.70 for every setting. Scaling data 3 000 → 10 000 transitions
did help (20× → 82× chance), so data was one real bottleneck.

Caveat that shapes any follow-up: permuting windows compares *different* frames, so
appearance dominates the ranking and the action contributes little by construction.
Settling action-conditioning needs **counterfactual** pairs — same state, two
different commands, both outcomes recorded — which the simulator can generate exactly
by branching from a reset state. That experiment is not yet run.

## 7. Rebuilding a similar simulation elsewhere

The workstation scene is private, but the arm is public (`google-deepmind/
mujoco_menagerie` → `robotstudio_so101`, Apache-2.0), and the world-model work only
needs *a* six-joint arm on *a* table with *one* static camera. Minimum viable rebuild:

| Element | Value |
|---|---|
| Arm | Menagerie `robotstudio_so101`, 6 joints, `position kp=998.22 kv=2.731 forcerange=±2.94` |
| Physics | `timestep 0.005`, `integrator implicitfast`, `cone elliptic`, `impratio 10` |
| Table | top at Z = 0.72, 1.095 × 0.80 m |
| Lights | two overhead spot lights, `cutoff 85`, `diffuse ≈ 0.22`, cast shadows |
| Camera | static, 1.0–1.2 m high, 0.4–0.5 m from the arm base, arm framed over full workspace |
| Contrast | do better than the reference: a white arm on a white table is its weak spot |

Validate a rebuild by three numbers: `mean_abs_pixel_change_per_step` ≈ 2–6 (near 0
means the arm is out of frame), retrieval well above the `copy z_t` baseline, and
`std → 1.0` with off-diagonal covariance ≈ 0.12.
