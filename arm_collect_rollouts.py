"""Collect reward-free pixel rollouts of random arm commands for world-model training.

Writes the arrays consumed by ``FPagent/arm_world_model.py``: consecutive
(cropped frame, normalised joint command, next frame) triples at a fixed control
rate, with episode boundaries marked. No rewards, no task, no success labels —
only what the arm did when commanded.

Frames are rendered from one camera at ``--render-size`` and centre-cropped to a
square around the arm before being resized to ``--out-size``, because the raw
480x640 fixed view leaves the arm occupying a few dozen pixels.

This script drives the MuJoCo digital twin, so it must run in an environment that
has ``unisim_so101`` on the path (the simulator's own venv) — not in the torch
environment used for training. Data goes to the HDD; nothing is written in the repo:

    cd ~/SO101-simulator && MUJOCO_GL=egl .venv/bin/python \
        ~/Projects_ema/FPagent/arm_collect_rollouts.py \
        --episodes 10 --steps-per-episode 1000 \
        --output /media/hdd-1/fpagent_arm_data/rollouts_v1
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from unisim_so101.simulation import JOINT_NAMES, Simulation

CONTROL_HZ = 15.0


def action_keys() -> list[str]:
    return [f"{name}.pos" for name in JOINT_NAMES]


def normalised_limits(sim: Simulation) -> tuple[np.ndarray, np.ndarray]:
    limits = sim.action_limits
    low = np.array([limits[key][0] for key in action_keys()], dtype=np.float64)
    high = np.array([limits[key][1] for key in action_keys()], dtype=np.float64)
    return low, high


def to_command(normalised: np.ndarray, low: np.ndarray, high: np.ndarray) -> dict:
    """Map [-1, 1] per joint onto this arm's native command ranges."""
    native = low + (normalised + 1.0) * 0.5 * (high - low)
    native = np.clip(native, low, high)
    return {key: float(value) for key, value in zip(action_keys(), native)}


def crop_square(frame: np.ndarray, crop: float, out_size: int) -> np.ndarray:
    """Centre-crop a square of side ``crop`` * min(H, W) and resize to out_size."""
    height, width = frame.shape[:2]
    side = int(round(min(height, width) * crop))
    top = (height - side) // 2
    left = (width - side) // 2
    view = frame[top:top + side, left:left + side]
    image = Image.fromarray(view).resize((out_size, out_size), Image.BILINEAR)
    return np.asarray(image, dtype=np.uint8)


class FrameGrabber:
    """Reuse one MuJoCo renderer; Simulation.render() builds and closes one per call."""

    def __init__(self, sim: Simulation, camera: str, size: int):
        camera_id = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        if camera_id < 0:
            raise ValueError(f"Unknown camera {camera!r}")
        sim.model.vis.global_.offwidth = max(size, sim.model.vis.global_.offwidth)
        sim.model.vis.global_.offheight = max(size, sim.model.vis.global_.offheight)
        self._camera_id = camera_id
        self._option = mujoco.MjvOption()
        self._option.geomgroup[3:5] = 0
        self._renderer = mujoco.Renderer(sim.model, height=size, width=size)

    def frame(self, sim: Simulation, crop: float, out_size: int) -> np.ndarray:
        self._renderer.update_scene(sim.data, camera=self._camera_id,
                                    scene_option=self._option)
        return crop_square(self._renderer.render().copy(), crop, out_size)

    def close(self) -> None:
        self._renderer.close()


def step_to(sim: Simulation, sim_time: float, dt: float) -> None:
    """Advance physics until data.time reaches sim_time (never negative)."""
    target = int(round(sim_time / dt))
    current = int(round(sim.data.time / dt))
    if target > current:
        sim.step(target - current)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--steps-per-episode", type=int, default=150)
    parser.add_argument("--control-hz", type=float, default=CONTROL_HZ)
    parser.add_argument("--camera", default="left",
                        help="Simulation camera name (left=fixed, right=side, handeye)")
    parser.add_argument("--render-size", type=int, default=256,
                        help="Square offscreen render size before cropping")
    parser.add_argument("--crop", type=float, default=0.62,
                        help="Fraction of the rendered frame kept, centred on the arm")
    parser.add_argument("--out-size", type=int, default=64, help="Stored frame size")
    parser.add_argument("--walk-sigma", type=float, default=0.12,
                        help="Std of the per-step random walk in normalised action space")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True,
                        help="Directory for rollouts.npz + meta.json")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    sim = Simulation()
    dt = float(sim.model.opt.timestep)
    low, high = normalised_limits(sim)
    period = 1.0 / args.control_hz

    observations, next_observations, actions, joints = [], [], [], []
    episode_index, dones = [], []

    total = args.episodes * args.steps_per_episode
    grab = FrameGrabber(sim, args.camera, args.render_size)
    for episode in range(args.episodes):
        sim.reset()
        sim_time = float(sim.data.time)
        command = rng.uniform(-0.15, 0.15, size=len(JOINT_NAMES))
        for step in range(args.steps_per_episode):
            # Hold each noisy command target for the whole control period.
            sim.send_action(to_command(command, low, high))
            frame = grab.frame(sim, args.crop, args.out_size)
            positions = sim.snapshot()["joint_positions_rad"]
            joints.append(np.array([positions[name] for name in JOINT_NAMES],
                                   dtype=np.float32))

            sim_time += period
            step_to(sim, sim_time, dt)

            frames = grab.frame(sim, args.crop, args.out_size)
            observations.append(frame)
            next_observations.append(frames)
            actions.append(command.astype(np.float32))
            episode_index.append(episode)
            dones.append(float(step == args.steps_per_episode - 1))

            # Correlated exploration: random walk in normalised command space.
            command = np.clip(command + rng.normal(0.0, args.walk_sigma, size=len(JOINT_NAMES)),
                              -1.0, 1.0)
        print(f"episode {episode + 1}/{args.episodes} done ({len(observations)}/{total} steps)")
    grab.close()

    obs_arr = np.stack(observations)
    next_arr = np.stack(next_observations)
    actions_arr = np.stack(actions)

    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output / "rollouts.npz",
        obs=obs_arr,
        next_obs=next_arr,
        actions=actions_arr,
        joints=np.stack(joints),
        dones=np.array(dones, dtype=np.float32),
        episode=np.array(episode_index, dtype=np.int32),
    )

    changed = float(np.abs(obs_arr.astype(np.int16) - next_arr.astype(np.int16)).mean())
    meta = {
        "camera": args.camera,
        "crop": args.crop,
        "render_size": args.render_size,
        "out_size": args.out_size,
        "control_hz": args.control_hz,
        "sim_timestep_s": dt,
        "episodes": args.episodes,
        "steps_per_episode": args.steps_per_episode,
        "samples": int(obs_arr.shape[0]),
        "action_keys": action_keys(),
        "action_limits_native": {k: list(v) for k, v in sim.action_limits.items()},
        "mean_abs_pixel_change_per_step": changed,
        "seed": args.seed,
        "walk_sigma": args.walk_sigma,
    }
    (args.output / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {args.output}/rollouts.npz  obs={obs_arr.shape}  "
          f"actions={actions_arr.shape}  mean|Δpixel|/step={changed:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
