"""Interactive/headless evaluation CLI for the Unitree B2-W + G1 Centaur juggling system."""

from __future__ import annotations

import argparse
import os
import time

import mujoco
import mujoco.viewer
import numpy as np

from centaur_b2w.centaur_env import CentaurJugglingEnv


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Unitree B2-W + G1 Centaur 3-ball cascade.")
    p.add_argument("--realism-level", default="l1_showcase")
    p.add_argument("--lower-mode", choices=("A", "B"), default="A")
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--seed-start", type=int, default=100)
    p.add_argument("--max-steps", type=int, default=500)
    p.add_argument("--camera", default="obs_lab_34")
    p.add_argument("--world-x-drift-accel", type=float, default=0.0)
    p.add_argument("--drift-start-s", type=float, default=2.5)
    p.add_argument("--push-force-x", type=float, default=0.0)
    p.add_argument("--push-time-s", type=float, default=3.5)
    p.add_argument("--push-dur-s", type=float, default=0.20)
    p.add_argument("--render", action="store_true")
    return p.parse_args()


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    args = parse_args()
    env = CentaurJugglingEnv(
        realism_level=args.realism_level,
        lower_mode=args.lower_mode,
        max_episode_steps=args.max_steps,
        camera=args.camera,
        world_x_drift_accel=args.world_x_drift_accel,
        drift_start_s=args.drift_start_s,
        push_time_s=args.push_time_s if abs(args.push_force_x) > 0.0 else None,
        push_dur_s=args.push_dur_s,
        push_force_x=args.push_force_x,
    )
    viewer = None
    try:
        if args.render:
            viewer = mujoco.viewer.launch_passive(env.model, env.data)
            cam_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, args.camera)
            if cam_id >= 0:
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                viewer.cam.fixedcamid = cam_id

        zero = np.zeros(env.action_space.shape, dtype=np.float32)
        for ep in range(args.episodes):
            seed = args.seed_start + ep
            env.reset(seed=seed)
            if viewer is not None:
                viewer.sync()
            while True:
                t0 = time.perf_counter()
                _, _, term, trunc, info = env.step(zero)
                if viewer is not None:
                    if not viewer.is_running():
                        return
                    viewer.sync()
                    rem = 0.02 - (time.perf_counter() - t0)
                    if rem > 0:
                        time.sleep(rem)
                if term or trunc:
                    break
            print(
                f"seed={seed} level={args.realism_level} mode={args.lower_mode} "
                f"steps={info['steps']}/{args.max_steps} clean={info['cascade_steps']} "
                f"catches={info['catches']} drop={info['dropped']} coll={info['air_collision_steps']} "
                f"wrist={info['wrist_peak']:.1%} roll={info['max_roll_deg']:.2f}deg "
                f"pitch={info['max_pitch_deg']:.2f}deg dx={info['max_x_disp_cm']:.2f}cm"
            )
    finally:
        if viewer is not None:
            viewer.close()
        env.close()


if __name__ == "__main__":
    main()
