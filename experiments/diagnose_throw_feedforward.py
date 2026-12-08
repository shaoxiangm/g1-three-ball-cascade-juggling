"""Measure first-flight landing and separation for the R022 throw ablations."""

import argparse
from contextlib import closing
from itertools import combinations
import json
from pathlib import Path
from typing import Callable

import numpy as np

from src.controllers.cascade_controller import CascadeController, predict_landing
from src.envs.juggling_env import JugglingEnv


RECEIVERS = (1, 0, 0)
BALL_PAIRS = tuple(combinations(range(3), 2))
DIAGNOSTIC_SEEDS = (100, 101, 102)
TRIALS = ("baseline", "A_no_slip", "B_early_limits")


def landing_record(time, xy, goal):
    delta_mm = 1000.0 * (xy - goal[:2])
    return {
        "t": float(time),
        "xy": xy.tolist(),
        "delta_mm": delta_mm.tolist(),
        "offset_mm": float(np.linalg.norm(delta_mm)),
    }


def measure_opening(seed: int, configure: Callable[[CascadeController], None], substeps: int = 5000):
    """Read truth exclusively here, outside of controller commands."""
    with closing(JugglingEnv(phase=3, realism_level="l1_showcase", controller_mode="hardened",
                             frame_skip=1, max_episode_steps=substeps)) as env:
        prior = env.cascade_prior
        configure(prior)
        env.reset(seed=seed)
        goals = prior.pattern.catch[list(RECEIVERS)]
        previous = np.array(env.ball_positions)
        crossings, predictions, launches, contacts = {}, {}, {}, {}
        closest = None
        action = np.zeros(env.action_space.shape)
        dt = env.model.opt.timestep

        while True:
            _, _, terminated, truncated, info = env.step(action)
            time = float(env.data.time)
            positions = np.array(env.ball_positions)
            velocities = np.array(env.ball_velocities)
            supported = [side is not None for side in env.ball_support]
            supported[2] |= prior.feeder.supports_ball()
            for ball, (position, velocity, goal) in enumerate(zip(positions, velocities, goals, strict=True)):
                if not supported[ball] and velocity[2] > .8 and ball not in launches:
                    launches[ball] = {"t": time, "p": position.tolist(), "v": velocity.tolist()}
                if ball not in launches:
                    continue
                if previous[ball, 2] >= goal[2] > position[2] and ball not in crossings:
                    fraction = (previous[ball, 2] - goal[2]) / (previous[ball, 2] - position[2])
                    xy = previous[ball, :2] + fraction * (position[:2] - previous[ball, :2])
                    crossings[ball] = landing_record(time - (1 - fraction) * dt, xy, goal)
                    crossings[ball]["contact_before"] = ball in contacts
                if supported[ball] and velocity[2] < .5:
                    contacts.setdefault(ball, time)
                if not supported[ball] and velocity[2] < -.15 and ball not in contacts and ball not in crossings:
                    intersection = predict_landing(position, velocity, goal[2])
                    if intersection is not None:
                        predictions[ball] = landing_record(time, intersection[0][:2], goal)

            if time <= 1.5 + 1e-9:
                for a, b in BALL_PAIRS:
                    if not (supported[a] or supported[b]):
                        separation = float(np.linalg.norm(positions[a] - positions[b]))
                        if closest is None or separation < closest["center_m"]:
                            closest = {"pair": (a, b), "time_s": time, "center_m": separation}
            previous = positions
            if terminated or truncated:
                break

        return {
            "seed": seed, "time": time, "drop": bool(info["dropped"]),
            "collision": bool(info["air_collision_steps"]),
            "min_center_m": None if closest is None else closest["center_m"], "closest": closest,
            "crossings": crossings, "precontact_ballistic": predictions,
            "launches": launches, "first_contacts": contacts,
            "catches": prior.catches_per_ball.tolist(),
        }


def configure_ablation(prior: CascadeController, trial: str) -> None:
    if trial == "A_no_slip":
        prior.slip_isolation = True
    elif trial == "B_early_limits":
        prior.kin.joint_limit_margin = .210
        prior.kin.soft_limit_band = .260


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/g1_r023_arch_recovery/ablation.json"))
    args = parser.parse_args()
    records = {
        trial: [measure_opening(seed, lambda prior: configure_ablation(prior, trial))
                for seed in DIAGNOSTIC_SEEDS]
        for trial in TRIALS
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    for trial, rows in records.items():
        for ball in (0, 1):
            misses = [row["crossings"][ball]["offset_mm"] for row in rows if ball in row["crossings"]]
            print(f"{trial}, ball {ball}, crossing error in mm: {misses}", flush=True)


if __name__ == "__main__":
    main()
