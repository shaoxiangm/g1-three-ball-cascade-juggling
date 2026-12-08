"""Evaluate a PPO checkpoint or a baseline on the ten registered seeds."""

import argparse
from contextlib import closing, nullcontext
import json
from math import fsum
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

if __package__:
    from .controllers.cascade_controller import CONTROLLER_MODES, STARTUP_MODES, VISION_HARDENING
    from .controllers.g1_kinematics import CAMERAS, MOTOR_PROFILES
    from .controllers.realism import EFFECTS, REALISM_LEVELS, VISION_LEVELS, realism_options
    from .envs.juggling_env import ENV_ID, EPISODE_STEPS, PHASES, PHASE1_EVAL_APEX_Z, Z_BASE
else:
    from controllers.cascade_controller import CONTROLLER_MODES, STARTUP_MODES, VISION_HARDENING
    from controllers.g1_kinematics import CAMERAS, MOTOR_PROFILES
    from controllers.realism import EFFECTS, REALISM_LEVELS, VISION_LEVELS, realism_options
    from envs.juggling_env import ENV_ID, EPISODE_STEPS, PHASES, PHASE1_EVAL_APEX_Z, Z_BASE


EVAL_SEEDS = (100, 101, 102, 103, 104, 105, 106, 107, 108, 109)
FINAL_STATS = "final_vec_normalize.pkl"
BEST_STATS = "vec_normalize.pkl"


def normalizer_path(model_path: Path) -> Path:
    name = FINAL_STATS if model_path.stem.startswith("ppo_phase") else BEST_STATS
    return model_path.with_name(name)


def _ratio(numerator: float, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _summary(episodes: list[dict]) -> dict:
    def total(key: str):
        return sum(row[key] for row in episodes)

    return {
        "peak": _ratio(fsum(row["peak_sum_m"] for row in episodes), total("peak_count")),
        "error": _ratio(fsum(row["landing_error_sum_m"] for row in episodes), total("landing_count")),
        "holds": max(row["catch_hold_steps"] for row in episodes),
        "drop_rate": total("dropped") / len(episodes),
        "streak": max(row["longest_catch_streak"] for row in episodes),
        "cross_rate": _ratio(total("cross_catches"), total("throws")),
        "cascade": max(
            (row["cascade_steps"] for row in episodes if row["air_collision_steps"] == 0),
            default=0,
        ),
        "collisions": total("air_collision_steps"),
    }


def _passed(phase: int, stats: dict) -> bool:
    peak = stats["peak"]
    if phase in (1, 2):
        error = stats["error"]
        passed = (
            peak is not None and peak >= PHASE1_EVAL_APEX_Z
            and error is not None and error <= 0.05
            and stats["drop_rate"] <= 0.10 and stats["streak"] >= 5
        )
        if phase == 2:
            cross_rate = stats["cross_rate"]
            passed = passed and cross_rate is not None and cross_rate >= 0.85
        return passed
    return stats["cascade"] >= 400 and stats["drop_rate"] <= 0.20


def markdown(phase: int, episodes: list[dict]) -> str:
    def fmt(value, spec) -> str:
        return "-" if value is None else format(value, spec)

    def row(label: str, steps: str, stats: dict) -> str:
        verdict = "PASS" if _passed(phase, stats) else "FAIL"
        peak = stats["peak"]
        if phase in (1, 2) and peak is not None:
            peak -= Z_BASE
        return (
            f"| {label} | {steps} | {fmt(peak, '.3f')} | "
            f"{fmt(stats['error'], '.3f')} | {stats['holds']} | "
            f"{stats['drop_rate']:.0%} | {stats['streak']} | "
            f"{fmt(stats['cross_rate'] if phase > 1 else None, '.1%')} | "
            f"{stats['cascade']} | {stats['collisions']} | {verdict} |"
        )

    peak_header = "Mean apex Δz (m, baseline 0.922)" if phase in (1, 2) else "Mean apex (m)"
    lines = [
        f"## Phase {phase} evaluation",
        "",
        f"| Seed | Steps | {peak_header} | Mean landing error (m) | Catch hold (steps) | "
        "Drop rate | Catch streak | Alternating catch % | Collision-free cascade (steps) | "
        "Air collision steps | Result |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    lines.extend(row(str(episode["seed"]), str(episode["steps"]), _summary([episode]))
                 for episode in episodes)
    lines.append(row("**All seeds**", "-", _summary(episodes)))
    return "\n".join(lines)


def evaluate(
    phase: int, baseline: str, checkpoint: Path | None, stats_path: Path | None,
    *, episodes: int = len(EVAL_SEEDS), render: bool = False,
    startup_mode: str = "steady", motor_profile: str = "ideal", camera: str = "obs_front",
    realism_level: str | None = None, realism_effects: tuple[str, ...] | None = None,
    use_estimator: bool | None = None, controller_mode: str = "legacy",
    vision_hardening: tuple[str, ...] | None = None,
    recovery_config: dict | None = None,
):
    model = PPO.load(checkpoint, device="cpu") if checkpoint else None
    backing = (
        closing(DummyVecEnv([lambda: gym.make(ENV_ID, phase=phase)]))
        if model is not None else nullcontext()
    )
    with gym.make(
        ENV_ID, phase=phase, render_mode="human" if render else None,
        startup_mode=startup_mode, motor_profile=motor_profile, camera=camera,
        realism_level=realism_level, realism_effects=realism_effects, use_estimator=use_estimator,
        controller_mode=controller_mode, vision_hardening=vision_hardening,
        recovery_config=recovery_config,
    ) as env, backing as vector:
        normalizer = None
        if model is not None:
            if (model.observation_space.shape != env.observation_space.shape
                    or model.action_space.shape != env.action_space.shape):
                raise ValueError(
                    f"Checkpoint spaces {model.observation_space.shape}/{model.action_space.shape} "
                    f"do not match this environment "
                    f"{env.observation_space.shape}/{env.action_space.shape}."
                )
            normalizer = VecNormalize.load(stats_path, vector)
            normalizer.training = False
            normalizer.norm_reward = False

        results = []
        zero_action = np.zeros(env.action_space.shape, dtype=np.float32)
        for seed in EVAL_SEEDS[:episodes]:
            obs, info = env.reset(seed=seed)
            env.action_space.seed(seed)
            terminated = truncated = False
            while not (terminated or truncated):
                if model is not None:
                    action, _ = model.predict(
                        normalizer.normalize_obs(obs[None, :])[0], deterministic=True
                    )
                elif baseline == "random":
                    action = env.action_space.sample()
                else:
                    action = zero_action
                obs, _, terminated, truncated, info = env.step(action)
            results.append({"seed": seed, **info})
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", type=int, choices=PHASES, default=1)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--episodes", type=int, default=3, choices=range(1, len(EVAL_SEEDS) + 1))
    parser.add_argument("--render", action="store_true", help="open the native OBS-ready G1 viewer")
    parser.add_argument("--vec-normalize-path", type=Path)
    parser.add_argument("--baseline", choices=("zero", "random"), default="zero")
    parser.add_argument("--startup-mode", choices=STARTUP_MODES)
    parser.add_argument("--motor-profile", choices=MOTOR_PROFILES)
    parser.add_argument("--camera", choices=CAMERAS, default="obs_front")
    parser.add_argument("--realism-level", choices=REALISM_LEVELS)
    parser.add_argument("--realism-effects", nargs="+", choices=EFFECTS, help="enable only these L2 groups")
    parser.add_argument("--use-estimator", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--controller-mode", choices=CONTROLLER_MODES, default="legacy")
    parser.add_argument("--vision-hardening", nargs="+", choices=VISION_HARDENING)
    parser.add_argument("--recovery-config", type=Path, help="optional JSON recovery config for hardened mode")
    args = parser.parse_args(argv)
    if args.vision_hardening and (args.realism_level not in VISION_LEVELS or args.controller_mode != "hardened"):
        parser.error("--vision-hardening requires an L3 preset and --controller-mode hardened")
    if args.use_estimator is not None and args.realism_level not in VISION_LEVELS:
        parser.error("--use-estimator / --no-use-estimator requires an L3 vision preset")
    try:
        preset_startup, preset_motor, settings, _ = realism_options(args.realism_level, args.realism_effects)
    except ValueError as exc:
        parser.error(str(exc))
    if args.realism_level and (args.phase != 3 or args.startup_mode or args.motor_profile):
        parser.error("--realism-level requires --phase 3 and replaces the manual startup/motor flags")
    showcase = args.phase == 3 and args.model_path is None and args.baseline == "zero"
    startup = preset_startup or args.startup_mode or ("feeder" if showcase else "steady")
    motor = preset_motor or args.motor_profile or ("realistic" if startup == "feeder" else "ideal")
    if args.controller_mode == "hardened" and (args.phase != 3 or startup != "feeder"):
        parser.error("--controller-mode hardened requires Phase 3 with feeder startup")
    if startup == "feeder" and args.phase != 3:
        parser.error("--startup-mode feeder requires --phase 3")

    if args.vec_normalize_path and not args.model_path:
        parser.error("--vec-normalize-path requires --model-path")
    stats = None
    if args.model_path:
        stats = args.vec_normalize_path or normalizer_path(args.model_path)
        if args.vec_normalize_path is None and not stats.is_file():
            stats = args.model_path.with_name(BEST_STATS)
        for path in (args.model_path, stats):
            if not path.is_file():
                parser.error(f"file not found: {path}")
    recovery_cfg = None
    if args.recovery_config:
        raw = json.loads(args.recovery_config.read_text(encoding="utf-8"))
        recovery_cfg = raw.get("config", raw.get("recovery_cfg", raw)) or None
    results = evaluate(args.phase, args.baseline, args.model_path, stats,
                       episodes=args.episodes, render=args.render,
                       startup_mode=startup, motor_profile=motor, camera=args.camera,
                       realism_level=args.realism_level, realism_effects=args.realism_effects,
                       use_estimator=args.use_estimator, controller_mode=args.controller_mode,
                       vision_hardening=args.vision_hardening, recovery_config=recovery_cfg)
    print(markdown(args.phase, results))
    if startup == "feeder" and motor == "realistic" and settings is None and args.realism_level not in VISION_LEVELS:
        stats = _summary(results)
        completed = sum(row["steps"] == EPISODE_STEPS for row in results)
        collisions = sum(row["air_collision_steps"] > 0 for row in results)
        passed = (
            len(results) == len(EVAL_SEEDS) and collisions == 0
            and completed >= 9 and stats["drop_rate"] <= 0.10 and stats["cascade"] >= 400
        )
        result = "PASS" if passed else "FAIL"
        if len(results) != len(EVAL_SEEDS):
            result = "Preview (acceptance requires all ten seeds)"
        print(f"\nShowcase acceptance: {result} | Full episodes {completed}/{len(results)} | "
              f"Air collisions {collisions}/{len(results)} | Drops {stats['drop_rate']:.0%} | "
              f"Longest clean cascade {stats['cascade']} steps")


if __name__ == "__main__":
    main()
