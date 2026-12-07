"""Train Phase 1 PPO from the project root with python -m src.train."""

import argparse
from datetime import datetime
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

if __package__:
    from .envs.juggling_env import ENV_ID
else:
    from envs.juggling_env import ENV_ID


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-timesteps", type=int, default=100_000)
    parser.add_argument("--n-steps", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output-dir", type=Path, help="new directory for this run")
    args = parser.parse_args(argv)

    if args.total_timesteps < 1:
        parser.error("--total-timesteps must be positive")
    if args.batch_size < 2 or args.n_steps < args.batch_size:
        parser.error("--n-steps must be at least --batch-size, and batch size at least 2")
    if args.n_steps % args.batch_size:
        parser.error("--n-steps must be a multiple of --batch-size")

    output_dir = args.output_dir
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_dir = Path("results/phase1_ppo") / timestamp
    output_dir.mkdir(parents=True)
    monitor_metrics = ("peak_height_m", "catches", "catches_above_target", "landing_error_m")
    with Monitor(
        gym.make(ENV_ID),
        filename=str(output_dir / "monitor.csv"),
        info_keywords=monitor_metrics,
    ) as env:
        model = PPO(
            "MlpPolicy",
            env,
            seed=args.seed,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            device="cpu",
            verbose=1,
        )
        model.learn(total_timesteps=args.total_timesteps)
        checkpoint = output_dir / "ppo_phase1.zip"
        model.save(checkpoint)
        print(f"Saved PPO checkpoint to {checkpoint}")


if __name__ == "__main__":
    main()
