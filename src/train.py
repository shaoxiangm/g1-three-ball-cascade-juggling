"""Train or resume normalized PPO for any juggling curriculum phase."""

import argparse
from contextlib import ExitStack, closing
from datetime import datetime
import json
from math import log
from functools import partial
from pathlib import Path

import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

if __package__:
    from .envs.juggling_env import ENV_ID, EPISODE_STEPS, PHASES
    from .eval import BEST_STATS, EVAL_SEEDS, FINAL_STATS, markdown, normalizer_path
else:
    from envs.juggling_env import ENV_ID, EPISODE_STEPS, PHASES
    from eval import BEST_STATS, EVAL_SEEDS, FINAL_STATS, markdown, normalizer_path


MONITOR_METRICS = (
    "seed", "peak_height_m", "landing_error_m", "throws", "catches",
    "cross_catches", "catches_above_target", "dropped",
    "catch_hold_steps", "longest_catch_streak", "cascade_steps", "air_collision_steps",
)


def make_episode_env(phase: int, monitor_path: Path | None = None):
    filename = str(monitor_path) if monitor_path is not None else None
    return Monitor(gym.make(ENV_ID, phase=phase), filename, info_keywords=MONITOR_METRICS)


class FixedSeedEvalCallback(EvalCallback):
    def __init__(
        self, eval_env: VecNormalize, phase: int, output_dir: Path, eval_every: int
    ):
        super().__init__(
            eval_env,
            n_eval_episodes=len(EVAL_SEEDS),
            # Scheduling by collected transitions is handled in _on_step below.
            eval_freq=1,
            deterministic=True,
            log_path=str(output_dir),
            verbose=0,
        )
        self.phase = phase
        self.output_dir = output_dir
        self.eval_every = eval_every
        self.episodes = []
        self.last_eval_step = None
        self.best_catch_key: tuple[float, ...] | None = None

    def _on_training_start(self) -> None:
        super()._on_training_start()
        self.next_eval_step = (self.num_timesteps // self.eval_every + 1) * self.eval_every

    def _on_step(self) -> bool:
        if self.num_timesteps < self.next_eval_step:
            return True
        self.next_eval_step = (self.num_timesteps // self.eval_every + 1) * self.eval_every
        return self._evaluate()

    def _on_training_end(self) -> None:
        # A short run also produces an evaluated checkpoint.
        if self.last_eval_step != self.num_timesteps:
            self._evaluate()

    def _log_success_callback(self, local_vars: dict, global_vars: dict) -> None:
        super()._log_success_callback(local_vars, global_vars)
        if local_vars["done"]:
            self.episodes.append(local_vars["info"])

    def _evaluate(self) -> bool:
        self.eval_env.seed(EVAL_SEEDS[0])
        self.episodes = []
        keep_training = super()._on_step()
        self.episodes.sort(key=lambda info: info["seed"])
        if tuple(info["seed"] for info in self.episodes) != EVAL_SEEDS:
            raise RuntimeError("EvalCallback must evaluate exactly one episode per fixed seed")
        self.last_eval_step = self.num_timesteps
        report_path = self.output_dir / f"evaluation_{self.num_timesteps:09d}.md"
        report_path.write_text(markdown(self.phase, self.episodes) + "\n", encoding="utf-8")

        mean_catches = sum(info["catches"] for info in self.episodes) / len(self.episodes)
        drop_rate = sum(info["dropped"] for info in self.episodes) / len(self.episodes)
        mean_qualified = sum(info["catches_above_target"] for info in self.episodes) / len(self.episodes)
        catch_key = (mean_qualified, -drop_rate, self.last_mean_reward)
        cascade_metrics = {}
        cascade_log = ""
        if self.phase == 3:
            mean_cascade = sum(
                info["cascade_steps"] for info in self.episodes if info["air_collision_steps"] == 0
            ) / len(self.episodes)
            full_episodes = sum(info["steps"] == EPISODE_STEPS for info in self.episodes)
            collision_rate = sum(info["air_collision_steps"] > 0 for info in self.episodes) / len(self.episodes)
            passes_gate = (
                drop_rate == 0.0 and full_episodes == len(self.episodes) and collision_rate <= 0.10
            )
            catch_key = (
                passes_gate, full_episodes, -drop_rate, -collision_rate,
                mean_cascade, mean_qualified, self.last_mean_reward,
            )
            cascade_metrics = {
                "passes_final_gate": passes_gate,
                "full_episodes": full_episodes,
                "air_collision_rate": collision_rate,
                "mean_collision_free_cascade_steps": mean_cascade,
            }
            cascade_log = (
                f"full episodes {full_episodes}/{len(self.episodes)}, air collision rate {collision_rate:.0%}, "
                f"collision-free cascade {mean_cascade:.1f} steps, "
            )
        print(
            f"Eval {self.num_timesteps}: mean catches {mean_catches:.2f}, "
            f"qualified {mean_qualified:.2f}, {cascade_log}drop rate {drop_rate:.0%}, "
            f"mean reward {self.last_mean_reward:.3f}"
        )
        if self.best_catch_key is None or catch_key > self.best_catch_key:
            self.model.save(self.output_dir / "best_model.zip")
            self.eval_env.save(self.output_dir / BEST_STATS)
            self.best_catch_key = catch_key
            (self.output_dir / "best_selection.json").write_text(
                json.dumps({
                    "timesteps": self.num_timesteps,
                    "mean_catches": mean_catches,
                    "mean_qualified_catches": mean_qualified,
                    "drop_rate": drop_rate,
                    "mean_reward": self.last_mean_reward,
                    **cascade_metrics,
                }, indent=2) + "\n",
                encoding="utf-8",
            )
            if self.phase == 3:
                print("New best checkpoint by final Phase 3 gate, completion, safety, cascade, catches, and reward.")
            else:
                print("New best checkpoint by catches, drop rate, and reward.")
        return keep_training


def ensure_right_palm_exploration(model: PPO) -> dict:
    """Restore exploration on the previously masked axes only when it is too small."""
    with torch.no_grad():
        right = model.policy.log_std[3:6]
        before = right.detach().exp().cpu().tolist()
        reset = right < log(0.003)
        right.masked_fill_(reset, log(0.005))
        return {
            "right_std_before_m": before,
            "right_std_after_m": right.detach().exp().cpu().tolist(),
            "reset_action_indices": (reset.nonzero(as_tuple=True)[0] + 3).cpu().tolist(),
        }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", type=int, choices=PHASES, default=1)
    parser.add_argument("--resume-from", type=Path, help="PPO checkpoint from this or an earlier phase")
    parser.add_argument("--vec-normalize-path", type=Path, help="override the resumed checkpoint's stats path")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-timesteps", type=int, default=100_000, help="additional steps when resuming")
    parser.add_argument("--n-steps", type=int, default=1024, help="rollout steps per sampler")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-envs", type=int, default=1)
    parser.add_argument("--eval-freq", type=int, default=10_000, help="training transitions between evaluations")
    parser.add_argument("--output-dir", type=Path, help="new directory for this run")
    args = parser.parse_args(argv)

    if min(args.total_timesteps, args.n_steps, args.n_envs, args.eval_freq) < 1:
        parser.error("--total-timesteps, --n-steps, --n-envs, and --eval-freq must be positive")
    rollout_size = args.n_steps * args.n_envs
    if args.batch_size < 2 or rollout_size % args.batch_size:
        parser.error("--n-steps * --n-envs must be a multiple of --batch-size (minimum 2)")
    if args.seed < 0 or args.seed + args.n_envs > 2**32:
        parser.error("training seeds must be valid uint32 values")
    if set(EVAL_SEEDS).intersection(range(args.seed, args.seed + args.n_envs)):
        parser.error("choose training seeds outside the fixed evaluation seeds")
    if args.vec_normalize_path and not args.resume_from:
        parser.error("--vec-normalize-path requires --resume-from")

    stats_path = None
    if args.resume_from:
        stats_path = args.vec_normalize_path or normalizer_path(args.resume_from)
        for path in (args.resume_from, stats_path):
            if not path.is_file():
                parser.error(f"file not found: {path}")

    output_dir = args.output_dir
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_dir = Path(f"results/phase{args.phase}_ppo") / timestamp
    output_dir.mkdir(parents=True)
    run_config = {**vars(args), "evaluation_seeds": list(EVAL_SEEDS)}
    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2, default=str) + "\n", encoding="utf-8"
    )

    # Small MLP updates on CPU do not benefit from a large Torch worker pool.
    torch.set_num_threads(1)
    factories = [
        partial(make_episode_env, args.phase, output_dir / f"train_{rank}.monitor.csv")
        for rank in range(args.n_envs)
    ]
    eval_factories = [partial(make_episode_env, args.phase) for _ in EVAL_SEEDS]
    with ExitStack() as stack:
        def build_training_env():
            # Spawn is required on Windows; closures carry just phase/path data.
            vector = (
                SubprocVecEnv(factories, start_method="spawn")
                if args.n_envs > 1 else DummyVecEnv(factories)
            )
            try:
                if stats_path is None:
                    return VecNormalize(vector, norm_reward=False)
                normalizer = VecNormalize.load(stats_path, vector)
                normalizer.training = True
                normalizer.norm_reward = False
                return normalizer
            except BaseException:
                vector.close()
                raise

        train_env = stack.enter_context(closing(build_training_env()))
        eval_env = stack.enter_context(closing(VecNormalize(
            DummyVecEnv(eval_factories), training=False, norm_reward=False
        )))
        callback = FixedSeedEvalCallback(eval_env, args.phase, output_dir, args.eval_freq)
        model_args = {
            "seed": args.seed, "n_steps": args.n_steps, "batch_size": args.batch_size,
            "device": "cpu", "verbose": 1, "learning_rate": 3e-5,
        }
        if args.resume_from:
            model = PPO.load(args.resume_from, env=train_env, **model_args)
            print(f"Resuming from {args.resume_from} at {model.num_timesteps} transitions")
            if args.phase == 2:
                exploration = ensure_right_palm_exploration(model)
                (output_dir / "resume_exploration.json").write_text(
                    json.dumps({"resume_timesteps": model.num_timesteps, **exploration}, indent=2) + "\n",
                    encoding="utf-8",
                )
                print(f"Right palm exploration: {exploration}")
        else:
            # PPO operates in metres. Begin with small exploration around the prior.
            model = PPO("MlpPolicy", train_env, policy_kwargs={"log_std_init": log(0.005)}, **model_args)
            with torch.no_grad():
                model.policy.action_net.weight.zero_()
                model.policy.action_net.bias.zero_()
        model.learn(
            total_timesteps=args.total_timesteps,
            reset_num_timesteps=args.resume_from is None,
            callback=callback,
        )
        checkpoint = output_dir / f"ppo_phase{args.phase}.zip"
        model.save(checkpoint)
        train_env.save(output_dir / FINAL_STATS)
        print(f"Saved PPO checkpoint to {checkpoint}")


if __name__ == "__main__":
    main()
