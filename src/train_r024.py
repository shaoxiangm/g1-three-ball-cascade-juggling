"""R024 Zero-Init Curriculum Residual PPO trainer with strict dev-seed (30-39) gating."""

import argparse
from contextlib import ExitStack, closing
import json
from math import log
from pathlib import Path
from functools import partial

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from src.envs.juggling_env import ENV_ID, EPISODE_STEPS
from src.eval import BEST_STATS, FINAL_STATS

DEV_EVAL_SEEDS = tuple(range(30, 40))


class ResidualShapingWrapper(gym.Wrapper):
    """Training-only reward shaping: equalize drop vs collision penalty, reward survival, smooth residuals."""

    def __init__(
        self,
        env: gym.Env,
        *,
        drop_penalty: float = 5.0,
        alive_bonus: float = 0.03,
        l2_coef: float = 2.0,
        diff_coef: float = 5.0,
    ):
        super().__init__(env)
        self.drop_penalty = drop_penalty
        self.alive_bonus = alive_bonus
        self.l2_coef = l2_coef
        self.diff_coef = diff_coef
        self.prev_action = np.zeros(env.action_space.shape, dtype=np.float64)

    def reset(self, **kwargs):
        self.prev_action.fill(0.0)
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        act = np.asarray(action, dtype=np.float64)
        diff = act - self.prev_action
        self.prev_action[:] = act
        shaped = float(reward) - self.l2_coef * float(act @ act) - self.diff_coef * float(diff @ diff)
        if terminated and info.get("dropped", False):
            shaped -= self.drop_penalty
        elif not terminated:
            shaped += self.alive_bonus
        return obs, shaped, terminated, truncated, info


def make_r024_env(
    *,
    realism_level: str,
    controller_mode: str = "hardened",
    curriculum_alpha: float = 1.0,
    recovery_config: dict | None = None,
    monitor_path: Path | None = None,
    train_shaping: bool = False,
):
    env = gym.make(
        ENV_ID,
        phase=3,
        realism_level=realism_level,
        controller_mode=controller_mode,
        curriculum_alpha=curriculum_alpha,
        recovery_config=recovery_config,
    )
    if train_shaping:
        env = ResidualShapingWrapper(env)
    filename = str(monitor_path) if monitor_path is not None else None
    return Monitor(env, filename)


def linear_schedule(initial_value: float, final_value: float):
    def func(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)
    return func


def apply_zero_init(model: PPO, weight_scale: float = 0.0) -> None:
    with torch.no_grad():
        if weight_scale <= 0.0:
            model.policy.action_net.weight.zero_()
        else:
            torch.nn.init.normal_(model.policy.action_net.weight, mean=0.0, std=weight_scale)
        model.policy.action_net.bias.zero_()


class DevCurriculumEvalCallback(BaseCallback):
    """Evaluate on independent dev seeds 30-39 at full alpha=1.0 and ramp curriculum alpha."""

    def __init__(
        self,
        eval_env: VecNormalize,
        train_env: VecNormalize,
        output_dir: Path,
        eval_freq: int,
        alpha_schedule: list[float],
        ramp_success_full: int = 3,
        ramp_median_steps: float = 180.0,
        min_steps_per_stage: int = 100_000,
        critic_warmup_steps: int = 20_000,
        target_log_std_init: float = log(0.0008),
    ):
        super().__init__(verbose=0)
        self.eval_env = eval_env
        self.train_env = train_env
        self.output_dir = output_dir
        self.eval_freq = eval_freq
        self.alpha_schedule = alpha_schedule
        self.stage_idx = 0
        self.stage_start_step = 0
        self.ramp_success_full = ramp_success_full
        self.ramp_median_steps = ramp_median_steps
        self.min_steps_per_stage = min_steps_per_stage
        self.critic_warmup_steps = critic_warmup_steps
        self.target_log_std_init = target_log_std_init
        self.actor_frozen = False
        self.next_eval_step = eval_freq
        self.last_eval_step = None
        self.best_key: tuple | None = None
        self.history: list[dict] = []

    def _set_actor_frozen(self, frozen: bool) -> None:
        policy = self.model.policy
        for mod in (policy.mlp_extractor.policy_net, policy.action_net):
            for p in mod.parameters():
                p.requires_grad = not frozen
        policy.log_std.requires_grad = not frozen
        with torch.no_grad():
            if frozen:
                policy.log_std.fill_(log(0.0002))
            else:
                policy.log_std.fill_(self.target_log_std_init)
        self.actor_frozen = frozen

    def _sync_stats(self) -> None:
        self.eval_env.obs_rms = self.train_env.obs_rms
        self.eval_env.ret_rms = self.train_env.ret_rms

    def _run_dev_eval(self, alpha: float) -> dict:
        self._sync_stats()
        self.eval_env.env_method("set_curriculum_alpha", alpha)
        n_envs = self.eval_env.num_envs
        if n_envs != len(DEV_EVAL_SEEDS):
            raise RuntimeError(f"Expected {len(DEV_EVAL_SEEDS)} eval envs, got {n_envs}")
        self.eval_env.seed(DEV_EVAL_SEEDS[0])
        obs = self.eval_env.reset()
        dones = np.zeros(n_envs, dtype=bool)
        ep_rewards = np.zeros(n_envs, dtype=float)
        infos = [None] * n_envs
        while not np.all(dones):
            actions, _ = self.model.predict(obs, deterministic=True)
            obs, rewards, step_dones, step_infos = self.eval_env.step(actions)
            for i in range(n_envs):
                if not dones[i]:
                    ep_rewards[i] += float(rewards[i])
                    if step_dones[i]:
                        dones[i] = True
                        infos[i] = step_infos[i]
        if [info["seed"] for info in infos] != list(DEV_EVAL_SEEDS):
            raise RuntimeError(f"Dev seed mismatch: {[info['seed'] for info in infos]}")
        full = sum(1 for info in infos if info["steps"] == EPISODE_STEPS and not info["dropped"] and not info["air_collision_steps"])
        drops = sum(1 for info in infos if info["dropped"])
        colls = sum(1 for info in infos if info["air_collision_steps"] > 0)
        clean = [info["cascade_steps"] if info["air_collision_steps"] == 0 else 0 for info in infos]
        mean_clean = float(np.mean(clean))
        longest_clean = int(max(clean))
        med_steps = float(np.median([info["steps"] for info in infos]))
        mean_reward = float(np.mean(ep_rewards))
        mean_catches = float(np.mean([info["catches"] for info in infos]))
        return {
            "alpha": float(alpha),
            "full": int(full),
            "drops": int(drops),
            "collisions": int(colls),
            "longest_clean": longest_clean,
            "mean_clean": mean_clean,
            "median_steps": med_steps,
            "mean_catches": mean_catches,
            "mean_reward": mean_reward,
        }

    def _evaluate(self) -> None:
        self.last_eval_step = self.num_timesteps
        cur_alpha = self.alpha_schedule[self.stage_idx]
        cur_res = self._run_dev_eval(cur_alpha)
        full_res = cur_res if cur_alpha >= 1.0 - 1e-12 else self._run_dev_eval(1.0)

        # Save best strictly by full-noise (alpha=1.0) dev-seed performance!
        key = (
            full_res["full"],
            round(full_res["mean_clean"], 2),
            -(full_res["drops"] + full_res["collisions"]),
            -full_res["collisions"],
            round(full_res["median_steps"], 1),
            round(full_res["mean_reward"], 3),
        )
        is_best = self.best_key is None or key > self.best_key
        if is_best:
            self.best_key = key
            self.model.save(self.output_dir / "best_model.zip")
            self.train_env.save(self.output_dir / BEST_STATS)
            (self.output_dir / "best_selection.json").write_text(
                json.dumps({"timesteps": self.num_timesteps, "dev_alpha1": full_res, "dev_cur": cur_res}, indent=2) + "\n",
                encoding="utf-8",
            )

        record = {
            "timesteps": self.num_timesteps,
            "stage_idx": self.stage_idx,
            "cur_alpha": cur_alpha,
            "cur_eval": cur_res,
            "alpha1_eval": full_res,
            "is_best": is_best,
        }
        self.history.append(record)
        (self.output_dir / "eval_history.json").write_text(
            json.dumps(self.history, indent=2) + "\n", encoding="utf-8"
        )
        self.model.save(self.output_dir / "latest_model.zip")
        self.train_env.save(self.output_dir / "latest_vec_normalize.pkl")
        print(
            f"[Step {self.num_timesteps:7d} | alpha={cur_alpha:.2f}] "
            f"cur(full={cur_res['full']}/10 med={cur_res['median_steps']:.0f} clean={cur_res['mean_clean']:.1f} r={cur_res['mean_reward']:.2f}) | "
            f"alpha=1.0(full={full_res['full']}/10 drop={full_res['drops']} coll={full_res['collisions']} "
            f"clean={full_res['longest_clean']}/{full_res['mean_clean']:.1f} med={full_res['median_steps']:.0f} r={full_res['mean_reward']:.2f})"
            + (" *BEST*" if is_best else ""),
            flush=True,
        )

        # Curriculum ramp check (always spend at least min_steps_per_stage in current stage)
        if self.stage_idx + 1 < len(self.alpha_schedule):
            steps_in_stage = self.num_timesteps - self.stage_start_step
            ready = (
                steps_in_stage >= self.min_steps_per_stage
                and (
                    cur_res["full"] >= self.ramp_success_full
                    or cur_res["median_steps"] >= self.ramp_median_steps
                )
            ) or steps_in_stage >= 2 * self.min_steps_per_stage
            if ready:
                self.stage_idx += 1
                self.stage_start_step = self.num_timesteps
                new_alpha = self.alpha_schedule[self.stage_idx]
                self.train_env.env_method("set_curriculum_alpha", new_alpha)
                print(f">>> Curriculum ramp: alpha {cur_alpha:.2f} -> {new_alpha:.2f} at {self.num_timesteps} steps", flush=True)

    def _on_training_start(self) -> None:
        self.stage_start_step = self.num_timesteps
        self.next_eval_step = (self.num_timesteps // self.eval_freq + 1) * self.eval_freq
        if self.critic_warmup_steps > 0:
            self._set_actor_frozen(True)
            print(f">>> Critic & VecNormalize warmup for {self.critic_warmup_steps} steps (actor frozen)", flush=True)
        self._evaluate()

    def _on_rollout_start(self) -> None:
        if self.actor_frozen and self.num_timesteps >= self.critic_warmup_steps:
            self._set_actor_frozen(False)
            print(f">>> Actor unfrozen before rollout at {self.num_timesteps} steps (log_std={self.target_log_std_init:.3f})", flush=True)

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval_step:
            self.next_eval_step = (self.num_timesteps // self.eval_freq + 1) * self.eval_freq
            self._evaluate()
        return True

    def _on_training_end(self) -> None:
        if self.last_eval_step != self.num_timesteps:
            self._evaluate()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--realism-level", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--recovery-config", type=Path, default=None)
    parser.add_argument("--total-timesteps", type=int, default=2_000_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--n-steps", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=80)
    parser.add_argument("--eval-freq", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr-start", type=float, default=4e-5)
    parser.add_argument("--lr-end", type=float, default=8e-6)
    parser.add_argument("--clip-range", type=float, default=0.10)
    parser.add_argument("--n-epochs", type=int, default=4)
    parser.add_argument("--target-kl", type=float, default=0.015)
    parser.add_argument("--log-std-init", type=float, default=log(0.00035))
    parser.add_argument("--weight-scale", type=float, default=0.0)
    parser.add_argument("--norm-reward", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--alpha-schedule", type=float, nargs="+", default=[0.05, 0.15, 0.30, 0.50, 0.75, 1.0])
    parser.add_argument("--min-steps-per-stage", type=int, default=100_000)
    parser.add_argument("--critic-warmup-steps", type=int, default=0)
    parser.add_argument("--ramp-full", type=int, default=3)
    parser.add_argument("--ramp-median-steps", type=float, default=180.0)
    parser.add_argument("--net-arch", type=int, nargs="+", default=[128, 128])
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--vec-normalize-path", type=Path, default=None)
    args = parser.parse_args(argv)

    if set(DEV_EVAL_SEEDS).intersection(range(args.seed, args.seed + args.n_envs)):
        parser.error("Training seeds must not overlap dev seeds 30-39")
    if set(range(100, 110)).intersection(range(args.seed, args.seed + args.n_envs)):
        parser.error("Training seeds must not overlap formal seeds 100-109")

    recovery_cfg = None
    if args.recovery_config is not None:
        raw = json.loads(args.recovery_config.read_text(encoding="utf-8"))
        recovery_cfg = raw.get("config", raw) or None

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "run_config.json").write_text(
        json.dumps({**vars(args), "recovery_cfg": recovery_cfg, "dev_eval_seeds": list(DEV_EVAL_SEEDS)}, indent=2, default=str) + "\n",
        encoding="utf-8",
    )

    torch.set_num_threads(1)
    init_alpha = args.alpha_schedule[0]
    factories = [
        partial(
            make_r024_env,
            realism_level=args.realism_level,
            controller_mode="hardened",
            curriculum_alpha=init_alpha,
            recovery_config=recovery_cfg,
            monitor_path=args.output_dir / f"train_{rank}.monitor.csv",
            train_shaping=True,
        )
        for rank in range(args.n_envs)
    ]
    eval_factories = [
        partial(
            make_r024_env,
            realism_level=args.realism_level,
            controller_mode="hardened",
            curriculum_alpha=1.0,
            recovery_config=recovery_cfg,
        )
        for _ in DEV_EVAL_SEEDS
    ]

    with ExitStack() as stack:
        vec = SubprocVecEnv(factories, start_method="spawn") if args.n_envs > 1 else DummyVecEnv(factories)
        if args.resume_from is not None:
            stats_path = args.vec_normalize_path or args.resume_from.with_name(BEST_STATS)
            train_env = stack.enter_context(closing(VecNormalize.load(stats_path, vec)))
            train_env.training = True
            train_env.norm_reward = args.norm_reward
        else:
            train_env = stack.enter_context(closing(VecNormalize(vec, norm_reward=args.norm_reward)))
        eval_env = stack.enter_context(
            closing(VecNormalize(DummyVecEnv(eval_factories), training=False, norm_reward=False))
        )
        cb = DevCurriculumEvalCallback(
            eval_env=eval_env,
            train_env=train_env,
            output_dir=args.output_dir,
            eval_freq=args.eval_freq,
            alpha_schedule=args.alpha_schedule,
            ramp_success_full=args.ramp_full,
            ramp_median_steps=args.ramp_median_steps,
            min_steps_per_stage=args.min_steps_per_stage,
            critic_warmup_steps=args.critic_warmup_steps,
            target_log_std_init=args.log_std_init,
        )
        if args.resume_from is not None:
            model = PPO.load(
                args.resume_from,
                env=train_env,
                device="cpu",
                learning_rate=linear_schedule(args.lr_start, args.lr_end),
                clip_range=args.clip_range,
                target_kl=args.target_kl,
                n_epochs=args.n_epochs,
                gamma=args.gamma,
                n_steps=args.n_steps,
                batch_size=args.batch_size,
            )
            with torch.no_grad():
                model.policy.log_std.fill_(args.log_std_init)
            print(f"Resumed from {args.resume_from} (log_std reset to {args.log_std_init:.3f})", flush=True)
        else:
            model = PPO(
                "MlpPolicy",
                train_env,
                seed=args.seed,
                n_steps=args.n_steps,
                batch_size=args.batch_size,
                n_epochs=args.n_epochs,
                gamma=args.gamma,
                learning_rate=linear_schedule(args.lr_start, args.lr_end),
                clip_range=args.clip_range,
                target_kl=args.target_kl,
                policy_kwargs={"log_std_init": args.log_std_init, "net_arch": list(args.net_arch)},
                device="cpu",
                verbose=0,
            )
            apply_zero_init(model, weight_scale=args.weight_scale)
        model.learn(total_timesteps=args.total_timesteps, reset_num_timesteps=args.resume_from is None, callback=cb)
        model.save(args.output_dir / "final_model.zip")
        train_env.save(args.output_dir / FINAL_STATS)
        print(f"Training complete. Output: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
