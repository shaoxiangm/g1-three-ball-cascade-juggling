"""R024 Track 1: Parallel single-switch ablation from frozen L1 hardened on dev seeds 30-39."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import json
import os
from pathlib import Path
from types import MethodType

import numpy as np

from src.control.ball_estimator import VisionSettings
from src.controllers.cascade_controller import CascadeController, R023_FEEDFORWARD, R023_PATTERN
from src.envs.juggling_env import JugglingEnv

DEV_SEEDS = list(range(30, 40))


def run_episode_audited(env: JugglingEnv, seed: int) -> dict:
    env.reset(seed=seed)
    wrist_ids = np.concatenate([p.motors[-3:] for p in env.kin.palms])
    rating = env.model.actuator_forcerange[wrist_ids, 1]
    wrist_peak = 0.0
    min_margin = np.inf
    zero = np.zeros(env.action_space.shape, dtype=np.float32)

    while True:
        _, _, done, truncated, info = env.step(zero)
        ratio = np.abs(env.data.actuator_force[wrist_ids]) / rating
        wrist_peak = max(wrist_peak, float(ratio.max()))
        for palm in env.kin.palms:
            q = env.data.qpos[palm.qpos]
            min_margin = min(min_margin, float(np.minimum(q - palm.limits[:, 0], palm.limits[:, 1] - q).min()))
        if done or truncated:
            steps = info["steps"] // 10 if env.frame_skip == 1 else info["steps"]
            cascade = info["cascade_steps"] // 10 if env.frame_skip == 1 else info["cascade_steps"]
            return {
                "seed": seed,
                "steps": int(steps),
                "time_s": float(env.data.time),
                "dropped": bool(info["dropped"]),
                "collision": bool(info["air_collision_steps"] > 0),
                "cascade": int(cascade),
                "wrist_peak": float(wrist_peak),
                "min_margin_rad": float(min_margin),
                "limit_violation": bool(min_margin < -1e-6),
                "catches": int(info["catches"]),
            }


def summarize_audited(rows: list[dict]) -> dict:
    full = sum(1 for r in rows if r["steps"] >= 500 and not r["dropped"] and not r["collision"])
    clean = [r["cascade"] if not r["collision"] else 0 for r in rows]
    return {
        "full": full,
        "drops": sum(r["dropped"] for r in rows),
        "collisions": sum(r["collision"] for r in rows),
        "longest_clean": max(clean),
        "mean_clean": float(np.mean(clean)),
        "median_steps": float(np.median([r["steps"] for r in rows])),
        "wrist_peak": float(max(r["wrist_peak"] for r in rows)),
        "limit_violations": sum(r["limit_violation"] for r in rows),
        "min_margin_rad": float(min(r["min_margin_rad"] for r in rows)),
        "mean_catches": float(np.mean([r["catches"] for r in rows])),
    }


def make_pure_l1_hardened_env(**kwargs) -> JugglingEnv:
    return JugglingEnv(
        phase=3,
        startup_mode="feeder",
        motor_profile="realistic",
        controller_mode="hardened",
        frame_skip=1,
        max_episode_steps=5000,
        **kwargs,
    )


def apply_l1_params_to_prior(prior: CascadeController):
    prior.pattern = R023_PATTERN
    prior.throw_feedforward = R023_FEEDFORWARD
    prior.kin.joint_limit_horizon = 0.016
    prior.kin.joint_limit_margin = 0.185
    prior.kin.soft_limit_band = 0.23
    prior.kin.limit_damping = 10.0
    prior.kin.velocity_filter_tau = 0.0
    prior.kin.throw_integral_gain = 0.0
    prior.kin.lead_scale = 1.0
    prior.catch_orientation_relaxation = 0.0
    prior.adaptation_gain = 0.0
    prior.adaptive_timing = False
    prior.terminal_window = 0.070


def build_case_env(case_name: str) -> JugglingEnv:
    if case_name == "l1_hardened_base":
        return make_pure_l1_hardened_env()

    if case_name == "l1_plus_r023_l2_ctrl_only":
        env = make_pure_l1_hardened_env()
        env.cascade_prior._configure_noisy_control(False)
        env.cascade_prior.kin.joint_limit_margin = 0.075
        env.cascade_prior.kin.soft_limit_band = 0.095
        env.cascade_prior.kin.velocity_filter_tau = 0.004
        return env

    if case_name == "l1_plus_r023_l3_ctrl_only":
        env = make_pure_l1_hardened_env()
        env.cascade_prior._configure_noisy_control(True)
        env.cascade_prior.kin.joint_limit_margin = 0.075
        env.cascade_prior.kin.soft_limit_band = 0.095
        env.cascade_prior.kin.velocity_filter_tau = 0.004
        return env

    if case_name in ("l1_plus_l3_enc_noise_only", "l1_plus_l3_enc_noise_tau4", "l1_plus_l3_enc_noise_tau12"):
        env = make_pure_l1_hardened_env()
        prior = env.cascade_prior
        prior.sensor_qpos = np.concatenate([p.qpos for p in prior.kin.palms])
        prior.sensor_dofs = np.concatenate([p.dofs for p in prior.kin.palms])
        prior.kin.sensor_angle_error = np.zeros(prior.model.nv)
        prior.kin.sensor_velocity_error = np.zeros(prior.model.nv)
        orig_reset = prior.reset

        def hooked_reset(self, xy_offsets=None, *, rng=None):
            orig_reset(xy_offsets, rng=rng)
            self._enc_rng = np.random.default_rng(int(rng.integers(0, 2**63)))

        def hooked_uv(self):
            true_q = self.data.qpos[self.sensor_qpos]
            true_dq = self.data.qvel[self.sensor_dofs]
            q = true_q + self._enc_rng.normal(0, 0.0005, true_q.shape)
            q = np.round(q / 0.00025) * 0.00025
            dq = true_dq + self._enc_rng.normal(0, 0.015, true_dq.shape)
            self.kin.sensor_angle_error[self.sensor_dofs] = q - true_q
            self.kin.sensor_velocity_error[self.sensor_dofs] = dq - true_dq

        prior.reset = MethodType(hooked_reset, prior)
        prior.update_vision = MethodType(hooked_uv, prior)
        if case_name == "l1_plus_l3_enc_noise_tau4":
            prior.kin.velocity_filter_tau = 0.004
        elif case_name == "l1_plus_l3_enc_noise_tau12":
            prior.kin.velocity_filter_tau = 0.012
        return env

    if case_name in ("l1_plus_cam_kalman_only", "l1_plus_cam_kalman_tactile_aim"):
        zero_enc_vision = VisionSettings(100, 0.016, (0.0015, 0.0015, 0.0025), 0.02, 0.0, 0.0)
        vh = ("slip_isolation",) if case_name == "l1_plus_cam_kalman_only" else ("tactile", "slip_isolation", "aim_lock")
        # Build with l3_vision_mild then override vision_settings & L1 params
        env = JugglingEnv(phase=3, realism_level="l3_vision_mild", controller_mode="hardened",
                          vision_hardening=vh, frame_skip=1, max_episode_steps=5000)
        prior = env.cascade_prior
        apply_l1_params_to_prior(prior)
        prior.vision_settings = zero_enc_vision
        orig_reset = prior.reset

        def hooked_reset(self, xy_offsets=None, *, rng=None):
            orig_reset(xy_offsets, rng=rng)
            self.vision.read_encoders = lambda angles, velocities: (angles.copy(), velocities.copy())
            self.kin.sensor_angle_error.fill(0.0)
            self.kin.sensor_velocity_error.fill(0.0)
            if self.hardened_vision:
                self.encoder_position = self.data.qpos[self.sensor_qpos].copy()
                self.encoder_velocity = self.data.qvel[self.sensor_dofs].copy()

        prior.reset = MethodType(hooked_reset, prior)
        return env

    if case_name == "l3_mild_with_l1_params":
        env = JugglingEnv(phase=3, realism_level="l3_vision_mild", controller_mode="hardened",
                          frame_skip=1, max_episode_steps=5000)
        apply_l1_params_to_prior(env.cascade_prior)
        return env

    if case_name == "l3_mild_l1_params_no_tactile":
        env = JugglingEnv(phase=3, realism_level="l3_vision_mild", controller_mode="hardened",
                          vision_hardening=("slip_isolation",), frame_skip=1, max_episode_steps=5000)
        apply_l1_params_to_prior(env.cascade_prior)
        return env

    if case_name == "l3_mild_r023_default":
        return JugglingEnv(phase=3, realism_level="l3_vision_mild", controller_mode="hardened",
                           frame_skip=1, max_episode_steps=5000)

    if case_name == "l2_mild_with_l1_params":
        env = JugglingEnv(phase=3, realism_level="l2_mild", controller_mode="hardened",
                          frame_skip=1, max_episode_steps=5000)
        apply_l1_params_to_prior(env.cascade_prior)
        return env

    if case_name.startswith("l2_mild_eff_"):
        eff = case_name.replace("l2_mild_eff_", "")
        env = JugglingEnv(phase=3, realism_level="l2_mild", realism_effects=(eff,),
                          controller_mode="hardened", frame_skip=1, max_episode_steps=5000)
        apply_l1_params_to_prior(env.cascade_prior)
        return env

    if case_name == "l2_mild_r023_default":
        return JugglingEnv(phase=3, realism_level="l2_mild", controller_mode="hardened",
                           frame_skip=1, max_episode_steps=5000)

    raise ValueError(case_name)


def run_worker(case_name: str):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    with closing(build_case_env(case_name)) as env:
        rows = [run_episode_audited(env, s) for s in DEV_SEEDS]
    s = summarize_audited(rows)
    return case_name, {"summary": s, "episodes": rows}


CASES = [
    "l1_hardened_base",
    "l1_plus_r023_l2_ctrl_only",
    "l1_plus_r023_l3_ctrl_only",
    "l1_plus_l3_enc_noise_only",
    "l1_plus_l3_enc_noise_tau4",
    "l1_plus_l3_enc_noise_tau12",
    "l1_plus_cam_kalman_only",
    "l1_plus_cam_kalman_tactile_aim",
    "l3_mild_with_l1_params",
    "l3_mild_l1_params_no_tactile",
    "l3_mild_r023_default",
    "l2_mild_with_l1_params",
    "l2_mild_eff_torque",
    "l2_mild_eff_delay",
    "l2_mild_eff_encoder",
    "l2_mild_eff_physics",
    "l2_mild_r023_default",
]


def main():
    results = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for name, res in pool.map(run_worker, CASES):
            results[name] = res
            s = res["summary"]
            print(
                f"[{name:30s}] full={s['full']:2d}/10 drops={s['drops']:2d} coll={s['collisions']:2d} "
                f"clean={s['longest_clean']:3d}/{s['mean_clean']:5.1f} med={s['median_steps']:5.1f} "
                f"wrist={s['wrist_peak']:5.1%} viol={s['limit_violations']:2d} catches={s['mean_catches']:4.1f}",
                flush=True,
            )
    out_dir = Path("results/g1_r024_parallel_rl_recovery")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "track1_single_switch_dev.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
