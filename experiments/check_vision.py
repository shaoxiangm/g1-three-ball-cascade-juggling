"""Fixed-seed R020 perception regressions, closed-loop metrics, and paired replay."""

import argparse
from contextlib import closing
from dataclasses import asdict, dataclass
import json
from math import sqrt
from pathlib import Path

import numpy as np

from experiments.stress_realism import measure, summarize
from src.control.ball_estimator import VISION_LEVELS, VisionChain
from src.controllers.cascade_controller import predict_landing
from src.envs.juggling_env import JugglingEnv
from src.eval import EVAL_SEEDS


@dataclass
class Errors:
    state_samples: int = 0
    position_sq: float = 0.
    velocity_sq: float = 0.
    landing_candidates: int = 0
    landing_samples: int = 0
    landing_sq: float = 0.
    paired_xy_sq: float = 0.

    def sample(self, vision, position, velocity, supported, plane):
        for i, (p, v) in enumerate(zip(position, velocity, strict=True)):
            if supported[i] or p[2] < .80 or (abs(v[2]) < .30 and p[2] < 1.0):
                continue
            if vision.capture_ticks[i] < 0:
                continue
            dp = vision.positions[i] - p
            dv = vision.velocities[i] - v
            self.position_sq += float(dp @ dp)
            self.velocity_sq += float(dv @ dv)
            self.state_samples += 1
            oracle = predict_landing(p, v, plane) if v[2] < -.15 else None
            if oracle is None or oracle[1] > .35:
                continue
            self.landing_candidates += 1
            forecast = predict_landing(vision.positions[i], vision.velocities[i], plane)
            if forecast is None:
                continue
            delta = forecast[0][:2] - oracle[0][:2]
            self.landing_sq += float(delta @ delta)
            self.paired_xy_sq += float(dp[:2] @ dp[:2])
            self.landing_samples += 1

    def summary(self):
        return dict(
            position_rmse_m=sqrt(self.position_sq / self.state_samples) if self.state_samples else None,
            velocity_rmse_mps=sqrt(self.velocity_sq / self.state_samples) if self.state_samples else None,
            landing_rmse_m=sqrt(self.landing_sq / self.landing_samples) if self.landing_samples else None,
            landing_amplification=sqrt(self.landing_sq / self.paired_xy_sq) if self.paired_xy_sq else None,
            state_samples=self.state_samples, landing_candidates=self.landing_candidates,
            landing_samples=self.landing_samples,
        )

    def merge(self, other):
        for field, value in vars(other).items():
            setattr(self, field, getattr(self, field) + value)


def true_state(env):
    supported = [side is not None for side in env.ball_support]
    supported[2] |= env.cascade_prior.feeder.supports_ball()
    return env.ball_positions, env.ball_velocities, supported, env.cascade_prior.pattern.catch[0, 2]


def closed_loop(level, filter_enabled):
    rows = []
    total_errors = Errors()
    with closing(JugglingEnv(phase=3, realism_level=level, use_estimator=filter_enabled)) as env:
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        for seed in EVAL_SEEDS:
            obs, info = env.reset(seed=seed)
            vision = env.cascade_prior.vision
            assert vision.received == 0 and np.all(vision.capture_ticks == -1)
            # Changing simulator storage before sensor delivery cannot alter policy features.
            original = env.ball_positions[0].copy()
            env.ball_positions[0][:] += [.20, .10, .15]
            np.testing.assert_array_equal(env._observation(), obs)
            env.ball_positions[0][:] = original
            errors = Errors()
            done = truncated = False
            while not (done or truncated):
                obs, _, done, truncated, info = env.step(action)
                assert obs.shape == (48,) and np.all(np.isfinite(obs))
                if not done:
                    errors.sample(vision, *true_state(env))
            total_errors.merge(errors)
            rows.append(dict(
                seed=seed, steps=info["steps"], dropped=info["dropped"], collisions=info["air_collision_steps"],
                cascade=info["cascade_steps"], delivered=vision.received, dropped_frames=vision.dropped,
                sensors=errors.summary(),
                outcome="drop" if info["dropped"] else "collision" if info["air_collision_steps"] else "completed",
            ))
    return dict(episodes=rows, **summarize(rows), sensors=total_errors.summary())


def paired_replay():
    """Give both observers identical camera streams on the same L1 physical trajectory."""
    results = {"raw": Errors(), "kf": Errors()}
    cfg = VISION_LEVELS["l3_vision_mild"]
    with closing(JugglingEnv(phase=3, realism_level="l1_showcase", frame_skip=1,
                            max_episode_steps=5000)) as env:
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        for seed in EVAL_SEEDS:
            env.reset(seed=seed)
            prior = env.cascade_prior
            start = np.vstack((prior.pattern.catch + [0., 0., .001], env.data.site_xpos[prior.feeder.site]))
            sensors = {key: VisionChain(cfg, env.dt, np.random.default_rng(seed), start, key == "kf")
                       for key in results}
            for observer in sensors.values():
                observer.update(env.ball_positions, [True] * 3)
            while True:
                _, _, done, truncated, info = env.step(action)
                position, velocity, supported, plane = true_state(env)
                for key, observer in sensors.items():
                    observer.update(position, supported)
                    if info["steps"] % 10 == 0 and not done:
                        results[key].sample(observer, position, velocity, supported, plane)
                if done or truncated:
                    break
            assert sensors["raw"].received == sensors["kf"].received
            assert sensors["raw"].dropped == sensors["kf"].dropped
    return {key: error.summary() for key, error in results.items()}


def fmt(value, scale=1):
    return "-" if value is None else f"{scale * value:.3f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r019", type=Path, default=Path("results/g1_r019_sim2real_l2/results.json"))
    parser.add_argument("--output", type=Path, default=Path("results/g1_r020_sim2real_l3"))
    args = parser.parse_args()
    reference = json.loads(args.r019.read_text(encoding="utf-8"))["runs"]
    regressions = {}
    for level in ("l1_showcase", "l2_mild"):
        baseline = measure(level)
        expected = reference[level]["episodes"]
        assert baseline == expected, f"{level} regression does not match R019"
        regressions[level] = dict(hash_match=True, **summarize(baseline))
        print(level, regressions[level], flush=True)
    runs = {}
    for level, enabled, label in (("l3_vision_mild", False, "mild_raw"), ("l3_vision_mild", True, "mild_kf"),
                                  ("l3_vision_moderate", True, "moderate_kf")):
        runs[label] = closed_loop(level, enabled)
        print(label, {key: val for key, val in runs[label].items() if key != "episodes"}, flush=True)
    paired = paired_replay()
    print("paired_mild_replay", paired, flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    raw = dict(seeds=EVAL_SEEDS, regressions=regressions, closed_loop=runs,
               settings={k: asdict(v) for k, v in VISION_LEVELS.items()}, paired_replay=paired)
    (args.output / "results.json").write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# R020 Phase 3 delayed vision",
        "",
        "Position and velocity RMSE use the Euclidean vector error in flight. Landing amplification is "
        "landing XY RMSE divided by current XY position RMSE on the same valid forecast samples.",
        "",
        "| Run | Full | Drops | Collisions | Mean step | Position RMSE (mm) | Velocity RMSE (m/s) | "
        "Landing RMSE (mm) | Amplification | Valid landing forecasts |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, run in runs.items():
        m = run["sensors"]
        mean = np.mean([row["steps"] for row in run["episodes"]])
        lines.append(
            f"| {label} | {run['completed']}/10 | {run['drops']*10}% | {run['collisions']*10}% "
            f"| {mean:.1f} | {fmt(m['position_rmse_m'], 1000)} | {fmt(m['velocity_rmse_mps'])} "
            f"| {fmt(m['landing_rmse_m'], 1000)} | {fmt(m['landing_amplification'])} "
            f"| {m['landing_samples']}/{m['landing_candidates']} |"
        )
    lines.extend(("", "## Paired Mild playback on identical L1 trajectories", "",
                  "| Observer | Position RMSE (mm) | Velocity RMSE (m/s) | Landing RMSE (mm) | Amplification | Valid |",
                  "|---|---:|---:|---:|---:|---:|"))
    for label, m in paired.items():
        lines.append(
            f"| {label} | {fmt(m['position_rmse_m'], 1000)} | {fmt(m['velocity_rmse_mps'])} "
            f"| {fmt(m['landing_rmse_m'], 1000)} | {fmt(m['landing_amplification'])} "
            f"| {m['landing_samples']}/{m['landing_candidates']} |"
        )
    for label, run in runs.items():
        lines.extend(("", f"## {label}", "", "| Seed | Steps | Outcome | Received | Dropped camera samples |",
                      "|---:|---:|---|---:|---:|"))
        for row in run["episodes"]:
            lines.append(f"| {row['seed']} | {row['steps']} | {row['outcome']} | {row['delivered']} | {row['dropped_frames']} |")
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
