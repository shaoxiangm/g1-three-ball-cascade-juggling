"""Reproduce the R019 paired zero-residual evaluation without running training."""

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import struct

import mujoco
import numpy as np

from src.controllers.cascade_controller import predict_landing
from src.controllers.realism import EFFECTS, L2_SETTINGS
from src.envs.juggling_env import JugglingEnv
from src.eval import EVAL_SEEDS

def episode(env, seed):
    digest = sha256()
    obs, info = env.reset(seed=seed)
    integration = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(env.model, integration))

    def sample(obs):
        mujoco.mj_getState(env.model, env.data, state, integration)
        digest.update(state.tobytes())
        digest.update(obs.tobytes())

    sample(obs)
    zero = np.zeros(env.action_space.shape, dtype=np.float32)
    last_contact = [None] * 3
    peak_miss = [0.0] * 3
    while True:
        prior = env.cascade_prior
        incoming = prior.flights.copy()
        cradled = {hand.ball for hand in prior.hands}
        for ball, flight in incoming.items():
            catch = prior.pattern.catch[flight.receiver]
            if env.ball_velocities[ball][2] < 0:
                predicted = predict_landing(env.ball_positions[ball], env.ball_velocities[ball], catch[2])
                if predicted and predicted[1] < .20:
                    peak_miss[ball] = max(peak_miss[ball], float(np.linalg.norm(predicted[0][:2] - catch[:2])))
        obs, reward, done, truncated, info = env.step(zero)
        sample(obs)
        digest.update(struct.pack("<d??", reward, done, truncated))
        for ball, side in enumerate(env.ball_support):
            if side is not None:
                last_contact[ball] = env.data.time
        if done or truncated:
            dropped_balls = sorted(env.dropped_balls)
            if info["air_collision_steps"]:
                mode = "air_collision"
            elif info.get("safety_stop") and not dropped_balls:
                mode = "safety_stop"
            elif dropped_balls:
                ball = dropped_balls[0]
                if ball in cradled:
                    mode = "lost_from_hand"
                elif ball == 2 and not prior.feeder.released:
                    mode = "feeder_unreleased"
                elif ball in incoming:
                    mode = "flight_not_secured"
                else:
                    mode = "ground_after_untracked_separation"
            else:
                mode = "completed"
            return dict(
                hash=digest.hexdigest(), seed=seed, steps=info["steps"],
                cascade=info["cascade_steps"], dropped=bool(info["dropped"]),
                collisions=info["air_collision_steps"], outcome=mode,
                dropped_balls=dropped_balls, time_s=float(env.data.time),
                throw_count=info["throws"], captures_per_ball=prior.catches_per_ball.tolist(),
                feeder_released=bool(prior.feeder.released),
                last_hand_contact_s=last_contact, largest_late_preview_offset_m=peak_miss,
            )



def measure(level, effects=None, damping=1.0, lead=1.0):
    with closing(JugglingEnv(phase=3, realism_level=level, realism_effects=effects)) as env:
        env.kin.feedback_damping_scale = damping
        env.kin.lead_scale = lead
        return [episode(env, seed) for seed in EVAL_SEEDS]


def summarize(rows):
    full = [row for row in rows if row["steps"] == 500 and not (row["dropped"] or row["collisions"] or row["outcome"] == "safety_stop")]
    # Collision episodes contribute zero, consistent with the acceptance callback.
    clean = [row["cascade"] if not row["collisions"] else 0 for row in rows]
    return dict(
        completed=len(full), drops=sum(row["dropped"] for row in rows),
        collisions=sum(row["collisions"] > 0 for row in rows),
        longest=max(clean), mean=sum(clean) / len(rows),
        median_steps=float(np.median([row["steps"] for row in rows])),
        outcomes=dict(Counter(row["outcome"] for row in rows if row["outcome"] != "completed")),
    )


def check_reseed():
    old_global = np.random.get_state()
    with closing(JugglingEnv(phase=3, realism_level="l2_moderate")) as env:
        first = episode(env, 100)
        episode(env, 101)
        assert first == episode(env, 100), "L2 state leaked across episode resets"
    new_global = np.random.get_state()
    assert old_global[0] == new_global[0] and np.array_equal(old_global[1], new_global[1])
    assert old_global[2:] == new_global[2:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/g1_r019_sim2real_l2"))
    args = parser.parse_args()
    out = args.output
    reference = json.loads((out / "r018_reference.json").read_text(encoding="utf-8"))
    runs = {}
    summaries = {}

    def run(label, level, effects=None, damping=1.0, lead=1.0):
        rows = measure(level, effects, damping, lead)
        runs[label] = dict(level=level, effects=effects, damping=damping, lead=lead, episodes=rows)
        summaries[label] = summarize(rows)
        print(label, summaries[label], flush=True)
        return rows

    base = run("l1_showcase", "l1_showcase")
    assert all(row["hash"] == reference[str(row["seed"])]["hash"] for row in base)
    assert all(row["steps"] == 500 and row["cascade"] == 412 and not (row["collisions"] or row["dropped"]) for row in base)
    print("10/10 R018 integration-state, observation and reward hashes match.", flush=True)
    check_reseed()
    print("L2 re-seeding and global NumPy RNG isolation passed.", flush=True)
    for level in L2_SETTINGS:
        run(level, level)
    for effect in EFFECTS:
        run(effect + "_only", "l2_moderate", (effect,))
    if summaries["l2_mild"]["drops"] > 2:
        run("mild_damping_110", "l2_mild", damping=1.10)
        run("mild_lead_110", "l2_mild", lead=1.10)

    raw = dict(seeds=EVAL_SEEDS, r018_hash_match=True,
               settings={k: asdict(v) for k, v in L2_SETTINGS.items()},
               summaries=summaries, runs=runs)
    (out / "results.json").write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# R019 Phase 3 zero-residual stress tests",
        "",
        "Ten seeds (100–109), 500 steps each. Episodes with an air collision contribute zero to clean cascade statistics.",
        "",
        "| Run | Completed | Drop rate | Air collision rate | Longest clean | Mean clean | Median duration (steps) | Failure observations |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for label, summary in summaries.items():
        causes = ", ".join(f"{name} x{count}" for name, count in sorted(summary["outcomes"].items())) or "-"
        lines.append(
            f"| {label} | {summary['completed']}/10 | {10*summary['drops']}% | {10*summary['collisions']}% "
            f"| {summary['longest']} | {summary['mean']:.1f} | {summary['median_steps']:g} | {causes} |"
        )
    for label, run_data in runs.items():
        lines.extend(("", f"## {label}", "",
                      "| Seed | Steps | Clean cascade | Catches per ball | Outcome | Dropped balls |",
                      "|---|---:|---:|---|---|---|"))
        for row in run_data["episodes"]:
            clean = row["cascade"] if not row["collisions"] else 0
            lines.append(
                f"| {row['seed']} | {row['steps']} | {clean} | {row['captures_per_ball']} "
                f"| {row['outcome']} | {row['dropped_balls']} |"
            )
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
