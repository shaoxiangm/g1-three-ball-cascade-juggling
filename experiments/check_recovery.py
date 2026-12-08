"""R022 paired tests and read-only MuJoCo substep instrumentation."""

import argparse
from contextlib import closing
from itertools import combinations
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

# The same instrumentation can run from the historical source worktree.
sys.path.insert(0, str(Path.cwd()))

from experiments.stress_realism import episode, summarize
from src.controllers.cascade_controller import predict_landing
from src.envs.juggling_env import JugglingEnv

LEVELS = ("l1_showcase", "l2_mild", "l2_moderate", "l3_vision_mild", "l3_vision_moderate")
SEEDS = range(100, 110)
PAIRS = tuple(combinations(range(3), 2))


def substeps(level, seed, mode, *, catches=False):
    with closing(JugglingEnv(phase=3, realism_level=level, controller_mode=mode,
                             frame_skip=1, max_episode_steps=5000)) as env:
        env.reset(seed=seed)
        prior = env.cascade_prior
        joint_ids = set(env.model.dof_jntid[env.arm_dofs])
        wrist_ids = np.concatenate([p.motors[-3:] for p in env.kin.palms])
        rating = env.model.actuator_forcerange[wrist_ids, 1]
        previous_limits, previous_wrist = set(), set()
        limit_events = limit_ticks = wrist_events = wrist_ticks = 0
        margin, peak = np.inf, 0.
        distances = [None] * len(PAIRS)
        pair_samples = [0] * len(PAIRS)
        targets = [[] for _ in range(3)]
        contacts = [[] for _ in range(3)]
        previous_support = [None] * 3
        launch = []
        if catches:
            release = prior._release

            def observe_release(side):
                hand = prior.hands[side]
                truth = env.ball_velocities[hand.ball]
                launch.append(dict(
                    ball=hand.ball, side=side, time_s=float(env.data.time),
                    seeded_velocity=hand.separated_velocity.tolist(), true_velocity=truth.tolist(),
                    error_mps=float(np.linalg.norm(hand.separated_velocity - truth)),
                ))
                release(side)

            prior._release = observe_release

        action = np.zeros(6)
        while True:
            _, _, done, truncated, info = env.step(action)
            time = float(env.data.time)
            n = env.data.nefc
            limits = {
                int(joint) for kind, joint in zip(env.data.efc_type[:n], env.data.efc_id[:n], strict=True)
                if kind == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT and joint in joint_ids
            }
            limit_events += len(limits - previous_limits)
            limit_ticks += bool(limits)
            previous_limits = limits
            ratio = np.abs(env.data.actuator_force[wrist_ids]) / rating
            peak = max(peak, float(ratio.max()))
            saturated = set(np.flatnonzero(ratio >= 1 - 1e-8))
            wrist_events += len(saturated - previous_wrist)
            wrist_ticks += bool(saturated)
            previous_wrist = saturated
            for palm in env.kin.palms:
                q = env.data.qpos[palm.qpos]
                margin = min(margin, float(np.minimum(q - palm.limits[:, 0], palm.limits[:, 1] - q).min()))
            if time <= 1.5 + 1e-9:
                supported = [arm is not None for arm in env.ball_support]
                supported[2] |= prior.feeder.supports_ball()
                for k, (a, b) in enumerate(PAIRS):
                    if supported[a] or supported[b]:
                        continue
                    d = float(np.linalg.norm(env.ball_positions[a] - env.ball_positions[b]))
                    pair_samples[k] += 1
                    if distances[k] is None or d < distances[k]["center_m"]:
                        distances[k] = dict(pair=[a,b], center_m=d, time_s=time)
            if catches:
                for ball, side in enumerate(env.ball_support):
                    if side is not None and side != previous_support[ball]:
                        palm = env.data.site_xpos[env.cup_sites[side]]
                        contacts[ball].append(dict(
                            time_s=time, receiver=side,
                            ball_palm_xy_m=float(np.linalg.norm(env.ball_positions[ball][:2] - palm[:2])),
                            ball_palm_z_m=float(env.ball_positions[ball][2] - palm[2]),
                        ))
                previous_support = list(env.ball_support)
                for ball, flight in prior.flights.items():
                    side = flight.receiver
                    plane = prior.pattern.catch[side, 2]
                    p, v = env.ball_positions[ball], env.ball_velocities[ball]
                    if v[2] >= 0.:
                        continue
                    exact = predict_landing(p, v, plane)
                    if exact is None or exact[1] > .12:
                        continue
                    sensed = predict_landing(prior.sensed_position(ball), prior.sensed_velocity(ball), plane)
                    palm = env.data.site_xpos[env.cup_sites[side], :2]
                    goal = info["target_xyz_m"][side, :2]
                    targets[ball].append(dict(
                        receiver=side, time_s=time, time_to_plane_s=exact[1],
                        hand_phase=prior.hands[side].phase.name,
                        palm_height_m=float(env.data.site_xpos[env.cup_sites[side], 2]),
                        ball_height_m=float(p[2]),
                        prediction_error_m=None if sensed is None else float(np.linalg.norm(sensed[0][:2]-exact[0][:2])),
                        palm_tracking_error_m=float(np.linalg.norm(palm-goal)),
                        target_vs_oracle_m=float(np.linalg.norm(goal-exact[0][:2])),
                        ball_palm_xy_m=float(np.linalg.norm(p[:2]-palm)),
                    ))
            if done or truncated:
                break
        return dict(seed=seed, time_s=time, dropped=info["dropped"], dropped_balls=sorted(env.dropped_balls),
                    collision=bool(info["air_collision_steps"]), safety_stop=bool(info.get("safety_stop")),
                    joint_margin_rad=float(margin), joint_limit_events=limit_events, joint_limit_substeps=limit_ticks,
                    wrist_saturation_events=wrist_events, wrist_saturation_substeps=wrist_ticks,
                    wrist_peak_ratio=peak, distances=distances, pair_samples=pair_samples,
                    launches=launch, catch_windows=targets, contact_entries=contacts)


def safety(rows):
    return dict(
        min_joint_margin_rad=min(row["joint_margin_rad"] for row in rows),
        limit_violations=sum(row["joint_margin_rad"] < -1e-6 for row in rows),
        joint_limit_events=sum(row["joint_limit_events"] for row in rows),
        joint_limit_substeps=sum(row["joint_limit_substeps"] for row in rows),
        wrist_saturation_events=sum(row["wrist_saturation_events"] for row in rows),
        wrist_saturation_substeps=sum(row["wrist_saturation_substeps"] for row in rows),
        wrist_peak=max(row["wrist_peak_ratio"] for row in rows),
        min_center_m=min(d["center_m"] for row in rows for d in row["distances"] if d is not None),
    )


def save(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def panel(out, mode):
    result = {}
    for level in LEVELS:
        rows = [substeps(level, s, mode) for s in SEEDS]
        result[level] = dict(summary=safety(rows), episodes=rows)
        save(out, result)
        print(mode, level, result[level]["summary"], flush=True)
    return result


def drop_diagnostics():
    found = []
    for seed in SEEDS:
        if len(found) == 3:
            break
        row = substeps("l3_vision_mild", seed, "hardened", catches=True)
        if row["dropped"]:
            found.append(row)
            for ball in row["dropped_balls"]:
                samples = row["catch_windows"][ball]
                if samples:
                    near = min(samples, key=lambda sample: sample["time_to_plane_s"])
                    print(f"Mild drop seed {seed}, ball {ball}: {near}", flush=True)
                else:
                    print(f"Mild drop seed {seed}, ball {ball}: no registered inbound flight window", flush=True)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    method = parser.add_mutually_exclusive_group()
    method.add_argument("--historical", choices=("legacy", "hardened"))
    method.add_argument("--diagnose", metavar="SNAPSHOT")
    args = parser.parse_args()
    out = args.results / "g1_r022_sim2real_recovery"
    if args.historical:
        panel(out / f"historical_{args.historical}.json", args.historical)
        return
    if args.diagnose:
        save(out / (Path(args.diagnose).name + ".json"), drop_diagnostics())
        return
    previous = json.loads((args.results / "g1_r021_sim2real_hardening/comparison.json").read_text(encoding="utf-8"))["runs"]
    historical = {m: json.loads((out / f"historical_{m}.json").read_text(encoding="utf-8"))
                  for m in ("legacy", "hardened")}
    reference = json.loads((args.results / "g1_r019_sim2real_l2/r018_reference.json").read_text(encoding="utf-8"))
    results = {}
    for level in LEVELS:
        results[level] = {}
        for mode in ("legacy", "hardened"):
            with closing(JugglingEnv(phase=3, realism_level=level, controller_mode=mode)) as env:
                rows = [episode(env, seed) for seed in SEEDS]
            if mode == "legacy":
                assert rows == previous[level][mode]["episodes"], f"{level} legacy replay differs from R021"
                if level == "l1_showcase":
                    assert all(row["hash"] == reference[str(row["seed"])]["hash"] for row in rows)
            else:
                assert not any(row["outcome"] == "safety_stop" for row in rows)
            results[level][mode] = dict(summary=summarize(rows), episodes=rows)
            print(level, mode, results[level][mode]["summary"], flush=True)
    current = panel(out / "substeps.json", "hardened")
    drops = drop_diagnostics()
    nominal = results["l1_showcase"]["hardened"]["summary"]
    joint = current["l1_showcase"]["summary"]
    gates = dict(full=nominal["completed"] == 10, zero_drop=nominal["drops"] == 0,
                 zero_collision=nominal["collisions"] == 0, first_spacing=joint["min_center_m"] >= .115,
                 joint_margin=joint["min_joint_margin_rad"] >= .12)
    save(out / "comparison.json", dict(r022=results, r021=previous, historical_safety=historical,
                                       r022_safety=current, l1_hardened_gates=gates, l3_mild_drop_diagnostics=drops))
    lines = [
        "# R022 paired Phase 3 zero-residual results",
        "",
        "| Level | Version | Full | Drop | Air collision | Stops | Longest / mean clean | Median steps | "
        "Limit events / affected episodes | Wrist saturation events | Worst margin (rad) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for level in LEVELS:
        origin = "R020 legacy" if level.startswith("l3") else "R019 legacy"
        series = ((origin, previous[level]["legacy"], historical["legacy"][level]),
                  ("R021 hardened", previous[level]["hardened"], historical["hardened"][level]),
                  ("R022 hardened", results[level]["hardened"], current[level]))
        for name, run, audit in series:
            s, j = run["summary"], audit["summary"]
            lines.append(f"| {level} | {name} | {s['completed']}/10 | {10*s['drops']}% | {10*s['collisions']}% | "
                         f"{s['outcomes'].get('safety_stop',0)} | {s['longest']} / {s['mean']:.1f} | "
                         f"{s['median_steps']:g} | {j['joint_limit_events']} / {j['limit_violations']} | "
                         f"{j['wrist_saturation_events']} | {j['min_joint_margin_rad']:.5f} |")
    lines.extend(("", "All current legacy replays match R021 SHA-256 traces, and L1 also matches R018 directly.", "",
                 "## L1 minimum airborne center spacing in first 1.5 s", ""))
    for label, audit in (("R019 legacy",historical["legacy"]),("R021 hardened",historical["hardened"]),
                        ("R022 hardened",current)):
        lines.append(f"- {label}: {1000*audit['l1_showcase']['summary']['min_center_m']:.2f} mm")
    lines.extend(("", "## L2 Mild first 1.5 s pair distances (mm)", "",
                  "| Version | 0–1 | 1–2 | 0–2 |", "|---|---:|---:|---:|"))
    for label, audit in (("R019 legacy", historical["legacy"]), ("R021 hardened", historical["hardened"]),
                         ("R022 hardened", current)):
        episodes = audit["l2_mild"]["episodes"]
        minima = [min((row["distances"][index]["center_m"] for row in episodes
                       if row["distances"][index] is not None), default=None) for index in range(len(PAIRS))]
        formatted = ["–" if value is None else f"{1000 * value:.2f}" for value in minima]
        lines.append(f"| {label} | " + " | ".join(formatted) + " |")
    lines.extend(("", f"R022 hardened L1 gates: {gates}"))
    (out / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert all(gates.values()), f"R022 hardened L1 gates failed: {gates}"


if __name__ == "__main__":
    main()
