"""Substep diagnostics for the original Phase 3 controller."""

import argparse
from collections import deque
from contextlib import closing
from itertools import combinations
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

# Allows the same diagnostics to be run against the clean R020 worktree.
sys.path.insert(0, str(Path.cwd()))

from src.controllers.side_feeder import SideFeeder
from src.envs.juggling_env import FEEDER_PALM_REPEATABILITY_M, JugglingEnv

SEEDS = range(100, 110)
PAIRS = tuple(combinations(range(3), 2))
PHYSICS_GROUPS = ("mass", "friction", "drives", "fixture", "feeder")


def isolate_physics(env, component):
    disturbance = env.cascade_prior.disturbance
    if component != "fixture":
        disturbance.scatter = lambda _: FEEDER_PALM_REPEATABILITY_M
    reset = disturbance.reset

    def reset_subset(rng, feeder):
        reset(rng, feeder)
        model = env.model
        if component != "mass":
            model.body_mass[disturbance.balls] = disturbance.nominal_mass
            model.body_inertia[disturbance.balls] = disturbance.nominal_inertia
        if component != "friction":
            model.geom_friction[disturbance.contact_geoms, 0] = disturbance.nominal_friction
        if component != "drives":
            model.dof_damping[disturbance.dofs] = disturbance.nominal_damping
            model.actuator_gainprm[disturbance.drives, 0] = disturbance.nominal_gain
        if component != "feeder":
            feeder.acceleration = SideFeeder.acceleration
        mujoco.mj_setConst(model, mujoco.MjData(model))
        mujoco.mj_forward(model, env.data)

    disturbance.reset = reset_subset


def trace(level, seed, component=None, events=False, mode=None):
    options = dict(phase=3, realism_level=level, frame_skip=1, max_episode_steps=5000)
    if mode is not None:
        options["controller_mode"] = mode
    if component:
        options["realism_effects"] = ("physics",)
    with closing(JugglingEnv(**options)) as env:
        if component:
            isolate_physics(env, component)
        env.reset(seed=seed)
        prior = env.cascade_prior
        zero = np.zeros(6)
        minima = [None] * 3
        airborne = [None] * 3
        wrist_ids = np.concatenate([p.motors[-3:] for p in env.kin.palms])
        torque_limit = env.model.actuator_forcerange[wrist_ids, 1]
        wrist_peak = 0.
        wrist_clipped = 0
        joint_margin = np.inf
        release_events = []
        catch_events = []
        physical_separations = {}
        recent_aims = [deque(maxlen=50) for _ in range(2)]
        previous_support = [0, 1, None]
        previous_catch_counts = prior.catches_per_ball.copy()
        previous_slip = np.array([hand.release_correction.copy() for hand in prior.hands])
        previous_owner = [hand.ball for hand in prior.hands]
        slip_peak = [0.,0.]

        if events:
            release = prior._release

            def track_release(side):
                hand = prior.hands[side]
                release_events.append(dict(ball=hand.ball, side=side, confirmation_s=float(env.data.time),
                                           separation_reported_s=float(hand.separated_at)))
                release(side)

            prior._release = track_release

        while True:
            _, _, stop, trunc, info = env.step(zero)
            t = float(env.data.time)
            if t <= 1.5 + 1e-9:
                supported = [side is not None for side in env.ball_support]
                supported[2] |= prior.feeder.supports_ball()
                for k, (a, b) in enumerate(PAIRS):
                    distance = float(np.linalg.norm(env.ball_positions[a] - env.ball_positions[b]))
                    for series in (minima, airborne) if not (supported[a] or supported[b]) else (minima,):
                        if series[k] is None or distance < series[k]["distance_m"]:
                            series[k] = dict(pair=[a,b], distance_m=distance, time_s=t)
            torque = np.abs(env.data.actuator_force[wrist_ids]) / torque_limit
            wrist_peak = max(wrist_peak, float(torque.max()))
            wrist_clipped += int(np.max(torque) >= 1.0 - 1e-8)
            for palm in env.kin.palms:
                positions = env.data.qpos[palm.qpos]
                joint_margin = min(joint_margin, float(np.minimum(positions - palm.limits[:, 0],
                                                                  palm.limits[:, 1] - positions).min()))
            if events:
                for side, hand in enumerate(prior.hands):
                    offset = hand.catch_offset[:2].copy()
                    recent_aims[side].append(offset)
                    current = hand.release_correction.copy()
                    if previous_owner[side] == hand.ball and hand.ball is not None:
                        sample = float(np.linalg.norm((current - previous_slip[side])/env.dt))
                        slip_peak[side] = max(slip_peak[side], sample)
                    elif hand.ball is not None:
                        slip_peak[side] = 0.
                    previous_owner[side] = hand.ball
                    previous_slip[side] = current
                for ball, (last, now) in enumerate(zip(previous_support, env.ball_support, strict=True)):
                    if last is not None and now is None and env.ball_velocities[ball][2] > .85:
                        physical_separations[(ball,last)] = t
                    if now is not None and last is None and t > .15:
                        catch_events.append(dict(ball=ball, side=now, touch_s=t, type="unsecured_touch",
                                                 aim_std_xy_m=np.std(recent_aims[now], axis=0).tolist()))
                    if prior.catches_per_ball[ball] > previous_catch_counts[ball]:
                        side = now if now is not None else next(s for s,h in enumerate(prior.hands) if h.ball == ball)
                        catch_events.append(dict(ball=ball, side=side, capture_s=t, type="cradled"))
                for event in release_events:
                    if "true_separation_s" not in event:
                        key = (event["ball"], event["side"])
                        event["true_separation_s"] = physical_separations.get(key)
                        event["lag_s"] = None if key not in physical_separations else event["confirmation_s"]-physical_separations[key]
                        event["peak_slip_feedback_mps"] = slip_peak[key[1]]
                previous_support = env.ball_support.copy()
                previous_catch_counts = prior.catches_per_ball.copy()
            if stop or trunc:
                break
        contacts = [
            sorted([env.active_ball_geoms[g] for g in c.geom])
            for c in env.data.contact if c.efc_address >= 0 and all(g in env.active_ball_geoms for g in c.geom)
        ]
        return dict(seed=seed, steps=int(np.ceil(info["steps"]/10)), seconds=t,
                    dropped=info["dropped"], collision=bool(info["air_collision_steps"]),
                    safety_stop=bool(info.get("safety_stop", False)),
                    cascade_substeps=info["cascade_steps"], contacts=contacts,
                    minima=minima, airborne_minima=airborne, joint_margin_rad=float(joint_margin),
                    wrist_peak_ratio=wrist_peak, wrist_saturation_substeps=wrist_clipped,
                    releases=release_events, catches=catch_events, ball_catches=prior.catches_per_ball.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/g1_r021_sim2real_hardening/diagnostics.json"))
    args = parser.parse_args()
    results = {}
    for name in ("l1_showcase", "l2_mild", *PHYSICS_GROUPS, "l3_vision_mild"):
        is_piece = name in PHYSICS_GROUPS
        level = "l2_moderate" if is_piece else name
        panel = range(100,105) if name == "l3_vision_mild" else SEEDS
        results[name] = [trace(level, seed, name if is_piece else None, name == "l3_vision_mild") for seed in panel]
        print(name, [(r["seed"],round(r["seconds"],3),r["contacts"]) for r in results[name]], flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
