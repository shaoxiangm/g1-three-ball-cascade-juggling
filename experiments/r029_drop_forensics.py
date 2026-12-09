"""Step 1 (R029): Quantify drop mechanisms of R028 Final (DC+ModB) and R028 DC Only on dev seeds 30-39."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
import json
import os
from pathlib import Path

import numpy as np

from experiments.r026_common import FAST_SEEDS
from src.envs.juggling_env import JugglingEnv


OUT_DIR = Path("results/g1_r029_edge_recenter_sweetspot")
LEVELS = ("l2_mild", "l3_vision_mild", "l3_vision_moderate")


def eval_drop_forensics(args: tuple[str, dict, str]) -> tuple[str, str, list[dict]]:
    label, cfg, level = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    episodes = []
    with closing(JugglingEnv(phase=3, realism_level=level, controller_mode="hardened", recovery_config=cfg)) as env:
        cp = env.cascade_prior
        wrist_ids = np.concatenate([p.motors[-3:] for p in env.kin.palms])
        rating = env.model.actuator_forcerange[wrist_ids, 1]
        zero = np.zeros(env.action_space.shape, dtype=np.float32)

        for seed in FAST_SEEDS:
            env.reset(seed=seed)
            last_catches: dict[int, dict] = {}
            throw_log: list[dict] = []
            max_wf = 0.0
            min_margin = float("inf")
            orig_scoop = cp._begin_scoop
            orig_rel = cp._release
            orig_write = env.kin.write_arm_torques

            def hooked_scoop(side, ball, release, flight):
                pos = env.data.site_xpos[cp.hands[side].palm.site].copy()
                nom = cp.pattern.catch[side].copy()
                off = float(np.linalg.norm(pos[:2] - nom[:2]))
                orig_scoop(side, ball, release, flight)
                last_catches[ball] = {
                    "side": side,
                    "t_catch": float(cp.data.time),
                    "catch_off_mm": off * 1000.0,
                    "catch_dx_mm": float((pos[0] - nom[0]) * 1000.0),
                    "catch_dy_mm": float((pos[1] - nom[1]) * 1000.0),
                    "from_feeder": bool(flight.from_feeder) if flight is not None else False,
                }

            def hooked_rel(side):
                h = cp.hands[side]
                b = h.ball
                v_des = h.desired_velocity.copy()
                orig_rel(side)
                vt = env.data.joint(f"ball_{b}_free").qvel[:3].copy()
                dv = vt - v_des
                lc = last_catches.get(b, {})
                throw_log.append({
                    "ball": b,
                    "side": side,
                    "t_rel": float(cp.data.time),
                    "dv_z": float(dv[2]),
                    "dv_norm": float(np.linalg.norm(dv)),
                    "catch_off_mm": lc.get("catch_off_mm", 0.0),
                })

            def hooked_write():
                nonlocal max_wf, min_margin
                orig_write()
                r = np.abs(env.data.actuator_force[wrist_ids]) / rating
                max_wf = max(max_wf, float(r.max()))
                for palm in env.kin.palms:
                    q = env.data.qpos[palm.qpos]
                    min_margin = min(min_margin, float(np.minimum(q - palm.limits[:, 0], palm.limits[:, 1] - q).min()))

            cp._begin_scoop = hooked_scoop
            cp._release = hooked_rel
            env.kin.write_arm_torques = hooked_write
            try:
                while True:
                    _, _, d, tr, info = env.step(zero)
                    if d or tr:
                        break
            finally:
                cp._begin_scoop = orig_scoop
                cp._release = orig_rel
                env.kin.write_arm_torques = orig_write

            dropped = bool(info["dropped"])
            coll = int(info["air_collision_steps"]) > 0
            steps = int(info["steps"])
            category = "ok"
            if coll:
                category = "collision"
            elif dropped:
                # Find dropped ball position & most recent throw of that ball or missed incoming catch
                dropped_balls = sorted(cp.dropped)
                db = dropped_balls[0] if dropped_balls else -1
                last_th = [t for t in throw_log if t["ball"] == db]
                fl = cp.flights.get(db)
                if fl is not None:
                    # Dropped while in flight to receiver -> check if missed catch (lag/limit) vs bad throw
                    recv_side = fl.receiver
                    palm_p = env.data.site_xpos[cp.hands[recv_side].palm.site]
                    b_p = env.data.joint(f"ball_{db}_free").qpos[:3]
                    horiz_miss = float(np.linalg.norm(b_p[:2] - palm_p[:2])) * 1000.0
                else:
                    horiz_miss = 0.0
                lt = last_th[-1] if last_th else None
                # Classify drop into 3 R029 buckets
                if lt is not None and (lt["catch_off_mm"] > 25.0 or max_wf >= 0.85 or min_margin < 0.0 or lt["dv_norm"] > 0.55):
                    category = "edge_pullback_or_limit_spike"
                elif lt is not None and (lt["dv_z"] < -0.25 or horiz_miss < 65.0):
                    category = "finger_scrape_or_short_vz"
                else:
                    category = "catch_lag_or_truncation"
            episodes.append({
                "seed": seed,
                "steps": steps,
                "dropped": dropped,
                "collision": coll,
                "category": category,
                "wrist_peak": round(max_wf, 4),
                "min_margin_rad": round(min_margin, 4),
                "last_throw": throw_log[-1] if throw_log else None,
            })
    return label, level, episodes


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r028_dir = Path("results/g1_r028_deep_cradle_mod_filter")
    variants = {
        "R028 DC Only": json.loads((r028_dir / "selected_r028_deep_cradle.json").read_text(encoding="utf-8"))["config"],
        "R028 Final (DC+ModB)": json.loads((r028_dir / "selected_r028_final.json").read_text(encoding="utf-8"))["config"],
    }
    tasks = [(label, cfg, lvl) for label, cfg in variants.items() for lvl in LEVELS]
    res: dict[str, dict] = {label: {} for label in variants}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for fut in as_completed([pool.submit(eval_drop_forensics, t) for t in tasks]):
            label, lvl, eps = fut.result()
            res[label][lvl] = eps

    lines = [
        "# R029 Step 1: R028 Drop Forensics (Dev Seeds 30-39)",
        "",
        "| Variant | Level | Full | Coll | Total Drops | 1. Edge Pullback / Limit Spike | 2. Finger Scrape / Short vz | 3. Catch Lag / Truncation |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label in variants:
        for lvl in LEVELS:
            eps = res[label][lvl]
            full = sum(1 for e in eps if e["category"] == "ok" and e["steps"] >= 500)
            coll = sum(1 for e in eps if e["collision"])
            drops = [e for e in eps if e["dropped"] and not e["collision"]]
            c1 = sum(1 for e in drops if e["category"] == "edge_pullback_or_limit_spike")
            c2 = sum(1 for e in drops if e["category"] == "finger_scrape_or_short_vz")
            c3 = sum(1 for e in drops if e["category"] == "catch_lag_or_truncation")
            lines.append(f"| {label} | {lvl} | {full}/10 | {coll} | {len(drops)} | {c1} | {c2} | {c3} |")

    (OUT_DIR / "forensics_r028_drops.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT_DIR / "forensics_r028_drops.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
