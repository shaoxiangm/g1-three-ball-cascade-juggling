"""R025 Stage 1 parallel diagnostic and screening on dev seeds."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
import json
import os
from pathlib import Path
import time

import numpy as np

from src.controllers.g1_kinematics import MODEL_PATH
from src.envs.juggling_env import EPISODE_STEPS, JugglingEnv


LEVELS = ("l1_showcase", "l2_mild", "l3_vision_mild", "l3_vision_moderate")
FAST_SEEDS = list(range(30, 40))
FULL_DEV_SEEDS = list(range(20, 50))

BASE_DWELL24 = {
    "use_l1_base": True,
    "aim_lock_window": 0.0,
    "feeder_min_dwell": 0.24,
    "adaptive_opening": True,
}


def build_candidates() -> dict[str, dict]:
    feeder_fix = {
        **BASE_DWELL24,
        "feeder_min_dwell": 0.258,
        "refresh_feeder_arrival": True,
    }
    smooth_ref = {
        **feeder_fix,
        "ref_filter_wn": 28.0,
        "ref_filter_zeta": 1.0,
        "ref_acc_limit": 24.0,
        "wrist_filter_wn": 36.0,
        "wrist_filter_zeta": 1.0,
        "wrist_acc_limit": 65.0,
        "recover_blend_s": 0.055,
    }
    bw_wrist = {
        **smooth_ref,
        "wrist_lead_scale": 0.0,
        "catch_only_wrist_lead": True,
        "catch_vel_filter_tau": 0.010,
    }
    bw_arm = {
        **bw_wrist,
        "arm_lead_scale": 0.25,
        "catch_only_arm_lead": True,
    }
    soft_catch = {
        **bw_wrist,
        "soft_pre_window": 0.080,
        "tactile_compliant_catch": True,
        "compliant_window": 0.055,
        "compliant_kp": 480.0,
        "compliant_kv": 52.0,
        "compliant_rot_kp_scale": 0.45,
        "compliant_rot_kv_scale": 0.75,
    }
    vel_match = {
        **soft_catch,
        "vm_window": 0.075,
        "vm_gain_z": 0.35,
        "vm_gain_xy": 0.25,
        "vm_max_vz": 0.95,
        "vm_sink_extra": 0.018,
    }
    soft_rot = {
        **vel_match,
        "catch_rot_kp_scale": 0.55,
        "catch_rot_kv_scale": 0.65,
        "catch_orientation_relaxation": 0.45,
    }
    soft_deep = {
        **bw_arm,
        "soft_pre_window": 0.085,
        "tactile_compliant_catch": True,
        "compliant_window": 0.065,
        "compliant_kp": 380.0,
        "compliant_kv": 48.0,
        "compliant_rot_kp_scale": 0.35,
        "compliant_rot_kv_scale": 0.65,
        "catch_rot_kp_scale": 0.55,
        "catch_rot_kv_scale": 0.65,
        "catch_orientation_relaxation": 0.40,
        "vm_window": 0.080,
        "vm_gain_z": 0.42,
        "vm_gain_xy": 0.28,
        "vm_max_vz": 1.10,
        "vm_sink_extra": 0.022,
    }
    soft_nolead_off = {
        **smooth_ref,
        "catch_vel_filter_tau": 0.010,
        "soft_pre_window": 0.080,
        "tactile_compliant_catch": True,
        "compliant_window": 0.055,
        "compliant_kp": 480.0,
        "compliant_kv": 52.0,
        "compliant_rot_kp_scale": 0.45,
        "compliant_rot_kv_scale": 0.75,
        "vm_window": 0.075,
        "vm_gain_z": 0.35,
        "vm_gain_xy": 0.25,
        "vm_max_vz": 0.95,
        "vm_sink_extra": 0.018,
    }
    return {
        "r024_dwell24_open": BASE_DWELL24,
        "s1_feeder_fix": feeder_fix,
        "s1_smooth_ref": smooth_ref,
        "s1_bw_wrist": bw_wrist,
        "s1_bw_arm": bw_arm,
        "s1_soft_catch": soft_catch,
        "s1_vel_match": vel_match,
        "s1_soft_rot": soft_rot,
        "s1_soft_deep": soft_deep,
        "s1_soft_keep_lead": soft_nolead_off,
    }


def eval_task(args: tuple[str, dict, str, list[int]]) -> tuple[str, str, dict]:
    name, cfg, level, seeds = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    rows = []
    with closing(
        JugglingEnv(
            phase=3,
            realism_level=level,
            controller_mode="hardened",
            recovery_config=cfg,
        )
    ) as env:
        wrist_ids = np.concatenate([p.motors[-3:] for p in env.kin.palms])
        rating = env.model.actuator_forcerange[wrist_ids, 1]
        zero = np.zeros(env.action_space.shape, dtype=np.float32)
        for seed in seeds:
            env.reset(seed=seed)
            wrist_peak = 0.0
            min_margin = np.inf
            orig_write = env.kin.write_arm_torques

            def audited_write():
                nonlocal wrist_peak, min_margin
                orig_write()
                for palm in env.kin.palms:
                    q = env.data.qpos[palm.qpos]
                    min_margin = min(
                        min_margin,
                        float(np.minimum(q - palm.limits[:, 0], palm.limits[:, 1] - q).min()),
                    )
                ratio = np.abs(env.data.actuator_force[wrist_ids]) / rating
                wrist_peak = max(wrist_peak, float(ratio.max()))

            env.kin.write_arm_torques = audited_write
            try:
                while True:
                    _, _, done, truncated, info = env.step(zero)
                    ratio = np.abs(env.data.actuator_force[wrist_ids]) / rating
                    wrist_peak = max(wrist_peak, float(ratio.max()))
                    for palm in env.kin.palms:
                        q = env.data.qpos[palm.qpos]
                        min_margin = min(
                            min_margin,
                            float(np.minimum(q - palm.limits[:, 0], palm.limits[:, 1] - q).min()),
                        )
                    if done or truncated:
                        break
            finally:
                env.kin.write_arm_torques = orig_write

            steps = int(info["steps"])
            dropped = bool(info["dropped"])
            collisions = int(info["air_collision_steps"])
            cascade = int(info["cascade_steps"])
            rows.append({
                "seed": seed,
                "steps": steps,
                "cascade": cascade,
                "clean_cascade": cascade if collisions == 0 else 0,
                "dropped": dropped,
                "collisions": collisions,
                "catches": int(info["catches"]),
                "wrist_peak": float(wrist_peak),
                "min_margin_rad": float(min_margin),
                "limit_violation": bool(min_margin < -1e-6),
            })

    summary = {
        "n": len(rows),
        "full": sum(1 for r in rows if r["steps"] >= EPISODE_STEPS and not r["dropped"] and r["collisions"] == 0),
        "drops": sum(1 for r in rows if r["dropped"]),
        "collisions": sum(1 for r in rows if r["collisions"] > 0),
        "longest_clean": max(r["clean_cascade"] for r in rows),
        "mean_clean": float(np.mean([r["clean_cascade"] for r in rows])),
        "median_steps": float(np.median([r["steps"] for r in rows])),
        "mean_catches": float(np.mean([r["catches"] for r in rows])),
        "wrist_peak": float(max(r["wrist_peak"] for r in rows)),
        "mean_wrist_peak": float(np.mean([r["wrist_peak"] for r in rows])),
        "limit_violations": sum(1 for r in rows if r["limit_violation"]),
        "min_margin_rad": float(min(r["min_margin_rad"] for r in rows)),
    }
    return name, level, {"summary": summary, "episodes": rows}


def run_batch(candidates: dict[str, dict], levels: tuple[str, ...], seeds: list[int], max_workers: int = 8) -> dict:
    tasks = [(name, cfg, lvl, seeds) for name, cfg in candidates.items() for lvl in levels]
    results: dict[str, dict] = {name: {} for name in candidates}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(eval_task, t) for t in tasks]
        for fut in as_completed(futs):
            name, lvl, res = fut.result()
            results[name][lvl] = res
            s = res["summary"]
            print(
                f"[{time.perf_counter()-t0:5.1f}s] {name:18s} {lvl:18s} "
                f"full={s['full']:2d}/{s['n']} clean={s['longest_clean']:3d}/{s['mean_clean']:5.1f} "
                f"med={s['median_steps']:5.1f} coll={s['collisions']:2d} viol={s['limit_violations']:2d} "
                f"wf={s['wrist_peak']:.3f}({s['mean_wrist_peak']:.3f})",
                flush=True,
            )
    return results


def main():
    out_dir = Path("results/g1_r025_compliant_event_learning")
    out_dir.mkdir(parents=True, exist_ok=True)
    candidates = build_candidates()
    print("=== Stage 1A Fast Screening (seeds 30-39, 10 seeds) ===", flush=True)
    res_fast = run_batch(candidates, LEVELS, FAST_SEEDS, max_workers=8)
    (out_dir / "stage1_fast_30_39.json").write_text(
        json.dumps({"seeds": FAST_SEEDS, "candidates": candidates, "results": res_fast}, indent=2),
        encoding="utf-8",
    )

    # Filter L1-passing candidates and score on disturbed levels
    l1_pass = [
        name for name, lvl_map in res_fast.items()
        if lvl_map["l1_showcase"]["summary"]["full"] == len(FAST_SEEDS)
        and lvl_map["l1_showcase"]["summary"]["limit_violations"] == 0
    ]
    print("\nL1-passing candidates:", l1_pass, flush=True)

    def score_name(lvl_map: dict) -> tuple:
        d_lvls = ("l2_mild", "l3_vision_mild", "l3_vision_moderate")
        full = sum(lvl_map[l]["summary"]["full"] for l in d_lvls)
        mean_clean = sum(lvl_map[l]["summary"]["mean_clean"] for l in d_lvls)
        med = sum(lvl_map[l]["summary"]["median_steps"] for l in d_lvls)
        coll = sum(lvl_map[l]["summary"]["collisions"] for l in d_lvls)
        viol = sum(lvl_map[l]["summary"]["limit_violations"] for l in d_lvls)
        wf = max(lvl_map[l]["summary"]["wrist_peak"] for l in ("l2_mild", "l3_vision_mild"))
        return (full, round(mean_clean, 2), -coll, -viol, round(med, 2), -wf)

    ranked = sorted(l1_pass, key=lambda n: score_name(res_fast[n]), reverse=True)
    print("\nRanked L1-passing Stage 1A candidates:")
    for n in ranked:
        print(" ", n, score_name(res_fast[n]))

    # Promote top 3 L1-passing + baseline to full 30 dev seeds (20-49)
    promoted = ["r024_dwell24_open"] + [n for n in ranked if n != "r024_dwell24_open"][:3]
    print("\n=== Stage 1B Full 30-Seed Dev Confirmation (seeds 20-49) ===", promoted, flush=True)
    res_30 = run_batch({n: candidates[n] for n in promoted}, LEVELS, FULL_DEV_SEEDS, max_workers=8)
    (out_dir / "stage1_dev30_20_49.json").write_text(
        json.dumps({"seeds": FULL_DEV_SEEDS, "candidates": {n: candidates[n] for n in promoted}, "results": res_30}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
