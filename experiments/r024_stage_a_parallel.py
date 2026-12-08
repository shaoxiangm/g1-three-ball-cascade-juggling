"""R024 Stage A: Parallel Track 1 + Track 2 evaluation & auto-gate on dev seeds 30-39."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import json
import os
from pathlib import Path

import numpy as np

from experiments.r024_track1_diagnose import DEV_SEEDS, run_episode_audited, summarize_audited
from src.envs.juggling_env import JugglingEnv

CANDIDATES: dict[str, dict] = {
    "r023_default": {},
    "l1_base_raw": {"use_l1_base": True},
    # Track 1: smoothing, wrist differential attenuation, tactile compliant catch, aim lock tuning
    "t1_smooth_ref_wrist": {
        "use_l1_base": True,
        "ref_filter_wn": 42.0,
        "wrist_filter_wn": 32.0,
    },
    "t1_smooth_wrist_lead": {
        "use_l1_base": True,
        "ref_filter_wn": 42.0,
        "wrist_filter_wn": 32.0,
        "wrist_lead_scale": 0.25,
        "wrist_kv_extra": 8.0,
    },
    "t1_smooth_compliant": {
        "use_l1_base": True,
        "ref_filter_wn": 42.0,
        "wrist_filter_wn": 32.0,
        "wrist_lead_scale": 0.25,
        "wrist_kv_extra": 8.0,
        "tactile_compliant_catch": True,
        "compliant_kp": 550.0,
        "compliant_kv": 52.0,
        "compliant_window": 0.045,
    },
    "t1_smooth_compliant_nolock": {
        "use_l1_base": True,
        "ref_filter_wn": 42.0,
        "wrist_filter_wn": 32.0,
        "wrist_lead_scale": 0.25,
        "wrist_kv_extra": 8.0,
        "tactile_compliant_catch": True,
        "compliant_kp": 550.0,
        "compliant_kv": 52.0,
        "compliant_window": 0.045,
        "aim_lock_window": 0.0,
    },
    "t1_smooth_compliant_shortlock": {
        "use_l1_base": True,
        "ref_filter_wn": 42.0,
        "wrist_filter_wn": 32.0,
        "wrist_lead_scale": 0.25,
        "wrist_kv_extra": 8.0,
        "tactile_compliant_catch": True,
        "compliant_kp": 550.0,
        "compliant_kv": 52.0,
        "compliant_window": 0.045,
        "aim_lock_window": 0.024,
        "catch_orientation_relaxation": 0.45,
    },
    "t1_soft_lead_all": {
        "use_l1_base": True,
        "ref_filter_wn": 38.0,
        "wrist_filter_wn": 28.0,
        "lead_scale": 0.80,
        "wrist_lead_scale": 0.15,
        "wrist_kv_extra": 10.0,
        "tactile_compliant_catch": True,
        "compliant_kp": 600.0,
        "compliant_kv": 55.0,
        "compliant_window": 0.045,
        "aim_lock_window": 0.024,
    },
    # Track 2: late-stage cross-beat adaptation + filtered throw velocity tracking + adaptive timing
    "t2_late_adapt_vel": {
        "use_l1_base": True,
        "late_adapt_tgo": 0.12,
        "adapt_deadzone_m": 0.010,
        "adaptation_gain": 0.35,
        "throw_vel_gain": 8.0,
        "throw_speed_filter_tau": 0.008,
    },
    "t2_late_adapt_timing": {
        "use_l1_base": True,
        "late_adapt_tgo": 0.12,
        "adapt_deadzone_m": 0.010,
        "adaptation_gain": 0.35,
        "throw_vel_gain": 8.0,
        "throw_speed_filter_tau": 0.008,
        "adaptive_timing": True,
    },
    "t2_late_adapt_strong": {
        "use_l1_base": True,
        "late_adapt_tgo": 0.12,
        "adapt_deadzone_m": 0.008,
        "adaptation_gain": 0.45,
        "throw_vel_gain": 12.0,
        "throw_speed_filter_tau": 0.008,
        "adaptive_timing": True,
    },
    # Orthogonal synthesis candidates
    "t12_synth_timing": {
        "use_l1_base": True,
        "ref_filter_wn": 42.0,
        "wrist_filter_wn": 32.0,
        "wrist_lead_scale": 0.25,
        "wrist_kv_extra": 8.0,
        "tactile_compliant_catch": True,
        "compliant_kp": 550.0,
        "compliant_kv": 52.0,
        "compliant_window": 0.045,
        "aim_lock_window": 0.024,
        "catch_orientation_relaxation": 0.45,
        "late_adapt_tgo": 0.12,
        "adapt_deadzone_m": 0.010,
        "adaptation_gain": 0.35,
        "throw_vel_gain": 8.0,
        "throw_speed_filter_tau": 0.008,
        "adaptive_timing": True,
    },
    "t12_synth_nolock": {
        "use_l1_base": True,
        "ref_filter_wn": 42.0,
        "wrist_filter_wn": 32.0,
        "wrist_lead_scale": 0.25,
        "wrist_kv_extra": 8.0,
        "tactile_compliant_catch": True,
        "compliant_kp": 550.0,
        "compliant_kv": 52.0,
        "compliant_window": 0.045,
        "aim_lock_window": 0.0,
        "late_adapt_tgo": 0.12,
        "adapt_deadzone_m": 0.010,
        "adaptation_gain": 0.35,
        "throw_vel_gain": 8.0,
        "throw_speed_filter_tau": 0.008,
        "adaptive_timing": False,
    },
}

EVAL_LEVELS = ("l3_vision_mild", "l2_mild", "l3_vision_moderate")


def eval_job(job: tuple[str, str]):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    name, level = job
    cfg = CANDIDATES[name] or None
    with closing(
        JugglingEnv(
            phase=3,
            realism_level=level,
            controller_mode="hardened",
            recovery_config=cfg,
            frame_skip=1,
            max_episode_steps=5000,
        )
    ) as env:
        rows = [run_episode_audited(env, s) for s in DEV_SEEDS]
    return name, level, {"summary": summarize_audited(rows), "episodes": rows}


def score_candidate(per_level: dict[str, dict]) -> tuple:
    """Rank candidates across l3_vision_mild, l2_mild, l3_vision_moderate."""
    l3m = per_level["l3_vision_mild"]["summary"]
    l2m = per_level["l2_mild"]["summary"]
    l3mod = per_level["l3_vision_moderate"]["summary"]
    total_full = l3m["full"] + l2m["full"] + l3mod["full"]
    total_clean = l3m["mean_clean"] + l2m["mean_clean"] + l3mod["mean_clean"]
    total_med = l3m["median_steps"] + l2m["median_steps"] + l3mod["median_steps"]
    total_catches = l3m["mean_catches"] + l2m["mean_catches"] + l3mod["mean_catches"]
    max_wrist = max(l3m["wrist_peak"], l2m["wrist_peak"], l3mod["wrist_peak"])
    total_viol = l3m["limit_violations"] + l2m["limit_violations"] + l3mod["limit_violations"]
    return (
        total_full,
        round(total_clean, 2),
        round(total_catches, 2),
        round(total_med, 2),
        -total_viol,
        -round(max_wrist, 4),
    )


def main():
    jobs = [(name, level) for name in CANDIDATES for level in EVAL_LEVELS]
    by_name: dict[str, dict] = {name: {} for name in CANDIDATES}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for name, level, res in pool.map(eval_job, jobs):
            by_name[name][level] = res
            s = res["summary"]
            print(
                f"[{name:28s} | {level:18s}] full={s['full']:2d}/10 "
                f"clean={s['longest_clean']:3d}/{s['mean_clean']:5.1f} med={s['median_steps']:5.1f} "
                f"catches={s['mean_catches']:4.1f} wrist={s['wrist_peak']:5.1%} viol={s['limit_violations']}",
                flush=True,
            )

    ranked = sorted(
        ((score_candidate(by_name[name]), name) for name in CANDIDATES),
        reverse=True,
    )
    print("\n=== Stage A Dev-Seed Ranking ===", flush=True)
    for rank, (sc, name) in enumerate(ranked, 1):
        print(f"{rank:2d}. {name:28s} score={sc}", flush=True)

    best_name = ranked[0][1]
    best_cfg = CANDIDATES[best_name]
    # Also verify L1 hardened remains 10/10 with best_cfg
    with closing(
        JugglingEnv(
            phase=3,
            realism_level="l1_showcase",
            controller_mode="hardened",
            recovery_config=best_cfg or None,
            frame_skip=1,
            max_episode_steps=5000,
        )
    ) as env:
        l1_rows = [run_episode_audited(env, s) for s in DEV_SEEDS]
    l1_sum = summarize_audited(l1_rows)
    print(f"\nL1 hardened check with [{best_name}]: {l1_sum}", flush=True)
    if l1_sum["full"] < 10 or l1_sum["drops"] > 0 or l1_sum["collisions"] > 0:
        print("WARNING: best candidate degraded L1 hardened! Falling back to l1_base_raw.", flush=True)
        best_name = "l1_base_raw"
        best_cfg = CANDIDATES[best_name]

    out_dir = Path("results/g1_r024_parallel_rl_recovery")
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "dev_seeds": DEV_SEEDS,
        "candidates": CANDIDATES,
        "results": by_name,
        "ranking": [{"name": n, "score": list(sc)} for sc, n in ranked],
        "selected_name": best_name,
        "selected_config": best_cfg,
        "selected_l1_dev_check": l1_sum,
    }
    (out_dir / "stage_a_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (out_dir / "selected_base_config.json").write_text(
        json.dumps({"name": best_name, "config": best_cfg}, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Selected base saved: {best_name}", flush=True)


if __name__ == "__main__":
    main()
