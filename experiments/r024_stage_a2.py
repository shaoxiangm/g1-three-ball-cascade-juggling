"""R024 Stage A-2: Catch-only wrist lead attenuation + smooth filtering + dwell24_open on dev seeds 30-39."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import json
import os
from pathlib import Path

from experiments.r024_stage_a_parallel import EVAL_LEVELS, score_candidate
from experiments.r024_track1_diagnose import DEV_SEEDS, run_episode_audited, summarize_audited
from src.envs.juggling_env import JugglingEnv

BASE = {
    "use_l1_base": True,
    "aim_lock_window": 0.0,
    "feeder_min_dwell": 0.24,
    "adaptive_opening": True,
}

CANDIDATES: dict[str, dict] = {
    "dwell24_open": dict(BASE),
    "catch_wrist_lead": {
        **BASE,
        "wrist_lead_scale": 0.25,
        "catch_only_wrist_lead": True,
    },
    "catch_wrist_lead_smooth": {
        **BASE,
        "wrist_lead_scale": 0.25,
        "catch_only_wrist_lead": True,
        "ref_filter_wn": 62.0,
        "wrist_filter_wn": 48.0,
    },
    "catch_wrist_lead_relax": {
        **BASE,
        "wrist_lead_scale": 0.25,
        "catch_only_wrist_lead": True,
        "catch_orientation_relaxation": 0.50,
    },
    "catch_wrist_lead_compliant": {
        **BASE,
        "wrist_lead_scale": 0.25,
        "catch_only_wrist_lead": True,
        "tactile_compliant_catch": True,
        "compliant_kp": 850.0,
        "compliant_kv": 58.0,
        "compliant_window": 0.030,
    },
    "catch_wrist_lead_adapt": {
        **BASE,
        "wrist_lead_scale": 0.25,
        "catch_only_wrist_lead": True,
        "late_adapt_tgo": 0.12,
        "adapt_deadzone_m": 0.012,
        "adaptation_gain": 0.35,
    },
    "catch_wrist_lead_adapt_relax": {
        **BASE,
        "wrist_lead_scale": 0.25,
        "catch_only_wrist_lead": True,
        "catch_orientation_relaxation": 0.50,
        "late_adapt_tgo": 0.12,
        "adapt_deadzone_m": 0.012,
        "adaptation_gain": 0.35,
    },
}


def eval_job(job: tuple[str, str]):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    name, level = job
    cfg = CANDIDATES[name]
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


def main():
    all_levels = ("l1_showcase",) + EVAL_LEVELS
    jobs = [(name, level) for name in CANDIDATES for level in all_levels]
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

    eligible = []
    for name in CANDIDATES:
        l1 = by_name[name]["l1_showcase"]["summary"]
        if l1["full"] == 10 and l1["drops"] == 0 and l1["collisions"] == 0:
            eligible.append((score_candidate(by_name[name]), name))
        else:
            print(f"REJECTED {name}: degraded L1 ({l1})", flush=True)

    eligible.sort(reverse=True)
    print("\n=== Stage A-2 Eligible Ranking ===", flush=True)
    for rank, (sc, name) in enumerate(eligible, 1):
        print(f"{rank}. {name:28s} score={sc}", flush=True)

    best_name = eligible[0][1]
    best_cfg = CANDIDATES[best_name]
    out_dir = Path("results/g1_r024_parallel_rl_recovery")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage_a2_results.json").write_text(
        json.dumps({"results": by_name, "eligible": [{"name": n, "score": list(sc)} for sc, n in eligible]}, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "selected_base_config.json").write_text(
        json.dumps({"name": best_name, "config": best_cfg}, indent=2) + "\n", encoding="utf-8"
    )
    print(f"AUTO-GATED Stage A-2 Best: {best_name}", flush=True)


if __name__ == "__main__":
    main()
