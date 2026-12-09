"""R025 Stage 2 Track A: Regularized Memory / Damped RLS per-throw adaptation on 10 -> 30 dev seeds."""

import json
from pathlib import Path

from experiments.r025_stage1_parallel import (
    BASE_DWELL24,
    FAST_SEEDS,
    FULL_DEV_SEEDS,
    LEVELS,
    run_batch,
)


def build_track_a_candidates() -> dict[str, dict]:
    rec95 = {
        **BASE_DWELL24,
        "refresh_feeder_arrival": True,
        "recover_blend_s": 0.095,
        "catch_orientation_relaxation": 0.80,
        "wrist_filter_wn": 42.0,
        "wrist_filter_zeta": 1.0,
        "wrist_acc_limit": 60.0,
        "wrist_filter_catch_only": True,
        "ref_filter_wn": 42.0,
        "ref_filter_zeta": 1.0,
        "ref_acc_limit": 24.0,
        "ref_xy_only": True,
        "ref_recover_only": True,
    }
    w_base = {
        **BASE_DWELL24,
        "refresh_feeder_arrival": True,
        "recover_blend_s": 0.045,
        "wrist_filter_wn": 42.0,
        "wrist_filter_zeta": 1.0,
        "wrist_acc_limit": 60.0,
        "wrist_filter_catch_only": True,
    }

    rls_xy_only = {
        **rec95,
        "adapt_rls": True,
        "adapt_lr_xy": 0.65,
        "adapt_lr_z": 0.0,
        "adapt_lr_dt": 0.0,
        "adapt_gamma": 0.70,
        "adapt_reg": 0.40,
        "adapt_shrink": 0.04,
        "adapt_rls_deadzone_m": 0.012,
        "adapt_t_low": 0.04,
        "adapt_t_high": 0.14,
        "adapt_load_refresh": True,
    }
    rls_xyz = {
        **rls_xy_only,
        "adapt_lr_z": 0.35,
    }
    rls_xyzt = {
        **rls_xyz,
        "adapt_lr_dt": 0.25,
    }
    rls_fast = {
        **rls_xyzt,
        "adapt_lr_xy": 0.85,
        "adapt_lr_z": 0.45,
        "adapt_gamma": 0.60,
        "adapt_reg": 0.25,
        "adapt_shrink": 0.03,
        "adapt_rls_deadzone_m": 0.010,
    }
    rls_gentle = {
        **rls_xyzt,
        "adapt_lr_xy": 0.45,
        "adapt_lr_z": 0.25,
        "adapt_lr_dt": 0.15,
        "adapt_gamma": 0.75,
        "adapt_reg": 0.55,
        "adapt_shrink": 0.06,
        "adapt_rls_deadzone_m": 0.016,
    }
    rls_wbase_xyz = {
        **w_base,
        "adapt_rls": True,
        "adapt_lr_xy": 0.65,
        "adapt_lr_z": 0.35,
        "adapt_lr_dt": 0.0,
        "adapt_gamma": 0.70,
        "adapt_reg": 0.40,
        "adapt_shrink": 0.04,
        "adapt_rls_deadzone_m": 0.012,
        "adapt_t_low": 0.04,
        "adapt_t_high": 0.14,
        "adapt_load_refresh": True,
    }
    rls_wbase_xyzt = {
        **rls_wbase_xyz,
        "adapt_lr_dt": 0.25,
    }
    return {
        "rec95_no_adapt": rec95,
        "rls_xy_only": rls_xy_only,
        "rls_xyz": rls_xyz,
        "rls_xyzt": rls_xyzt,
        "rls_fast": rls_fast,
        "rls_gentle": rls_gentle,
        "rls_wbase_xyz": rls_wbase_xyz,
        "rls_wbase_xyzt": rls_wbase_xyzt,
    }


def score_30(lvl_map: dict) -> tuple:
    d_lvls = ("l2_mild", "l3_vision_mild", "l3_vision_moderate")
    full = sum(lvl_map[l]["summary"]["full"] for l in d_lvls)
    mean_clean = sum(lvl_map[l]["summary"]["mean_clean"] for l in d_lvls)
    med = sum(lvl_map[l]["summary"]["median_steps"] for l in d_lvls)
    coll = sum(lvl_map[l]["summary"]["collisions"] for l in d_lvls)
    viol = sum(lvl_map[l]["summary"]["limit_violations"] for l in d_lvls)
    wf_mean = sum(lvl_map[l]["summary"]["mean_wrist_peak"] for l in ("l2_mild", "l3_vision_mild"))
    return (full, round(mean_clean, 2), -coll, -viol, round(med, 2), -round(wf_mean, 3))


def main():
    out_dir = Path("results/g1_r025_compliant_event_learning")
    candidates = build_track_a_candidates()
    print("=== Stage 2 Track A Fast Screening (seeds 30-39) ===", flush=True)
    res_fast = run_batch(candidates, LEVELS, FAST_SEEDS, max_workers=8)
    (out_dir / "track_a_fast_30_39.json").write_text(
        json.dumps({"seeds": FAST_SEEDS, "candidates": candidates, "results": res_fast}, indent=2),
        encoding="utf-8",
    )

    l1_pass = [
        name for name, lvl_map in res_fast.items()
        if lvl_map["l1_showcase"]["summary"]["full"] == len(FAST_SEEDS)
        and lvl_map["l1_showcase"]["summary"]["limit_violations"] == 0
    ]
    print("\nL1-passing Track A candidates:", l1_pass, flush=True)
    ranked = sorted(l1_pass, key=lambda n: score_30(res_fast[n]), reverse=True)
    for n in ranked:
        print(" ", n, score_30(res_fast[n]))

    promoted = ["rec95_no_adapt"] + [n for n in ranked if n != "rec95_no_adapt"][:4]
    print("\n=== Stage 2 Track A 30-Seed Confirmation (seeds 20-49) ===", promoted, flush=True)
    res_30 = run_batch({n: candidates[n] for n in promoted}, LEVELS, FULL_DEV_SEEDS, max_workers=8)
    (out_dir / "track_a_dev30_20_49.json").write_text(
        json.dumps({"seeds": FULL_DEV_SEEDS, "candidates": {n: candidates[n] for n in promoted}, "results": res_30}, indent=2),
        encoding="utf-8",
    )
    l1_30 = [
        n for n in promoted
        if res_30[n]["l1_showcase"]["summary"]["full"] == len(FULL_DEV_SEEDS)
        and res_30[n]["l1_showcase"]["summary"]["limit_violations"] == 0
    ]
    best = max(l1_30, key=lambda n: score_30(res_30[n]))
    print(f"\nBEST TRACK A (30 seeds): {best} -> {score_30(res_30[best])}", flush=True)
    (out_dir / "selected_track_a.json").write_text(
        json.dumps({"name": best, "config": candidates[best], "dev30_summary": {k: v["summary"] for k, v in res_30[best].items()}}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
