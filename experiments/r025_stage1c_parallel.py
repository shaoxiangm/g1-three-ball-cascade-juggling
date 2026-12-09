"""R025 Stage 1C: L1-preserving wrist/XY bandwidth smoothing + anisotropic Z-compliance + velocity matching."""

import json
from pathlib import Path

from experiments.r025_stage1_parallel import (
    BASE_DWELL24,
    FAST_SEEDS,
    FULL_DEV_SEEDS,
    LEVELS,
    run_batch,
)


def build_stage1c_candidates() -> dict[str, dict]:
    base = {
        **BASE_DWELL24,
        "refresh_feeder_arrival": True,
        "recover_blend_s": 0.045,
    }
    w_catch_only = {
        **base,
        "wrist_filter_wn": 42.0,
        "wrist_filter_zeta": 1.0,
        "wrist_acc_limit": 60.0,
        "wrist_filter_catch_only": True,
    }
    xy_smooth_80 = {
        **w_catch_only,
        "ref_filter_wn": 80.0,
        "ref_filter_zeta": 1.0,
        "ref_acc_limit": 35.0,
        "ref_xy_only": True,
    }
    xy_smooth_55 = {
        **w_catch_only,
        "ref_filter_wn": 55.0,
        "ref_filter_zeta": 1.0,
        "ref_acc_limit": 28.0,
        "ref_xy_only": True,
        "recover_blend_s": 0.065,
    }
    xy_smooth_42 = {
        **w_catch_only,
        "ref_filter_wn": 42.0,
        "ref_filter_zeta": 1.0,
        "ref_acc_limit": 24.0,
        "ref_xy_only": True,
        "recover_blend_s": 0.075,
        "wrist_filter_wn": 36.0,
        "wrist_acc_limit": 50.0,
    }
    soft_z = {
        **xy_smooth_55,
        "soft_pre_window": 0.045,
        "tactile_compliant_catch": True,
        "compliant_window": 0.035,
        "compliant_kp": 1550.0,
        "compliant_kv": 70.0,
        "compliant_kp_z": 780.0,
        "compliant_kv_z": 76.0,
        "compliant_rot_kp_scale": 0.70,
        "compliant_rot_kv_scale": 0.90,
    }
    soft_z_vm = {
        **soft_z,
        "vm_window": 0.055,
        "vm_gain_z": 0.25,
        "vm_gain_xy": 0.0,
        "vm_max_vz": 0.85,
        "vm_sink_extra": 0.010,
    }
    soft_z_deep = {
        **xy_smooth_42,
        "soft_pre_window": 0.055,
        "tactile_compliant_catch": True,
        "compliant_window": 0.040,
        "compliant_kp": 1550.0,
        "compliant_kv": 70.0,
        "compliant_kp_z": 620.0,
        "compliant_kv_z": 78.0,
        "compliant_rot_kp_scale": 0.60,
        "compliant_rot_kv_scale": 0.85,
        "vm_window": 0.060,
        "vm_gain_z": 0.30,
        "vm_gain_xy": 0.0,
        "vm_max_vz": 0.95,
        "vm_sink_extra": 0.012,
    }
    lead75_soft = {
        **soft_z_vm,
        "wrist_lead_scale": 0.75,
        "catch_only_wrist_lead": True,
    }
    lead55_soft = {
        **soft_z_deep,
        "wrist_lead_scale": 0.55,
        "catch_only_wrist_lead": True,
    }
    return {
        "rec_blend45": base,
        "w_catch_only": w_catch_only,
        "xy_smooth_80": xy_smooth_80,
        "xy_smooth_55": xy_smooth_55,
        "xy_smooth_42": xy_smooth_42,
        "soft_z": soft_z,
        "soft_z_vm": soft_z_vm,
        "soft_z_deep": soft_z_deep,
        "lead75_soft": lead75_soft,
        "lead55_soft": lead55_soft,
    }


def main():
    out_dir = Path("results/g1_r025_compliant_event_learning")
    candidates = build_stage1c_candidates()
    print("=== Stage 1C Fast Screening (seeds 30-39) ===", flush=True)
    res_fast = run_batch(candidates, LEVELS, FAST_SEEDS, max_workers=8)
    (out_dir / "stage1c_fast_30_39.json").write_text(
        json.dumps({"seeds": FAST_SEEDS, "candidates": candidates, "results": res_fast}, indent=2),
        encoding="utf-8",
    )

    l1_pass = [
        name for name, lvl_map in res_fast.items()
        if lvl_map["l1_showcase"]["summary"]["full"] == len(FAST_SEEDS)
        and lvl_map["l1_showcase"]["summary"]["limit_violations"] == 0
    ]
    print("\nL1-passing Stage 1C candidates:", l1_pass, flush=True)

    def score(lvl_map: dict) -> tuple:
        d_lvls = ("l2_mild", "l3_vision_mild", "l3_vision_moderate")
        full = sum(lvl_map[l]["summary"]["full"] for l in d_lvls)
        mean_clean = sum(lvl_map[l]["summary"]["mean_clean"] for l in d_lvls)
        med = sum(lvl_map[l]["summary"]["median_steps"] for l in d_lvls)
        coll = sum(lvl_map[l]["summary"]["collisions"] for l in d_lvls)
        viol = sum(lvl_map[l]["summary"]["limit_violations"] for l in d_lvls)
        wf = max(lvl_map[l]["summary"]["wrist_peak"] for l in ("l2_mild", "l3_vision_mild"))
        # Prefer low wrist peak <= 0.82 along with full / mean_clean
        wf_ok = 1 if wf <= 0.82 else 0
        return (full, round(mean_clean, 2), wf_ok, -viol, -coll, round(med, 2), -wf)

    ranked = sorted(l1_pass, key=lambda n: score(res_fast[n]), reverse=True)
    print("\nRanked L1-passing candidates:")
    for n in ranked:
        print(" ", n, score(res_fast[n]))

    if ranked:
        promoted = ranked[:4]
        print("\n=== Stage 1C Full 30-Seed Dev Confirmation (seeds 20-49) ===", promoted, flush=True)
        res_30 = run_batch({n: candidates[n] for n in promoted}, LEVELS, FULL_DEV_SEEDS, max_workers=8)
        (out_dir / "stage1c_dev30_20_49.json").write_text(
            json.dumps({"seeds": FULL_DEV_SEEDS, "candidates": {n: candidates[n] for n in promoted}, "results": res_30}, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
