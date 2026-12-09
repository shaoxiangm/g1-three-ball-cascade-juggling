"""R025 Stage 1B clean orthogonal ablation on seeds 30-39 and 30-seed 20-49."""

import json
from pathlib import Path

from experiments.r025_stage1_parallel import (
    BASE_DWELL24,
    FAST_SEEDS,
    FULL_DEV_SEEDS,
    LEVELS,
    run_batch,
)


def build_clean_candidates() -> dict[str, dict]:
    vis_fix = {
        **BASE_DWELL24,
        "refresh_feeder_arrival": True,
    }
    wrist_filt = {
        **vis_fix,
        "wrist_filter_wn": 48.0,
        "wrist_filter_zeta": 1.0,
        "wrist_acc_limit": 75.0,
    }
    rec_blend = {
        **vis_fix,
        "recover_blend_s": 0.040,
    }
    smooth_60 = {
        **vis_fix,
        "ref_filter_wn": 60.0,
        "ref_filter_zeta": 1.0,
        "ref_acc_limit": 38.0,
        "wrist_filter_wn": 50.0,
        "wrist_filter_zeta": 1.0,
        "wrist_acc_limit": 75.0,
        "recover_blend_s": 0.035,
    }
    smooth_48 = {
        **vis_fix,
        "ref_filter_wn": 48.0,
        "ref_filter_zeta": 1.0,
        "ref_acc_limit": 32.0,
        "wrist_filter_wn": 44.0,
        "wrist_filter_zeta": 1.0,
        "wrist_acc_limit": 70.0,
        "recover_blend_s": 0.040,
    }
    soft_only = {
        **vis_fix,
        "soft_pre_window": 0.065,
        "tactile_compliant_catch": True,
        "compliant_window": 0.045,
        "compliant_kp": 750.0,
        "compliant_kv": 58.0,
        "compliant_rot_kp_scale": 0.65,
        "compliant_rot_kv_scale": 0.85,
    }
    soft_vm = {
        **soft_only,
        "vm_window": 0.065,
        "vm_gain_z": 0.28,
        "vm_gain_xy": 0.15,
        "vm_max_vz": 0.85,
        "vm_sink_extra": 0.012,
    }
    smooth60_soft_vm = {
        **smooth_60,
        "soft_pre_window": 0.065,
        "tactile_compliant_catch": True,
        "compliant_window": 0.045,
        "compliant_kp": 750.0,
        "compliant_kv": 58.0,
        "compliant_rot_kp_scale": 0.65,
        "compliant_rot_kv_scale": 0.85,
        "vm_window": 0.065,
        "vm_gain_z": 0.28,
        "vm_gain_xy": 0.15,
        "vm_max_vz": 0.85,
        "vm_sink_extra": 0.012,
    }
    smooth60_lead65 = {
        **smooth60_soft_vm,
        "wrist_lead_scale": 0.65,
        "catch_only_wrist_lead": True,
        "catch_vel_filter_tau": 0.002,
    }
    smooth48_soft_vm = {
        **smooth_48,
        "soft_pre_window": 0.070,
        "tactile_compliant_catch": True,
        "compliant_window": 0.050,
        "compliant_kp": 680.0,
        "compliant_kv": 56.0,
        "compliant_rot_kp_scale": 0.60,
        "compliant_rot_kv_scale": 0.80,
        "vm_window": 0.070,
        "vm_gain_z": 0.32,
        "vm_gain_xy": 0.18,
        "vm_max_vz": 0.90,
        "vm_sink_extra": 0.015,
    }
    return {
        "vis_fix": vis_fix,
        "wrist_filt": wrist_filt,
        "rec_blend": rec_blend,
        "smooth_60": smooth_60,
        "smooth_48": smooth_48,
        "soft_only": soft_only,
        "soft_vm": soft_vm,
        "smooth60_soft_vm": smooth60_soft_vm,
        "smooth60_lead65": smooth60_lead65,
        "smooth48_soft_vm": smooth48_soft_vm,
    }


def main():
    out_dir = Path("results/g1_r025_compliant_event_learning")
    candidates = build_clean_candidates()
    print("=== Stage 1 Clean Ablation (seeds 30-39) ===", flush=True)
    res_fast = run_batch(candidates, LEVELS, FAST_SEEDS, max_workers=8)
    (out_dir / "stage1_ablate_30_39.json").write_text(
        json.dumps({"seeds": FAST_SEEDS, "candidates": candidates, "results": res_fast}, indent=2),
        encoding="utf-8",
    )

    l1_pass = [
        name for name, lvl_map in res_fast.items()
        if lvl_map["l1_showcase"]["summary"]["full"] == len(FAST_SEEDS)
        and lvl_map["l1_showcase"]["summary"]["limit_violations"] == 0
    ]
    print("\nL1-passing clean candidates:", l1_pass, flush=True)

    def score(lvl_map: dict) -> tuple:
        d_lvls = ("l2_mild", "l3_vision_mild", "l3_vision_moderate")
        full = sum(lvl_map[l]["summary"]["full"] for l in d_lvls)
        mean_clean = sum(lvl_map[l]["summary"]["mean_clean"] for l in d_lvls)
        med = sum(lvl_map[l]["summary"]["median_steps"] for l in d_lvls)
        coll = sum(lvl_map[l]["summary"]["collisions"] for l in d_lvls)
        viol = sum(lvl_map[l]["summary"]["limit_violations"] for l in d_lvls)
        wf = max(lvl_map[l]["summary"]["wrist_peak"] for l in ("l2_mild", "l3_vision_mild"))
        return (full, round(mean_clean, 2), -coll, -viol, round(med, 2), -wf)

    ranked = sorted(l1_pass, key=lambda n: score(res_fast[n]), reverse=True)
    print("\nRanked L1-passing candidates:")
    for n in ranked:
        print(" ", n, score(res_fast[n]))

    if ranked:
        promoted = ranked[:4]
        print("\n=== Stage 1 Clean 30-Seed Dev Confirmation (seeds 20-49) ===", promoted, flush=True)
        res_30 = run_batch({n: candidates[n] for n in promoted}, LEVELS, FULL_DEV_SEEDS, max_workers=8)
        (out_dir / "stage1_ablate_dev30_20_49.json").write_text(
            json.dumps({"seeds": FULL_DEV_SEEDS, "candidates": {n: candidates[n] for n in promoted}, "results": res_30}, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
