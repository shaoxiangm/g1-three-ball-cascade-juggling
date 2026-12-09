"""R025 Stage 1E: Lock in R025-SoftBase via 10-seed screen + 30-seed (20-49) confirmation."""

import json
from pathlib import Path

from experiments.r025_stage1_parallel import (
    BASE_DWELL24,
    FAST_SEEDS,
    FULL_DEV_SEEDS,
    LEVELS,
    run_batch,
)


def build_stage1e_candidates() -> dict[str, dict]:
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
    rec95_vm = {
        **rec95,
        "vm_window": 0.048,
        "vm_gain_z": 0.25,
        "vm_gain_xy": 0.0,
        "vm_max_vz": 0.80,
        "vm_sink_extra": 0.004,
        "compliant_rot_kv_scale": 1.25,
    }
    rec95_vm_pre = {
        **rec95_vm,
        "soft_pre_window": 0.030,
        "tactile_compliant_catch": True,
        "compliant_window": 0.035,
        "compliant_kp": 1480.0,
        "compliant_kv": 70.0,
        "compliant_kp_z": 1020.0,
        "compliant_kv_z": 62.0,
        "compliant_rot_kp_scale": 0.85,
        "compliant_rot_kv_scale": 1.25,
    }
    rec95_vm_pre2 = {
        **rec95_vm,
        "soft_pre_window": 0.038,
        "tactile_compliant_catch": True,
        "compliant_window": 0.035,
        "compliant_kp": 1520.0,
        "compliant_kv": 70.0,
        "compliant_kp_z": 980.0,
        "compliant_kv_z": 60.0,
        "compliant_rot_kp_scale": 0.80,
        "compliant_rot_kv_scale": 1.30,
    }
    rec105_vm_pre = {
        **rec95_vm_pre,
        "recover_blend_s": 0.105,
        "wrist_filter_wn": 36.0,
        "wrist_acc_limit": 52.0,
        "ref_filter_wn": 36.0,
        "ref_acc_limit": 20.0,
        "catch_orientation_relaxation": 0.85,
    }
    rec105_lead80 = {
        **rec105_vm_pre,
        "wrist_lead_scale": 0.80,
        "catch_only_wrist_lead": True,
        "catch_vel_filter_tau": 0.0015,
    }
    rec95_rot_relax = {
        **rec95_vm_pre,
        "catch_rot_kp_scale": 0.85,
        "catch_rot_kv_scale": 1.05,
        "catch_vel_filter_tau": 0.0015,
    }
    rec95_dwell248 = {
        **rec95_vm_pre,
        "feeder_min_dwell": 0.248,
    }
    return {
        "rec95": rec95,
        "rec95_vm": rec95_vm,
        "rec95_vm_pre": rec95_vm_pre,
        "rec95_vm_pre2": rec95_vm_pre2,
        "rec105_vm_pre": rec105_vm_pre,
        "rec105_lead80": rec105_lead80,
        "rec95_rot_relax": rec95_rot_relax,
        "rec95_dwell248": rec95_dwell248,
    }


def score_30(lvl_map: dict) -> tuple:
    d_lvls = ("l2_mild", "l3_vision_mild", "l3_vision_moderate")
    full = sum(lvl_map[l]["summary"]["full"] for l in d_lvls)
    mean_clean = sum(lvl_map[l]["summary"]["mean_clean"] for l in d_lvls)
    med = sum(lvl_map[l]["summary"]["median_steps"] for l in d_lvls)
    coll = sum(lvl_map[l]["summary"]["collisions"] for l in d_lvls)
    viol = sum(lvl_map[l]["summary"]["limit_violations"] for l in d_lvls)
    wf_max = max(lvl_map[l]["summary"]["wrist_peak"] for l in ("l2_mild", "l3_vision_mild"))
    wf_mean = sum(lvl_map[l]["summary"]["mean_wrist_peak"] for l in ("l2_mild", "l3_vision_mild"))
    return (full, round(mean_clean, 2), -coll, -viol, round(med, 2), -round(wf_mean, 3), -wf_max)


def main():
    out_dir = Path("results/g1_r025_compliant_event_learning")
    candidates = build_stage1e_candidates()
    print("=== Stage 1E Fast Screening (seeds 30-39) ===", flush=True)
    res_fast = run_batch(candidates, LEVELS, FAST_SEEDS, max_workers=8)
    (out_dir / "stage1e_fast_30_39.json").write_text(
        json.dumps({"seeds": FAST_SEEDS, "candidates": candidates, "results": res_fast}, indent=2),
        encoding="utf-8",
    )

    l1_pass = [
        name for name, lvl_map in res_fast.items()
        if lvl_map["l1_showcase"]["summary"]["full"] == len(FAST_SEEDS)
        and lvl_map["l1_showcase"]["summary"]["limit_violations"] == 0
    ]
    print("\nL1-passing Stage 1E candidates:", l1_pass, flush=True)
    ranked_fast = sorted(l1_pass, key=lambda n: score_30(res_fast[n]), reverse=True)
    promoted = ranked_fast[:4]
    print("\n=== Stage 1E Full 30-Seed Confirmation (seeds 20-49) ===", promoted, flush=True)
    res_30 = run_batch({n: candidates[n] for n in promoted}, LEVELS, FULL_DEV_SEEDS, max_workers=8)
    (out_dir / "stage1e_dev30_20_49.json").write_text(
        json.dumps({"seeds": FULL_DEV_SEEDS, "candidates": {n: candidates[n] for n in promoted}, "results": res_30}, indent=2),
        encoding="utf-8",
    )
    l1_30_pass = [
        n for n in promoted
        if res_30[n]["l1_showcase"]["summary"]["full"] == len(FULL_DEV_SEEDS)
        and res_30[n]["l1_showcase"]["summary"]["limit_violations"] == 0
    ]
    winner = max(l1_30_pass, key=lambda n: score_30(res_30[n]))
    print(f"\nSELECTED R025-SoftBase: {winner} -> {score_30(res_30[winner])}", flush=True)
    (out_dir / "selected_softbase.json").write_text(
        json.dumps({"name": winner, "config": candidates[winner], "dev30_summary": {k: v["summary"] for k, v in res_30[winner].items()}}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
