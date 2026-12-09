"""R025 Stage 1D: w_catch_only + RECOVER smoothing + relaxation + anisotropic Z-compliance + velocity matching."""

import json
from pathlib import Path

from experiments.r025_stage1_parallel import (
    BASE_DWELL24,
    FAST_SEEDS,
    FULL_DEV_SEEDS,
    LEVELS,
    run_batch,
)


def build_stage1d_candidates() -> dict[str, dict]:
    w_base = {
        **BASE_DWELL24,
        "refresh_feeder_arrival": True,
        "recover_blend_s": 0.045,
        "wrist_filter_wn": 42.0,
        "wrist_filter_zeta": 1.0,
        "wrist_acc_limit": 60.0,
        "wrist_filter_catch_only": True,
    }
    rec75_relax = {
        **w_base,
        "recover_blend_s": 0.075,
        "catch_orientation_relaxation": 0.70,
    }
    rec95_relax = {
        **w_base,
        "recover_blend_s": 0.095,
        "catch_orientation_relaxation": 0.80,
        "ref_filter_wn": 42.0,
        "ref_filter_zeta": 1.0,
        "ref_acc_limit": 24.0,
        "ref_xy_only": True,
        "ref_recover_only": True,
    }
    rec_filt_only = {
        **w_base,
        "recover_blend_s": 0.075,
        "catch_orientation_relaxation": 0.75,
        "ref_filter_wn": 48.0,
        "ref_filter_zeta": 1.0,
        "ref_acc_limit": 26.0,
        "ref_xy_only": True,
        "ref_recover_only": True,
    }
    softz_mild = {
        **rec_filt_only,
        "soft_pre_window": 0.045,
        "tactile_compliant_catch": True,
        "compliant_window": 0.035,
        "compliant_kp": 1550.0,
        "compliant_kv": 70.0,
        "compliant_kp_z": 900.0,
        "compliant_kv_z": 78.0,
        "compliant_rot_kp_scale": 0.75,
        "compliant_rot_kv_scale": 0.90,
    }
    softz_vm1 = {
        **softz_mild,
        "vm_window": 0.055,
        "vm_gain_z": 0.28,
        "vm_gain_xy": 0.0,
        "vm_max_vz": 0.90,
        "vm_sink_extra": 0.010,
    }
    softz_vm2 = {
        **rec_filt_only,
        "soft_pre_window": 0.060,
        "tactile_compliant_catch": True,
        "compliant_window": 0.042,
        "compliant_kp": 1550.0,
        "compliant_kv": 70.0,
        "compliant_kp_z": 720.0,
        "compliant_kv_z": 80.0,
        "compliant_rot_kp_scale": 0.65,
        "compliant_rot_kv_scale": 0.85,
        "vm_window": 0.060,
        "vm_gain_z": 0.35,
        "vm_gain_xy": 0.0,
        "vm_max_vz": 1.00,
        "vm_sink_extra": 0.014,
    }
    softz_vm_rot = {
        **softz_vm1,
        "catch_rot_kp_scale": 0.80,
        "catch_rot_kv_scale": 0.85,
    }
    softz_vm_lead = {
        **softz_vm1,
        "wrist_lead_scale": 0.80,
        "catch_only_wrist_lead": True,
    }
    softz_deep_lead = {
        **softz_vm2,
        "wrist_lead_scale": 0.70,
        "catch_only_wrist_lead": True,
        "catch_rot_kp_scale": 0.75,
        "catch_rot_kv_scale": 0.85,
    }
    return {
        "w_base": w_base,
        "rec75_relax": rec75_relax,
        "rec95_relax": rec95_relax,
        "rec_filt_only": rec_filt_only,
        "softz_mild": softz_mild,
        "softz_vm1": softz_vm1,
        "softz_vm2": softz_vm2,
        "softz_vm_rot": softz_vm_rot,
        "softz_vm_lead": softz_vm_lead,
        "softz_deep_lead": softz_deep_lead,
    }


def main():
    out_dir = Path("results/g1_r025_compliant_event_learning")
    candidates = build_stage1d_candidates()
    print("=== Stage 1D Fast Screening (seeds 30-39) ===", flush=True)
    res_fast = run_batch(candidates, LEVELS, FAST_SEEDS, max_workers=8)
    (out_dir / "stage1d_fast_30_39.json").write_text(
        json.dumps({"seeds": FAST_SEEDS, "candidates": candidates, "results": res_fast}, indent=2),
        encoding="utf-8",
    )

    l1_pass = [
        name for name, lvl_map in res_fast.items()
        if lvl_map["l1_showcase"]["summary"]["full"] == len(FAST_SEEDS)
        and lvl_map["l1_showcase"]["summary"]["limit_violations"] == 0
    ]
    print("\nL1-passing Stage 1D candidates:", l1_pass, flush=True)

    def score(lvl_map: dict) -> tuple:
        d_lvls = ("l2_mild", "l3_vision_mild", "l3_vision_moderate")
        full = sum(lvl_map[l]["summary"]["full"] for l in d_lvls)
        mean_clean = sum(lvl_map[l]["summary"]["mean_clean"] for l in d_lvls)
        med = sum(lvl_map[l]["summary"]["median_steps"] for l in d_lvls)
        coll = sum(lvl_map[l]["summary"]["collisions"] for l in d_lvls)
        viol = sum(lvl_map[l]["summary"]["limit_violations"] for l in d_lvls)
        wf = max(lvl_map[l]["summary"]["wrist_peak"] for l in ("l2_mild", "l3_vision_mild"))
        wf_ok = 1 if wf <= 0.82 else 0
        return (full, round(mean_clean, 2), wf_ok, -viol, -coll, round(med, 2), -wf)

    ranked = sorted(l1_pass, key=lambda n: score(res_fast[n]), reverse=True)
    print("\nRanked L1-passing candidates:")
    for n in ranked:
        print(" ", n, score(res_fast[n]))

    if ranked:
        promoted = ranked[:4]
        print("\n=== Stage 1D Full 30-Seed Dev Confirmation (seeds 20-49) ===", promoted, flush=True)
        res_30 = run_batch({n: candidates[n] for n in promoted}, LEVELS, FULL_DEV_SEEDS, max_workers=8)
        (out_dir / "stage1d_dev30_20_49.json").write_text(
            json.dumps({"seeds": FULL_DEV_SEEDS, "candidates": {n: candidates[n] for n in promoted}, "results": res_30}, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
