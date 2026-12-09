"""R025 Stage 2 Track A+B exact 30-seed (20-49) refinement & ablation (zero minibatch noise)."""

import json
from pathlib import Path

import numpy as np

from experiments.r025_stage1_parallel import BASE_DWELL24, FULL_DEV_SEEDS, LEVELS, run_batch


def make_ew(entries: dict[tuple[int, int], float]) -> list[list[float]]:
    ew = np.zeros((4, 8), dtype=float)
    for (r, c), v in entries.items():
        ew[r, c] = v
    return ew.tolist()


def build_refine_candidates() -> dict[str, dict]:
    softbase = {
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
    track_a_gentle = {
        **softbase,
        "adapt_rls": True,
        "adapt_lr_xy": 0.45,
        "adapt_lr_z": 0.25,
        "adapt_lr_dt": 0.15,
        "adapt_gamma": 0.75,
        "adapt_reg": 0.55,
        "adapt_shrink": 0.06,
        "adapt_rls_deadzone_m": 0.016,
        "adapt_t_low": 0.04,
        "adapt_t_high": 0.14,
        "adapt_load_refresh": True,
    }
    # Variant 1: Track A with lr_dt=0.0 (avoid timing drift on L2) + lr_xy=0.55
    ta_nodt = {
        **track_a_gentle,
        "adapt_lr_xy": 0.55,
        "adapt_lr_z": 0.20,
        "adapt_lr_dt": 0.0,
        "adapt_reg": 0.45,
    }
    # Variant 2: Faster recover blend (0.068s, wn=52) + ta_nodt (bridge w_base L2 strength + rec95 smoothness)
    ta_rec68 = {
        **ta_nodt,
        "recover_blend_s": 0.068,
        "ref_filter_wn": 52.0,
        "ref_acc_limit": 28.0,
    }
    # Variant 3: Milder recover blend (0.075s, wn=48) + gentle dt=0.08
    ta_rec75 = {
        **track_a_gentle,
        "recover_blend_s": 0.075,
        "ref_filter_wn": 48.0,
        "ref_acc_limit": 26.0,
        "adapt_lr_xy": 0.55,
        "adapt_lr_z": 0.20,
        "adapt_lr_dt": 0.08,
    }
    # Variant 4: Add active Z velocity matching (vm_gain_z=0.18, no extra sink -> L1 safe)
    ta_vm18 = {
        **ta_rec75,
        "vm_window": 0.045,
        "vm_gain_z": 0.18,
        "vm_max_vz": 0.70,
        "vm_sink_extra": 0.0,
        "compliant_rot_kv_scale": 1.20,
    }
    # Variant 5: Track B event residual correcting palm catch offset + dwell coupling
    tb_palm_comp = {
        **ta_rec75,
        "event_weights": make_ew({
            (0, 3): -0.25,  # forward palm catch offset -> trim vx
            (1, 4): -0.25,  # inward palm catch offset -> trim vy
            (2, 5): 0.15,   # dwell deviation -> adjust vz
            (1, 5): 0.15,   # dwell deviation -> adjust vy
        }),
    }
    # Variant 6: Track B event residual with gentle previous-error feedforward + feeder offset
    tb_err_ff = {
        **ta_rec75,
        "event_weights": make_ew({
            (0, 3): -0.20,
            (1, 4): -0.20,
            (0, 0): -0.25,
            (1, 1): -0.25,
            (2, 5): 0.12,
        }),
    }
    # Variant 7: Track B on track_a_gentle directly (isolate Track B pure effect)
    tb_on_gentle = {
        **track_a_gentle,
        "event_weights": make_ew({
            (0, 3): -0.22,
            (1, 4): -0.22,
            (1, 5): 0.15,
            (2, 5): 0.12,
            (0, 0): -0.20,
            (1, 1): -0.20,
        }),
    }
    return {
        "rls_gentle": track_a_gentle,
        "ta_nodt": ta_nodt,
        "ta_rec68": ta_rec68,
        "ta_rec75": ta_rec75,
        "ta_vm18": ta_vm18,
        "tb_palm_comp": tb_palm_comp,
        "tb_err_ff": tb_err_ff,
        "tb_on_gentle": tb_on_gentle,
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
    out_dir.mkdir(parents=True, exist_ok=True)
    candidates = build_refine_candidates()
    print("=== Stage 2 Full 30-Seed (20-49) Track A+B Refinement ===", flush=True)
    res_30 = run_batch(candidates, LEVELS, FULL_DEV_SEEDS, max_workers=8)
    (out_dir / "stage2_refine_dev30_20_49.json").write_text(
        json.dumps({"seeds": FULL_DEV_SEEDS, "candidates": candidates, "results": res_30}, indent=2),
        encoding="utf-8",
    )
    l1_pass = [
        n for n in candidates
        if res_30[n]["l1_showcase"]["summary"]["full"] == len(FULL_DEV_SEEDS)
        and res_30[n]["l1_showcase"]["summary"]["limit_violations"] == 0
    ]
    print("\nL1-30/30 passing candidates:", l1_pass, flush=True)
    ranked = sorted(l1_pass, key=lambda n: score_30(res_30[n]), reverse=True)
    for n in ranked:
        print(" ", n, score_30(res_30[n]))
    best = ranked[0]
    print(f"\nSELECTED R025-Final (on 30 dev seeds 20-49): {best}", flush=True)
    (out_dir / "selected_r025_final.json").write_text(
        json.dumps(
            {
                "name": best,
                "config": candidates[best],
                "dev30_summary": {k: v["summary"] for k, v in res_30[best].items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
