"""R027 Step 4: Full 30-seed (20-49) orthogonal ablation and automatic winner selection."""

import json
from pathlib import Path

from experiments.r026_common import (
    FULL_DEV_SEEDS,
    LEVELS,
    load_softbase_config,
    run_batch,
    score_disturbed,
)


GENTLE_RLS_XY_ONLY = {
    "adapt_rls": True,
    "adapt_lr_xy": 0.40,
    "adapt_lr_z": 0.0,
    "adapt_lr_dt": 0.0,
    "adapt_gamma": 0.75,
    "adapt_reg": 0.60,
    "adapt_shrink": 0.06,
    "adapt_rls_deadzone_m": 0.018,
    "adapt_t_low": 0.04,
    "adapt_t_high": 0.14,
    "adapt_load_refresh": True,
}


def build_ablation_candidates() -> dict[str, dict]:
    base = load_softbase_config()
    r026_ac = {
        **base,
        "anticoll_enable": True,
        "anticoll_use_eff_model": True,
        "anticoll_dx_m": 0.0,
        "anticoll_dy_inward_m": 0.0,
        "anticoll_safe_trigger_m": 0.106,
        "anticoll_target_clear_m": 0.106,
        "anticoll_dt_flight_min_s": -0.075,
        "anticoll_dt_flight_max_s": 0.0,
        "anticoll_return_min_s": 0.165,
        "anticoll_reg_weight": 0.07,
    }
    fc_clone = {
        **base,
        "finger_cradle": True,
        "finger_catch_thumb": 0.11,
        "finger_catch_im": 0.11,
        "finger_open_thumb": 0.00,
        "finger_open_im": 0.00,
        "finger_cradle_thumb": 0.33,
        "finger_cradle_thumb2_scale": 0.25,
        "finger_cradle_im": 0.33,
        "finger_cradle_kp_start": 0.43,
        "finger_cradle_kp": 2.28,
        "finger_cradle_kv_start": 0.050,
        "finger_cradle_kv": 0.080,
        "finger_open_kp": 2.25,
        "finger_open_kv": 0.077,
        "finger_close_delay_s": 0.023,
        "finger_close_dur_s": 0.067,
        "finger_open_lead_s": 0.047,
        "finger_smooth_cradle": 0.23,
        "finger_smooth_open": 0.23,
    }
    fc_im42 = {
        **fc_clone,
        "finger_cradle_thumb": 0.34,
        "finger_cradle_thumb2_scale": 0.30,
        "finger_cradle_im": 0.42,
        "finger_open_lead_s": 0.050,
    }
    sc_dx_only = {
        **base,
        "scoop_anticoll_enable": True,
        "scoop_dx_only": False,
        "anticoll_enable": False,
        "anticoll_use_eff_model": True,
        "anticoll_dx_m": 0.024,
        "anticoll_dx_step_m": 0.012,
        "anticoll_dx_weight": 1.0,
        "anticoll_dy_inward_m": 0.0,
        "anticoll_safe_trigger_m": 0.106,
        "anticoll_target_clear_m": 0.106,
        "anticoll_dt_flight_min_s": -0.065,
        "anticoll_dt_flight_max_s": 0.0,
        "anticoll_return_min_s": 0.165,
        "anticoll_reg_weight": 0.08,
    }
    sc_two_stage = {
        **r026_ac,
        "scoop_anticoll_enable": True,
        "scoop_dx_only": True,
        "anticoll_dx_m": 0.016,
        "anticoll_dx_step_m": 0.016,
        "anticoll_dx_weight": 0.8,
    }
    combo_clone_r026 = {**r026_ac, **{k: v for k, v in fc_clone.items() if k.startswith("finger_")}}
    combo_clone_sc2st = {**sc_two_stage, **{k: v for k, v in fc_clone.items() if k.startswith("finger_")}}
    combo_im42_sc2st = {**sc_two_stage, **{k: v for k, v in fc_im42.items() if k.startswith("finger_")}}
    combo_im42_r026 = {**r026_ac, **{k: v for k, v in fc_im42.items() if k.startswith("finger_")}}
    combo_clone_sc2st_rls = {**combo_clone_sc2st, **GENTLE_RLS_XY_ONLY}
    return {
        "r027_softbase": base,
        "r027_r026_final": r026_ac,
        "r027_fc_clone": fc_clone,
        "r027_fc_im42": fc_im42,
        "r027_sc_dx_only": sc_dx_only,
        "r027_sc_two_stage": sc_two_stage,
        "r027_combo_clone_r026": combo_clone_r026,
        "r027_combo_clone_sc2st": combo_clone_sc2st,
        "r027_combo_im42_r026": combo_im42_r026,
        "r027_combo_im42_sc2st": combo_im42_sc2st,
        "r027_combo_rls_xy": combo_clone_sc2st_rls,
    }


def main():
    out_dir = Path("results/g1_r027_dex3_cradle_scoop_dx")
    out_dir.mkdir(parents=True, exist_ok=True)
    cands = build_ablation_candidates()
    print("=== R027 Full 30-Seed Orthogonal Ablation (seeds 20-49) ===", flush=True)
    res = run_batch(cands, LEVELS, FULL_DEV_SEEDS, max_workers=8)
    (out_dir / "ablation_dev30_20_49.json").write_text(
        json.dumps({"seeds": FULL_DEV_SEEDS, "candidates": cands, "results": res}, indent=2),
        encoding="utf-8",
    )

    l1_pass = [
        n for n, m in res.items()
        if m["l1_showcase"]["summary"]["full"] == len(FULL_DEV_SEEDS)
        and m["l1_showcase"]["summary"]["limit_violations"] == 0
    ]
    ranked = sorted(l1_pass, key=lambda n: score_disturbed(res[n]), reverse=True)
    print("\n=== 30-Seed Ranked L1-Passing Ablation (20-49) ===", flush=True)
    for n in ranked:
        m = res[n]
        s_str = " | ".join(
            f"{l}: {m[l]['summary']['full']}/30 clean={m[l]['summary']['mean_clean']:.1f} "
            f"coll={m[l]['summary']['collisions']} drop={m[l]['summary']['drops']} "
            f"viol={m[l]['summary']['limit_violations']} wf={m[l]['summary']['wrist_peak']:.3f}"
            for l in ("l2_mild", "l3_vision_mild", "l3_vision_moderate")
        )
        print(f"  {n:22s} score={score_disturbed(m)} :: {s_str}", flush=True)

    winner = ranked[0]
    (out_dir / "selected_r027_final.json").write_text(
        json.dumps({
            "name": winner,
            "config": cands[winner],
            "dev30_score": score_disturbed(res[winner]),
            "dev30_summary": {lvl: res[winner][lvl]["summary"] for lvl in LEVELS},
        }, indent=2),
        encoding="utf-8",
    )
    fc_only = [n for n in ranked if n.startswith("r027_fc_")]
    fc_best = fc_only[0] if fc_only else "r027_fc_clone"
    (out_dir / "selected_r027_fc_only.json").write_text(
        json.dumps({
            "name": fc_best,
            "config": cands[fc_best],
            "dev30_score": score_disturbed(res[fc_best]),
            "dev30_summary": {lvl: res[fc_best][lvl]["summary"] for lvl in LEVELS},
        }, indent=2),
        encoding="utf-8",
    )
    print(f"\nSELECTED R027 FINAL: {winner}", flush=True)
    print(f"SELECTED R027 FC-ONLY: {fc_best}", flush=True)


if __name__ == "__main__":
    main()
