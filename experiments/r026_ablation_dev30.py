"""R026 Step 4: Full 30-seed (20-49) orthogonal ablation and automatic winner selection."""

import json
from pathlib import Path

from experiments.r026_common import (
    FULL_DEV_SEEDS,
    LEVELS,
    load_softbase_config,
    run_batch,
    score_disturbed,
)


GENTLE_RLS_PATCH = {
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


def build_ablation_candidates() -> dict[str, dict]:
    base = load_softbase_config()
    ac_time_only = {
        **base,
        "anticoll_enable": True,
        "anticoll_time_only": True,
        "anticoll_safe_trigger_m": 0.112,
        "anticoll_target_clear_m": 0.108,
    }
    ac_dt_dT_104 = {
        **base,
        "anticoll_enable": True,
        "anticoll_use_eff_model": True,
        "anticoll_dx_m": 0.0,
        "anticoll_dy_inward_m": 0.0,
        "anticoll_safe_trigger_m": 0.104,
        "anticoll_target_clear_m": 0.104,
        "anticoll_dt_flight_min_s": -0.060,
        "anticoll_dt_flight_max_s": 0.0,
        "anticoll_reg_weight": 0.10,
    }
    ac_dt_dT_ret165 = {
        **ac_dt_dT_104,
        "anticoll_safe_trigger_m": 0.106,
        "anticoll_target_clear_m": 0.106,
        "anticoll_return_min_s": 0.165,
        "anticoll_dt_flight_min_s": -0.075,
        "anticoll_reg_weight": 0.07,
    }
    ac_3ax_sm = {
        **base,
        "anticoll_enable": True,
        "anticoll_use_eff_model": True,
        "anticoll_lead_s": 0.075,
        "anticoll_replan_load": True,
        "anticoll_dx_m": 0.024,
        "anticoll_dx_weight": 2.5,
        "anticoll_dy_inward_m": 0.0,
        "anticoll_safe_trigger_m": 0.104,
        "anticoll_target_clear_m": 0.106,
        "anticoll_dt_flight_min_s": -0.060,
        "anticoll_dt_flight_max_s": 0.0,
        "anticoll_reg_weight": 0.10,
    }
    rc_only = {
        **base,
        "relay_catch": True,
        "relay_pre_window": 0.062,
        "relay_sweep_s": 0.045,
        "relay_pre_lift": 0.0,
        "relay_extra_sink": 0.008,
        "relay_vm_gain_z": 0.20,
        "relay_vm_gain_xy": 0.0,
        "relay_cond_xy_m": 0.032,
        "relay_cond_eta_s": 0.018,
        "relay_post_soft_alpha": 0.0,
    }
    rc_subtle = {
        **base,
        "relay_catch": True,
        "relay_pre_window": 0.050,
        "relay_sweep_s": 0.038,
        "relay_pre_lift": 0.0,
        "relay_extra_sink": 0.004,
        "relay_vm_gain_z": 0.10,
        "relay_vm_gain_xy": 0.0,
        "relay_cond_xy_m": 0.030,
        "relay_cond_eta_s": 0.018,
        "relay_post_soft_alpha": 0.0,
    }
    ac_plus_rc = {**ac_dt_dT_ret165, **{k: v for k, v in rc_subtle.items() if k.startswith("relay_")}}
    ac_plus_rc_rls = {**ac_plus_rc, **GENTLE_RLS_PATCH}
    ac_plus_rls = {**ac_dt_dT_ret165, **GENTLE_RLS_PATCH}
    return {
        "r026_softbase": base,
        "r026_ac_time_only": ac_time_only,
        "r026_ac_dt_dT_104": ac_dt_dT_104,
        "r026_ac_dt_dT_ret165": ac_dt_dT_ret165,
        "r026_ac_3ax_sm": ac_3ax_sm,
        "r026_rc_cond": rc_only,
        "r026_ac_rc": ac_plus_rc,
        "r026_ac_rc_rls": ac_plus_rc_rls,
        "r026_ac_rls": ac_plus_rls,
    }


def main():
    out_dir = Path("results/g1_r026_anticollision_relay")
    out_dir.mkdir(parents=True, exist_ok=True)
    cands = build_ablation_candidates()
    print("=== R026 Full 30-Seed Orthogonal Ablation (seeds 20-49) ===", flush=True)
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
        print(f"  {n:20s} score={score_disturbed(m)} :: {s_str}", flush=True)

    winner = ranked[0]
    (out_dir / "selected_r026_final.json").write_text(
        json.dumps({
            "name": winner,
            "config": cands[winner],
            "dev30_score": score_disturbed(res[winner]),
            "dev30_summary": {lvl: res[winner][lvl]["summary"] for lvl in LEVELS},
        }, indent=2),
        encoding="utf-8",
    )
    ac_only_cands = [n for n in ranked if n.startswith("r026_ac_dt") or n.startswith("r026_ac_time") or n.startswith("r026_ac_3ax")]
    ac_best = ac_only_cands[0] if ac_only_cands else winner
    (out_dir / "selected_r026_anticoll_only.json").write_text(
        json.dumps({
            "name": ac_best,
            "config": cands[ac_best],
            "dev30_score": score_disturbed(res[ac_best]),
            "dev30_summary": {lvl: res[ac_best][lvl]["summary"] for lvl in LEVELS},
        }, indent=2),
        encoding="utf-8",
    )
    print(f"\nSELECTED R026 FINAL: {winner}", flush=True)
    print(f"SELECTED R026 ANTICOLL-ONLY: {ac_best}", flush=True)


if __name__ == "__main__":
    main()
