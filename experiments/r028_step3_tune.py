"""Step 3 (R028): Fast 30-39 tuning with L1-safe AC deadband (0.092-0.098 m), dX, and RLS_XY."""

import json
from pathlib import Path

from experiments.r026_common import FAST_SEEDS, LEVELS, run_batch, score_disturbed


OUT_DIR = Path("results/g1_r028_deep_cradle_mod_filter")


def main():
    mod_d = json.loads((OUT_DIR / "selected_mod_filter.json").read_text(encoding="utf-8"))
    mod_a = dict(mod_d["alt_configs"]["a_cl104"])
    mod_b = dict(mod_d["alt_configs"]["b_cl102_wl72"])

    ac_92 = {
        "anticoll_enable": True,
        "anticoll_use_eff_model": True,
        "anticoll_eff_dv_inward": True,
        "anticoll_eff_dt": 0.022,
        "anticoll_eff_dv": [0.0, 0.04, -0.33],
        "anticoll_dx_m": 0.0,
        "anticoll_dy_inward_m": 0.0,
        "anticoll_safe_trigger_m": 0.092,
        "anticoll_target_clear_m": 0.098,
        "anticoll_dt_flight_min_s": -0.075,
        "anticoll_dt_flight_max_s": 0.0,
        "anticoll_return_min_s": 0.165,
        "anticoll_reg_weight": 0.08,
    }
    ac_96 = {
        **ac_92,
        "anticoll_safe_trigger_m": 0.096,
        "anticoll_target_clear_m": 0.100,
    }
    ac_dx_scp = {
        "scoop_anticoll_enable": True,
        "scoop_dx_only": True,
        "anticoll_dx_m": 0.016,
        "anticoll_dx_step_m": 0.016,
        "anticoll_dx_weight": 1.3,
        "anticoll_aim_dx_scale": 0.8,
        "anticoll_dx_min_age_s": 0.08,
        "anticoll_dx_max_unc": 0.032,
    }
    ac_dx_thr = {
        "anticoll_dx_m": 0.016,
        "anticoll_dx_step_m": 0.016,
        "anticoll_dx_weight": 1.3,
        "anticoll_aim_dx_scale": 0.8,
        "anticoll_dx_min_age_s": 0.08,
        "anticoll_dx_max_unc": 0.032,
    }
    rls_xy = {
        "adapt_rls": True,
        "adapt_lr_xy": 0.42,
        "adapt_lr_z": 0.0,
        "adapt_lr_dt": 0.0,
        "adapt_gamma": 0.72,
        "adapt_reg": 0.45,
        "adapt_shrink": 0.06,
        "adapt_rls_deadzone_m": 0.016,
        "adapt_t_low": 0.04,
        "adapt_t_high": 0.14,
        "adapt_max_uncertainty": 0.030,
        "adapt_max_dv_xy": 0.12,
        "adapt_step_cap_xy": 0.050,
        "adapt_load_refresh": False,
    }

    candidates = {
        "ModA": mod_a,
        "ModA_AC92": {**mod_a, **ac_92},
        "ModA_AC96": {**mod_a, **ac_96},
        "ModA_AC92_dXscp": {**mod_a, **ac_92, **ac_dx_scp},
        "ModA_AC92_dXthr": {**mod_a, **ac_92, **ac_dx_thr},
        "ModA_AC92_RLSxy": {**mod_a, **ac_92, **rls_xy},
        "ModA_RLSxy": {**mod_a, **rls_xy},
        "ModB": mod_b,
        "ModB_AC92": {**mod_b, **ac_92},
        "ModB_AC96": {**mod_b, **ac_96},
        "ModB_AC92_dXscp": {**mod_b, **ac_92, **ac_dx_scp},
        "ModB_AC92_RLSxy": {**mod_b, **ac_92, **rls_xy},
        "ModB_AC96_RLSxy": {**mod_b, **ac_96, **rls_xy},
        "ModB_RLSxy": {**mod_b, **rls_xy},
    }

    res = run_batch(candidates, LEVELS, FAST_SEEDS, max_workers=8)
    l1_ok = [
        k for k in candidates
        if res[k]["l1_showcase"]["summary"]["full"] == len(FAST_SEEDS)
        and res[k]["l1_showcase"]["summary"]["limit_violations"] == 0
    ]
    print(f"\nL1 10/10 passing ({len(l1_ok)}/{len(candidates)}): {l1_ok}", flush=True)
    ranked = sorted(l1_ok if l1_ok else list(candidates.keys()), key=lambda k: score_disturbed(res[k]), reverse=True)
    print("\nRanked Step 3 variants (fast 30-39):", flush=True)
    for k in ranked:
        s2 = res[k]["l2_mild"]["summary"]
        s3 = res[k]["l3_vision_mild"]["summary"]
        m3 = res[k]["l3_vision_moderate"]["summary"]
        tot = s2["full"] + s3["full"] + m3["full"]
        col = s2["collisions"] + s3["collisions"] + m3["collisions"]
        print(
            f"  {k:16s} tot={tot:2d}/30 coll={col:2d} | "
            f"L2m={s2['full']}/10({s2['mean_clean']:5.1f},wf={s2['wrist_peak']:.3f}) | "
            f"L3m={s3['full']}/10({s3['mean_clean']:5.1f},wf={s3['wrist_peak']:.3f}) | "
            f"L3mod={m3['full']}/10({m3['mean_clean']:5.1f},wf={m3['wrist_peak']:.3f})",
            flush=True,
        )

    out = {
        "ranked": ranked,
        "configs": {k: candidates[k] for k in ranked},
        "fast_summary": {k: {lvl: res[k][lvl]["summary"] for lvl in res[k]} for k in ranked},
    }
    (OUT_DIR / "step3_tune_fast.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
