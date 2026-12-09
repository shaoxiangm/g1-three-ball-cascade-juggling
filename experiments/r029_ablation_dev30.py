"""Step 3 (R029): Full 30-seed (20-49) orthogonal ablation & balanced L1-gated selection."""

import json
from pathlib import Path

from experiments.r026_common import FULL_DEV_SEEDS, LEVELS, run_batch


OUT_DIR = Path("results/g1_r029_edge_recenter_sweetspot")


def main():
    r027_cfg = dict(
        json.loads(Path("results/g1_r027_dex3_cradle_scoop_dx/selected_r027_final.json").read_text(encoding="utf-8"))["config"]
    )
    r028_cfg = dict(
        json.loads(Path("results/g1_r028_deep_cradle_mod_filter/selected_r028_final.json").read_text(encoding="utf-8"))["config"]
    )
    ab_cfgs = json.loads((OUT_DIR / "ab_sweep_fast.json").read_text(encoding="utf-8"))["configs"]
    sc_data = json.loads((OUT_DIR / "calibrated_sweet_cradle.json").read_text(encoding="utf-8"))["all_calibrated"]

    mod_a_patch = {
        "decoupled_vision_filter": True,
        "l2_catch_limit": 0.10928,
        "load_orient_relax_s": 0.08,
        "wrist_margin_relax_band": 0.13,
        "wrist_margin_relax_max": 0.90,
        "catch_wrist_filter_wn": 32.0, "catch_wrist_acc_limit": 42.0,
        "wrist_filter_wn": 34.0, "wrist_acc_limit": 46.0,
        "catch_ref_filter_wn": 38.0, "catch_ref_acc_limit": 24.0,
        "ref_filter_wn": 34.0, "ref_acc_limit": 20.0,
        "catch_only_wrist_lead": True, "wrist_lead_scale": 0.72,
        "catch_limit": 0.102,
    }
    er_patch = {
        "edge_recenter": True,
        "edge_recenter_deadband_m": 0.022,
        "edge_recenter_keep_x": 0.50,
        "edge_recenter_keep_y": 0.50,
        "edge_recenter_max_shift_x": 0.042,
        "edge_recenter_max_outer_y": 0.042,
        "edge_recenter_max_inward_y": 0.0,
        "edge_recenter_low_ratio": 0.75,
    }
    ac_patch = {
        "anticoll_enable": True,
        "anticoll_use_eff_model": True,
        "anticoll_eff_dv_inward": True,
        "anticoll_eff_dt": 0.022,
        "anticoll_eff_dv": [0.0, 0.05, -0.33],
        "anticoll_dx_m": 0.0,
        "anticoll_dy_inward_m": 0.0,
        "anticoll_safe_trigger_m": 0.092,
        "anticoll_target_clear_m": 0.098,
        "anticoll_dt_flight_min_s": -0.075,
        "anticoll_dt_flight_max_s": 0.0,
        "anticoll_return_min_s": 0.165,
        "anticoll_reg_weight": 0.08,
    }
    rls_xy_patch = {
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

    sc102_raw = sc_data["sc_im102_t52_s105_ol88"]["config"]
    sc100_raw = sc_data["sc_im100_t50_s110_ol85"]["config"]

    candidates = {
        "R027 Final": r027_cfg,
        "R028 Final": r028_cfg,
        "R029_Decoupled": ab_cfgs["ModA_Buf1"],
        "R029_Dec + EdgeRecenter": ab_cfgs["Buf1_er_k50_db22"],
        "R029_Sweet102 + Dec": {**sc102_raw, **mod_a_patch},
        "R029_Sweet100 + Dec": {**sc100_raw, **mod_a_patch},
        "R029_Full (Sw102+ER)": {**sc102_raw, **mod_a_patch, **er_patch},
        "R029_Full + AC": {**sc102_raw, **mod_a_patch, **er_patch, **ac_patch},
        "R029_Full + RLS_XY": {**sc102_raw, **mod_a_patch, **er_patch, **rls_xy_patch},
    }

    res = run_batch(candidates, LEVELS, FULL_DEV_SEEDS, max_workers=8)

    l1_pass = [
        k for k in candidates
        if res[k]["l1_showcase"]["summary"]["full"] == len(FULL_DEV_SEEDS)
        and res[k]["l1_showcase"]["summary"]["drops"] == 0
        and res[k]["l1_showcase"]["summary"]["collisions"] == 0
        and res[k]["l1_showcase"]["summary"]["limit_violations"] == 0
    ]
    print(f"\n=== L1 30/30 Zero-Violation Gate Passing ({len(l1_pass)}/{len(candidates)}): {l1_pass} ===", flush=True)

    # Balanced selection gate:
    # 1) L1 30/30 zero-violation
    # 2) Balanced non-degradation: both l2_mild >= R028_l2 (7) and l3_vision_mild >= 8 preferred
    # 3) Total full across (l2_mild, l3_vision_mild, l3_vision_moderate) -> total mean_clean -> -coll -> -viol
    r028_l2 = res["R028 Final"]["l2_mild"]["summary"]["full"]
    def gate_score(k: str) -> tuple:
        dist = ("l2_mild", "l3_vision_mild", "l3_vision_moderate")
        s2 = res[k]["l2_mild"]["summary"]["full"]
        s3 = res[k]["l3_vision_mild"]["summary"]["full"]
        balanced_ok = int(s2 >= r028_l2 and s3 >= 8)
        full = sum(res[k][l]["summary"]["full"] for l in dist)
        clean = sum(res[k][l]["summary"]["mean_clean"] for l in dist)
        coll = sum(res[k][l]["summary"]["collisions"] for l in dist)
        drops = sum(res[k][l]["summary"]["drops"] for l in dist)
        viol = sum(res[k][l]["summary"]["limit_violations"] for l in dist)
        med = sum(res[k][l]["summary"]["median_steps"] for l in dist)
        return (balanced_ok, full, round(clean, 2), -(coll + drops), -viol, round(med, 2))

    r029_pool = [k for k in l1_pass if k not in ("R027 Final", "R028 Final")]
    ranked_r029 = sorted(r029_pool, key=gate_score, reverse=True)
    best_name = ranked_r029[0]
    best_cfg = candidates[best_name]

    print("\n=== 30-Seed (20-49) Orthogonal Ablation Summary ===", flush=True)
    for k in candidates:
        gate_ok = "PASS" if k in l1_pass else "FAIL"
        dist = ("l2_mild", "l3_vision_mild", "l3_vision_moderate")
        tot_full = sum(res[k][l]["summary"]["full"] for l in dist)
        tot_clean = sum(res[k][l]["summary"]["mean_clean"] for l in dist)
        tot_coll = sum(res[k][l]["summary"]["collisions"] for l in dist)
        tot_drop = sum(res[k][l]["summary"]["drops"] for l in dist)
        tot_viol = sum(res[k][l]["summary"]["limit_violations"] for l in dist)
        s1 = res[k]["l1_showcase"]["summary"]
        s2 = res[k]["l2_mild"]["summary"]
        s3 = res[k]["l3_vision_mild"]["summary"]
        m3 = res[k]["l3_vision_moderate"]["summary"]
        print(
            f"  [{gate_ok}] {k:23s} | L1={s1['full']}/30 wf={s1['wrist_peak']:.3f} | "
            f"SUM full={tot_full:2d}/90 clean={tot_clean:5.1f} drop={tot_drop:2d} coll={tot_coll:2d} viol={tot_viol:2d} | "
            f"L2m={s2['full']}/30({s2['mean_clean']:5.1f},c={s2['collisions']:2d},wf={s2['wrist_peak']:.3f}) | "
            f"L3m={s3['full']}/30({s3['mean_clean']:5.1f},c={s3['collisions']:2d},wf={s3['wrist_peak']:.3f}) | "
            f"L3mod={m3['full']}/30({m3['mean_clean']:4.1f},wf={m3['wrist_peak']:.3f})",
            flush=True,
        )

    print(f"\n>>> BALANCED AUTO-GATED R029 FINAL: {best_name} (score={gate_score(best_name)}) <<<", flush=True)

    summary_table = {k: {lvl: res[k][lvl]["summary"] for lvl in LEVELS} for k in candidates}
    (OUT_DIR / "ablation_dev30.json").write_text(
        json.dumps({"l1_passing": l1_pass, "ranked_r029": ranked_r029, "best_name": best_name, "summary": summary_table}, indent=2),
        encoding="utf-8",
    )
    (OUT_DIR / "selected_r029_final.json").write_text(
        json.dumps({"name": best_name, "config": best_cfg, "dev30_score": list(gate_score(best_name)), "dev30_summary": summary_table[best_name]}, indent=2),
        encoding="utf-8",
    )
    sweet_best = "R029_Sweet102 + Dec" if gate_score("R029_Sweet102 + Dec") >= gate_score("R029_Sweet100 + Dec") else "R029_Sweet100 + Dec"
    (OUT_DIR / "selected_r029_sweet_cradle.json").write_text(
        json.dumps({"name": sweet_best, "config": candidates[sweet_best], "dev30_summary": summary_table[sweet_best]}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
