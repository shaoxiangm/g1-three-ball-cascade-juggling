"""R027 refined fast sweep (seeds 30-39): soft-ramp FingerCradle & two-stage ScoopStart dX + dt/dT."""

import json
from pathlib import Path

from experiments.r026_common import (
    FAST_SEEDS,
    LEVELS,
    load_softbase_config,
    run_batch,
    score_disturbed,
)


def build_sweep_candidates() -> dict[str, dict]:
    base = load_softbase_config()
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
    fc_im42_th34 = {
        **fc_clone,
        "finger_cradle_thumb": 0.34,
        "finger_cradle_thumb2_scale": 0.30,
        "finger_cradle_im": 0.42,
        "finger_open_lead_s": 0.050,
    }
    fc_im48_th36 = {
        **fc_clone,
        "finger_cradle_thumb": 0.36,
        "finger_cradle_thumb2_scale": 0.36,
        "finger_cradle_im": 0.48,
        "finger_open_lead_s": 0.052,
    }
    fc_im38_th35_early = {
        **fc_clone,
        "finger_cradle_thumb": 0.35,
        "finger_cradle_thumb2_scale": 0.32,
        "finger_cradle_im": 0.38,
        "finger_close_delay_s": 0.015,
        "finger_close_dur_s": 0.060,
        "finger_open_lead_s": 0.050,
    }
    fc_th38_im40_soft = {
        **fc_clone,
        "finger_cradle_thumb": 0.38,
        "finger_cradle_thumb2_scale": 0.42,
        "finger_cradle_im": 0.40,
        "finger_cradle_kp": 2.40,
        "finger_cradle_kv": 0.090,
        "finger_open_lead_s": 0.052,
    }
    sc_two_stage_16 = {
        **base,
        "scoop_anticoll_enable": True,
        "scoop_dx_only": True,
        "anticoll_enable": True,
        "anticoll_use_eff_model": True,
        "anticoll_dx_m": 0.016,
        "anticoll_dx_step_m": 0.016,
        "anticoll_dx_weight": 0.8,
        "anticoll_dy_inward_m": 0.0,
        "anticoll_safe_trigger_m": 0.106,
        "anticoll_target_clear_m": 0.106,
        "anticoll_dt_flight_min_s": -0.075,
        "anticoll_dt_flight_max_s": 0.0,
        "anticoll_return_min_s": 0.165,
        "anticoll_reg_weight": 0.07,
    }
    sc_two_stage_22 = {
        **sc_two_stage_16,
        "anticoll_dx_m": 0.022,
        "anticoll_dx_step_m": 0.011,
        "anticoll_dx_weight": 1.0,
    }
    sc_dx24_only = {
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
    combo_clone_r026 = {**r026_ac, **{k: v for k, v in fc_clone.items() if k.startswith("finger_")}}
    combo_im42_sc16 = {**sc_two_stage_16, **{k: v for k, v in fc_im42_th34.items() if k.startswith("finger_")}}
    return {
        "fc_clone": fc_clone,
        "fc_im42_th34": fc_im42_th34,
        "fc_im48_th36": fc_im48_th36,
        "fc_im38_th35_early": fc_im38_th35_early,
        "fc_th38_im40_soft": fc_th38_im40_soft,
        "sc_two_stage_16": sc_two_stage_16,
        "sc_two_stage_22": sc_two_stage_22,
        "sc_dx24_only": sc_dx24_only,
        "r026_ac": r026_ac,
        "combo_clone_r026": combo_clone_r026,
        "combo_im42_sc16": combo_im42_sc16,
    }


def main():
    out_dir = Path("results/g1_r027_dex3_cradle_scoop_dx")
    out_dir.mkdir(parents=True, exist_ok=True)
    cands = build_sweep_candidates()
    print("=== R027 Refined Fast Sweep (seeds 30-39) ===", flush=True)
    res = run_batch(cands, LEVELS, FAST_SEEDS, max_workers=8)
    (out_dir / "stage23_refined_30_39.json").write_text(
        json.dumps({"seeds": FAST_SEEDS, "candidates": cands, "results": res}, indent=2),
        encoding="utf-8",
    )

    l1_pass = [
        n for n, m in res.items()
        if m["l1_showcase"]["summary"]["full"] == len(FAST_SEEDS)
        and m["l1_showcase"]["summary"]["limit_violations"] == 0
    ]
    ranked = sorted(l1_pass, key=lambda n: score_disturbed(res[n]), reverse=True)
    print("\n=== Ranked L1-passing R027 Refined (30-39) ===", flush=True)
    for n in ranked:
        m = res[n]
        s_str = " | ".join(
            f"{l}: {m[l]['summary']['full']}/10 clean={m[l]['summary']['mean_clean']:.1f} "
            f"coll={m[l]['summary']['collisions']} drop={m[l]['summary']['drops']} wf={m[l]['summary']['wrist_peak']:.3f}"
            for l in ("l2_mild", "l3_vision_mild", "l3_vision_moderate")
        )
        print(f"  {n:20s} score={score_disturbed(m)} :: {s_str}", flush=True)


if __name__ == "__main__":
    main()
