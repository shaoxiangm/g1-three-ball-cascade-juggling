"""R026 quick final-param check (seeds 30-39) before full 30-seed (20-49) orthogonal ablation."""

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
    eff_dt_dT_106 = {
        **base,
        "anticoll_enable": True,
        "anticoll_use_eff_model": True,
        "anticoll_dx_m": 0.0,
        "anticoll_dy_inward_m": 0.0,
        "anticoll_safe_trigger_m": 0.106,
        "anticoll_target_clear_m": 0.106,
        "anticoll_dt_flight_min_s": -0.060,
        "anticoll_dt_flight_max_s": 0.0,
        "anticoll_reg_weight": 0.10,
    }
    eff_dt_dT_ret165 = {
        **eff_dt_dT_106,
        "anticoll_return_min_s": 0.165,
        "anticoll_dt_flight_min_s": -0.075,
        "anticoll_reg_weight": 0.07,
    }
    eff_dt_dT_110_ret165 = {
        **eff_dt_dT_ret165,
        "anticoll_safe_trigger_m": 0.110,
        "anticoll_target_clear_m": 0.108,
    }
    eff_tiny_dx12 = {
        **eff_dt_dT_ret165,
        "anticoll_dx_m": 0.012,
        "anticoll_replan_load": False,
        "anticoll_dx_weight": 4.0,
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
    combo_eff_rc_sub = {**eff_dt_dT_ret165, **{k: v for k, v in rc_subtle.items() if k.startswith("relay_")}}
    return {
        "eff_dt_dT_106": eff_dt_dT_106,
        "eff_dt_dT_ret165": eff_dt_dT_ret165,
        "eff_dt_dT_110_ret165": eff_dt_dT_110_ret165,
        "eff_tiny_dx12": eff_tiny_dx12,
        "rc_subtle": rc_subtle,
        "combo_eff_rc_sub": combo_eff_rc_sub,
    }


def main():
    out_dir = Path("results/g1_r026_anticollision_relay")
    out_dir.mkdir(parents=True, exist_ok=True)
    cands = build_sweep_candidates()
    print("=== R026 Final-Param Check (seeds 30-39) ===", flush=True)
    res = run_batch(cands, LEVELS, FAST_SEEDS, max_workers=8)
    (out_dir / "stage23_finalparam_30_39.json").write_text(
        json.dumps({"seeds": FAST_SEEDS, "candidates": cands, "results": res}, indent=2),
        encoding="utf-8",
    )
    l1_pass = [
        n for n, m in res.items()
        if m["l1_showcase"]["summary"]["full"] == len(FAST_SEEDS)
        and m["l1_showcase"]["summary"]["limit_violations"] == 0
    ]
    ranked = sorted(l1_pass, key=lambda n: score_disturbed(res[n]), reverse=True)
    print("\n=== Ranked L1-passing (30-39) ===", flush=True)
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
