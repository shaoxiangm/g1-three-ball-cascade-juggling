"""Module A+B (R029): Fast 30-39 sweep for Decoupled Filter, Edge Wrist Limit Buffer, and EdgeRecenter."""

import json
from pathlib import Path

from experiments.r026_common import FAST_SEEDS, LEVELS, run_batch, score_disturbed


OUT_DIR = Path("results/g1_r029_edge_recenter_sweetspot")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r028_final = json.loads(Path("results/g1_r028_deep_cradle_mod_filter/selected_r028_final.json").read_text(encoding="utf-8"))["config"]

    mod_a_base = {
        **r028_final,
        "decoupled_vision_filter": True,
        "l2_catch_limit": 0.10928,
    }
    mod_a_buf1 = {
        **mod_a_base,
        "load_orient_relax_s": 0.08,
        "wrist_margin_relax_band": 0.13,
        "wrist_margin_relax_max": 0.90,
    }
    mod_a_buf2 = {
        **mod_a_base,
        "load_orient_relax_s": 0.10,
        "wrist_margin_relax_band": 0.15,
        "wrist_margin_relax_max": 0.92,
    }
    mod_a_cl106 = {
        **mod_a_buf1,
        "catch_limit": 0.106,
    }

    er_configs = {
        "er_k35_db18": {"edge_recenter": True, "edge_recenter_deadband_m": 0.018, "edge_recenter_keep_x": 0.35, "edge_recenter_keep_y": 0.35, "edge_recenter_max_shift_x": 0.032, "edge_recenter_max_outer_y": 0.032, "edge_recenter_max_inward_y": 0.0, "edge_recenter_low_ratio": 0.65},
        "er_k45_db18": {"edge_recenter": True, "edge_recenter_deadband_m": 0.018, "edge_recenter_keep_x": 0.45, "edge_recenter_keep_y": 0.45, "edge_recenter_max_shift_x": 0.038, "edge_recenter_max_outer_y": 0.038, "edge_recenter_max_inward_y": 0.0, "edge_recenter_low_ratio": 0.70},
        "er_k50_db22": {"edge_recenter": True, "edge_recenter_deadband_m": 0.022, "edge_recenter_keep_x": 0.50, "edge_recenter_keep_y": 0.50, "edge_recenter_max_shift_x": 0.042, "edge_recenter_max_outer_y": 0.042, "edge_recenter_max_inward_y": 0.0, "edge_recenter_low_ratio": 0.75},
        "er_k30_db16_in06": {"edge_recenter": True, "edge_recenter_deadband_m": 0.016, "edge_recenter_keep_x": 0.30, "edge_recenter_keep_y": 0.30, "edge_recenter_max_shift_x": 0.030, "edge_recenter_max_outer_y": 0.030, "edge_recenter_max_inward_y": 0.006, "edge_recenter_low_ratio": 0.60},
    }

    candidates = {
        "ModA_Decoupled": mod_a_base,
        "ModA_Buf1": mod_a_buf1,
        "ModA_Buf2": mod_a_buf2,
        "ModA_Buf1_cl106": mod_a_cl106,
        **{f"ModA_{k}": {**mod_a_base, **v} for k, v in er_configs.items()},
        **{f"Buf1_{k}": {**mod_a_buf1, **v} for k, v in er_configs.items()},
    }

    res = run_batch(candidates, LEVELS, FAST_SEEDS, max_workers=8)
    l1_ok = [
        k for k in candidates
        if res[k]["l1_showcase"]["summary"]["full"] == len(FAST_SEEDS)
        and res[k]["l1_showcase"]["summary"]["limit_violations"] == 0
    ]
    print(f"\nL1 10/10 passing ({len(l1_ok)}/{len(candidates)}): {l1_ok}", flush=True)
    ranked = sorted(l1_ok if l1_ok else list(candidates.keys()), key=lambda k: score_disturbed(res[k]), reverse=True)
    for k in ranked:
        s2 = res[k]["l2_mild"]["summary"]
        s3 = res[k]["l3_vision_mild"]["summary"]
        m3 = res[k]["l3_vision_moderate"]["summary"]
        tot = s2["full"] + s3["full"] + m3["full"]
        col = s2["collisions"] + s3["collisions"] + m3["collisions"]
        print(
            f"  {k:22s} tot={tot:2d}/30 coll={col:2d} | "
            f"L2m={s2['full']}/10({s2['mean_clean']:5.1f},wf={s2['wrist_peak']:.3f}) | "
            f"L3m={s3['full']}/10({s3['mean_clean']:5.1f},wf={s3['wrist_peak']:.3f}) | "
            f"L3mod={m3['full']}/10({m3['mean_clean']:5.1f},wf={m3['wrist_peak']:.3f})",
            flush=True,
        )

    (OUT_DIR / "ab_sweep_fast.json").write_text(
        json.dumps({
            "ranked": ranked,
            "configs": {k: candidates[k] for k in ranked},
            "fast_summary": {k: {lvl: res[k][lvl]["summary"] for lvl in res[k]} for k in ranked},
        }, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
