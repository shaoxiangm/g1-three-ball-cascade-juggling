"""Step 2 (R028): Moderate wrist-spike suppression sweep with catch_limit & fps-adaptive smoothing."""

import json
from pathlib import Path

from experiments.r026_common import FAST_SEEDS, FULL_DEV_SEEDS, run_batch


OUT_DIR = Path("results/g1_r028_deep_cradle_mod_filter")
CALIBRATED_PATH = OUT_DIR / "calibrated_deep_cradle.json"
SWEEP_LEVELS = ("l1_showcase", "l2_mild", "l3_vision_mild", "l3_vision_moderate", "l2_moderate")


def main():
    cal = dict(json.loads(CALIBRATED_PATH.read_text(encoding="utf-8"))["config"])

    base_a = {
        **cal,
        "catch_wrist_filter_wn": 30.0, "catch_wrist_acc_limit": 36.0,
        "wrist_filter_wn": 34.0, "wrist_acc_limit": 46.0,
        "catch_ref_filter_wn": 36.0, "catch_ref_acc_limit": 22.0,
        "catch_only_wrist_lead": True, "wrist_lead_scale": 0.70,
        "catch_limit": 0.104,
    }
    base_b = {
        **cal,
        "catch_wrist_filter_wn": 32.0, "catch_wrist_acc_limit": 42.0,
        "wrist_filter_wn": 34.0, "wrist_acc_limit": 46.0,
        "catch_ref_filter_wn": 38.0, "catch_ref_acc_limit": 24.0,
        "ref_filter_wn": 34.0, "ref_acc_limit": 20.0,
        "catch_only_wrist_lead": True, "wrist_lead_scale": 0.75,
        "catch_limit": 0.104,
    }

    candidates = {
        "a_cl104": base_a,
        "b_cl104": base_b,
        "b_cl102_wl72": {**base_b, "catch_limit": 0.102, "wrist_lead_scale": 0.72},
        "a_fps_m1": {
            **base_a, "mod_fps_filter": True, "mod_catch_limit": 0.098,
            "mod_catch_ref_wn": 28.0, "mod_catch_wrist_wn": 30.0, "mod_catch_wrist_acc": 36.0,
            "mod_wrist_wn": 32.0, "mod_wrist_acc": 42.0, "mod_ref_wn": 30.0, "mod_wrist_lead_scale": 0.72,
        },
        "b_fps_m1": {
            **base_b, "mod_fps_filter": True, "mod_catch_limit": 0.098,
            "mod_catch_ref_wn": 30.0, "mod_catch_wrist_wn": 32.0, "mod_catch_wrist_acc": 38.0,
            "mod_wrist_wn": 32.0, "mod_wrist_acc": 42.0, "mod_ref_wn": 30.0, "mod_wrist_lead_scale": 0.72,
        },
        "b_fps_m2_soft": {
            **base_b, "mod_fps_filter": True, "mod_catch_limit": 0.094,
            "mod_catch_ref_wn": 26.0, "mod_catch_wrist_wn": 28.0, "mod_catch_wrist_acc": 34.0,
            "mod_wrist_wn": 28.0, "mod_wrist_acc": 38.0, "mod_ref_wn": 28.0, "mod_wrist_lead_scale": 0.65,
        },
        "b_fps_m3_cwa36": {
            **base_b, "mod_fps_filter": True, "mod_catch_limit": 0.100,
            "mod_catch_ref_wn": 32.0, "mod_catch_wrist_wn": 32.0, "mod_catch_wrist_acc": 36.0,
            "mod_wrist_wn": 32.0, "mod_wrist_acc": 40.0, "mod_ref_wn": 32.0, "mod_wrist_lead_scale": 0.75,
        },
        "b_cl104_cw32_no_rec": {
            **cal,
            "catch_wrist_filter_wn": 32.0, "catch_wrist_acc_limit": 42.0,
            "catch_ref_filter_wn": 34.0, "catch_ref_acc_limit": 22.0,
            "catch_limit": 0.104,
            "mod_fps_filter": True, "mod_catch_limit": 0.096,
            "mod_catch_ref_wn": 28.0, "mod_catch_wrist_wn": 32.0, "mod_catch_wrist_acc": 38.0,
            "mod_wrist_wn": 34.0, "mod_wrist_acc": 44.0, "mod_ref_wn": 32.0, "mod_wrist_lead_scale": 0.75,
        },
    }

    res = run_batch(candidates, SWEEP_LEVELS, FAST_SEEDS, max_workers=8)
    l1_ok = [
        k for k in candidates
        if res[k]["l1_showcase"]["summary"]["full"] == len(FAST_SEEDS)
        and res[k]["l1_showcase"]["summary"]["limit_violations"] == 0
    ]
    print(f"\nL1 10/10 passing candidates ({len(l1_ok)}/{len(candidates)}): {l1_ok}", flush=True)

    def rank_key(k: str) -> tuple:
        m3 = res[k]["l3_vision_moderate"]["summary"]
        m2 = res[k]["l2_moderate"]["summary"]
        l3 = res[k]["l3_vision_mild"]["summary"]
        l2 = res[k]["l2_mild"]["summary"]
        wf_mod = max(m3["wrist_peak"], m2["wrist_peak"])
        wf_mild = max(l3["wrist_peak"], l2["wrist_peak"])
        # Prioritize overall disturbed survival/clean cascade while respecting moderate wrist peak safety
        full_3 = l2["full"] + l3["full"] + m3["full"]
        clean_3 = l2["mean_clean"] + l3["mean_clean"] + m3["mean_clean"]
        viol_4 = l2["limit_violations"] + l3["limit_violations"] + m3["limit_violations"] + m2["limit_violations"]
        return (
            int(wf_mod <= 0.88),
            full_3,
            round(clean_3, 1),
            -viol_4,
            -round(max(wf_mod, wf_mild), 3),
        )

    ranked = sorted(l1_ok if l1_ok else list(candidates.keys()), key=rank_key, reverse=True)
    print("\nRanked ModFilter configs (fast 30-39):", flush=True)
    for k in ranked:
        s2 = res[k]["l2_mild"]["summary"]
        s3 = res[k]["l3_vision_mild"]["summary"]
        m3 = res[k]["l3_vision_moderate"]["summary"]
        m2 = res[k]["l2_moderate"]["summary"]
        print(
            f"  {k:20s} | L2m={s2['full']}/10({s2['mean_clean']:5.1f}) wf={s2['wrist_peak']:.3f} | "
            f"L3m={s3['full']}/10({s3['mean_clean']:5.1f}) wf={s3['wrist_peak']:.3f} | "
            f"L3mod={m3['full']}/10({m3['mean_clean']:5.1f},med={m3['median_steps']:4.1f}) wf={m3['wrist_peak']:.3f}({m3['mean_wrist_peak']:.3f}) | "
            f"L2mod={m2['full']}/10(med={m2['median_steps']:4.1f}) wf={m2['wrist_peak']:.3f}({m2['mean_wrist_peak']:.3f})",
            flush=True,
        )

    # Save top 2 (best overall + lowest mod wf if different)
    best_name = ranked[0]
    best_cfg = candidates[best_name]
    full_l1 = run_batch({best_name: best_cfg}, ("l1_showcase",), FULL_DEV_SEEDS, max_workers=8)
    out = {
        "best_name": best_name,
        "config": best_cfg,
        "alt_configs": {k: candidates[k] for k in ranked[:3]},
        "fast_summary": {k: {lvl: res[k][lvl]["summary"] for lvl in res[k]} for k in ranked},
        "full_dev_l1": full_l1[best_name]["l1_showcase"]["summary"],
    }
    out_path = OUT_DIR / "selected_mod_filter.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved best ModFilter ({best_name}) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
