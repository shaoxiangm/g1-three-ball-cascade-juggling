"""Step 3 (R028): Full 30-seed (20-49) orthogonal ablation and automatic L1-gated selection."""

import json
from pathlib import Path

from experiments.r026_common import FULL_DEV_SEEDS, LEVELS, run_batch, score_disturbed


OUT_DIR = Path("results/g1_r028_deep_cradle_mod_filter")


def main():
    r027_cfg = dict(
        json.loads(Path("results/g1_r027_dex3_cradle_scoop_dx/selected_r027_final.json").read_text(encoding="utf-8"))["config"]
    )
    dc_only_cfg = dict(json.loads((OUT_DIR / "calibrated_deep_cradle.json").read_text(encoding="utf-8"))["config"])
    step3_d = json.loads((OUT_DIR / "step3_tune_fast.json").read_text(encoding="utf-8"))["configs"]

    candidates = {
        "R027 Final": r027_cfg,
        "DeepCradle Only": dc_only_cfg,
        "DC + ModA": step3_d["ModA"],
        "DC + ModB": step3_d["ModB"],
        "DC + ModA + AC": step3_d["ModA_AC92"],
        "DC + ModB + AC": step3_d["ModB_AC92"],
        "DC + ModA + AC_dX": step3_d["ModA_AC92_dXthr"],
        "DC + ModA + AC + RLS_XY": step3_d["ModA_AC92_RLSxy"],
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

    # Gate ranking strictly follows R028 Step 3 spec:
    # sum(full across l2_mild, l3_vision_mild, l3_vision_moderate) -> sum(mean_clean) -> -coll -> -viol
    def gate_score(k: str) -> tuple:
        dist = ("l2_mild", "l3_vision_mild", "l3_vision_moderate")
        full = sum(res[k][l]["summary"]["full"] for l in dist)
        clean = sum(res[k][l]["summary"]["mean_clean"] for l in dist)
        coll = sum(res[k][l]["summary"]["collisions"] for l in dist)
        viol = sum(res[k][l]["summary"]["limit_violations"] for l in dist)
        med = sum(res[k][l]["summary"]["median_steps"] for l in dist)
        wf = max(res[k][l]["summary"]["wrist_peak"] for l in dist)
        return (full, round(clean, 2), -(coll + viol), -coll, -viol, round(med, 2), -round(wf, 3))

    r028_pool = [k for k in l1_pass if k != "R027 Final"]
    ranked_r028 = sorted(r028_pool, key=gate_score, reverse=True)
    best_name = ranked_r028[0]
    best_cfg = candidates[best_name]

    print("\n=== 30-Seed (20-49) Orthogonal Ablation Summary ===", flush=True)
    for k in candidates:
        gate_ok = "PASS" if k in l1_pass else "FAIL"
        dist = ("l2_mild", "l3_vision_mild", "l3_vision_moderate")
        tot_full = sum(res[k][l]["summary"]["full"] for l in dist)
        tot_clean = sum(res[k][l]["summary"]["mean_clean"] for l in dist)
        tot_coll = sum(res[k][l]["summary"]["collisions"] for l in dist)
        tot_viol = sum(res[k][l]["summary"]["limit_violations"] for l in dist)
        s1 = res[k]["l1_showcase"]["summary"]
        s2 = res[k]["l2_mild"]["summary"]
        s3 = res[k]["l3_vision_mild"]["summary"]
        m3 = res[k]["l3_vision_moderate"]["summary"]
        print(
            f"  [{gate_ok}] {k:24s} | L1={s1['full']}/30 wf={s1['wrist_peak']:.3f} | "
            f"SUM full={tot_full:2d}/90 clean={tot_clean:5.1f} coll={tot_coll:2d} viol={tot_viol:2d} | "
            f"L2m={s2['full']}/30({s2['mean_clean']:5.1f},wf={s2['wrist_peak']:.3f}) | "
            f"L3m={s3['full']}/30({s3['mean_clean']:5.1f},wf={s3['wrist_peak']:.3f}) | "
            f"L3mod={m3['full']}/30({m3['mean_clean']:4.1f},wf={m3['wrist_peak']:.3f})",
            flush=True,
        )

    print(f"\n>>> AUTO-GATED R028 FINAL: {best_name} (score={gate_score(best_name)}) <<<", flush=True)

    summary_table = {k: {lvl: res[k][lvl]["summary"] for lvl in LEVELS} for k in candidates}
    (OUT_DIR / "ablation_dev30.json").write_text(
        json.dumps({"l1_passing": l1_pass, "ranked_r028": ranked_r028, "best_name": best_name, "summary": summary_table}, indent=2),
        encoding="utf-8",
    )
    (OUT_DIR / "selected_r028_final.json").write_text(
        json.dumps({"name": best_name, "config": best_cfg, "dev30_score": list(gate_score(best_name)), "dev30_summary": summary_table[best_name]}, indent=2),
        encoding="utf-8",
    )
    # Also save DeepCradle + ModFilter snapshot if needed cleanly
    (OUT_DIR / "selected_r028_deep_cradle.json").write_text(
        json.dumps({"name": "DeepCradle Only", "config": dc_only_cfg, "dev30_summary": summary_table["DeepCradle Only"]}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
