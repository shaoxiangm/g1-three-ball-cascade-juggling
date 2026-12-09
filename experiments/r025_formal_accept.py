"""R025 Stage 3: Frozen formal 10-seed (100-109) acceptance, regression suite, and dev30-vs-formal10 report."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
import json
import os
from pathlib import Path

import numpy as np

from experiments.r024_formal_accept import eval_policy_audited
from experiments.stress_realism import episode as episode_zero
from src.envs.juggling_env import JugglingEnv
from src.eval import EVAL_SEEDS

LEVELS = ("l2_mild", "l3_vision_mild", "l3_vision_moderate", "l2_moderate")


def eval_level_task(args: tuple[str, str, dict]) -> tuple[str, str, dict]:
    variant_name, level, cfg = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    res = eval_policy_audited(level, recovery_config=cfg)
    return variant_name, level, res


def main():
    out_dir = Path("results/g1_r025_compliant_event_learning")
    softbase_raw = json.loads((out_dir / "selected_softbase.json").read_text(encoding="utf-8"))
    track_a_raw = json.loads((out_dir / "selected_track_a.json").read_text(encoding="utf-8"))
    final_raw = json.loads((out_dir / "selected_r025_final.json").read_text(encoding="utf-8"))

    softbase_cfg = softbase_raw["config"]
    final_cfg = final_raw["config"]

    # 1. Regression Guard: L1 legacy R018 SHA-256 bit-exact match
    ref_path = Path("results/g1_r019_sim2real_l2/r018_reference.json")
    reference = json.loads(ref_path.read_text(encoding="utf-8"))
    with closing(JugglingEnv(phase=3, realism_level="l1_showcase", controller_mode="legacy")) as env:
        legacy_rows = [episode_zero(env, s) for s in EVAL_SEEDS]
    legacy_match = all(r["hash"] == reference[str(r["seed"])]["hash"] for r in legacy_rows)
    print(f"L1 legacy R018 SHA-256 match: {legacy_match}", flush=True)

    # 2. Parallel formal 10-seed (100-109) audited evaluation for L1 hardened + 4 disturbed levels
    all_levels = ("l1_showcase",) + LEVELS
    tasks = [
        ("softbase", lvl, softbase_cfg) for lvl in all_levels
    ] + [
        ("r025_final", lvl, final_cfg) for lvl in all_levels
    ]
    audited: dict[str, dict] = {"softbase": {}, "r025_final": {}}
    with ProcessPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(eval_level_task, t) for t in tasks]
        for fut in as_completed(futs):
            vname, lvl, res = fut.result()
            audited[vname][lvl] = res
            s = res["summary"]
            print(
                f"[Formal 100-109] {vname:10s} {lvl:18s} full={s['completed']:2d}/10 "
                f"drop={s['drops']*10:3d}% coll={s['collisions']*10:3d}% "
                f"clean={s['longest']:3d}/{s['mean']:5.1f} med={s['median_steps']:5.1f} "
                f"viol={s['limit_violations']:2d}/10 wf={s['wrist_peak']:.1%}",
                flush=True,
            )

    # 3. Load historical R019/R020, R023, R024 formal baselines
    r022_cmp = json.loads(Path("results/g1_r022_sim2real_recovery/comparison.json").read_text(encoding="utf-8"))
    r023_cmp = json.loads(Path("results/g1_r023_arch_recovery/comparison.json").read_text(encoding="utf-8"))
    r024_acc = json.loads(Path("results/g1_r024_parallel_rl_recovery/formal_acceptance.json").read_text(encoding="utf-8"))

    # Also build dev30 summaries for generalization table
    r024_dev30_raw = json.loads((out_dir / "stage1_dev30_20_49.json").read_text(encoding="utf-8"))["results"]["r024_dwell24_open"]

    def fmt_row(lvl: str, label: str, s: dict) -> str:
        full = s.get("completed", s.get("full", 0))
        n = s.get("n", 10)
        drops = s.get("drops", 0)
        colls = s.get("collisions", 0)
        longest = s.get("longest", s.get("longest_clean", 0))
        mean_c = s.get("mean", s.get("mean_clean", 0.0))
        med = s.get("median_steps", 0.0)
        viol = s.get("limit_violations", 0)
        wp = s.get("wrist_peak", 0.0)
        return (
            f"| {lvl} | {label} | {full}/{n} | {100*drops/n:.0f}% | {100*colls/n:.0f}% | "
            f"{longest} / {mean_c:.1f} | {med:.1f} | {viol}/{n} | {wp:.1%} |"
        )

    lines = [
        "# R025 Formal 10-Seed (100-109) Acceptance Report",
        "",
        f"- `R025-SoftBase`: `{softbase_raw['name']}`",
        f"- `R025 Final`: `{final_raw['name']}` (Stage 1 + Track A `{track_a_raw['name']}` + Track B symmetric event residuals)",
        f"- L1 legacy R018 SHA-256 match: `{legacy_match}`",
    ]
    for label, vkey in [("R025-SoftBase", "softbase"), ("R025 Final", "r025_final")]:
        s1 = audited[vkey]["l1_showcase"]["summary"]
        lines.append(
            f"- L1 hardened ({label}): `{s1['completed']}/10` full, drops `{s1['drops']}/10`, "
            f"collisions `{s1['collisions']}/10`, clean `{s1['longest']}/{s1['mean']:.1f}`, "
            f"viol `{s1['limit_violations']}/10`, wrist peak `{s1['wrist_peak']:.1%}`"
        )
    lines.extend([
        "",
        "## Formal 10-Seed (100-109) Evolution Table",
        "",
        "| Level | Variant | Full 500 | Drop rate | Collision rate | Longest / Mean clean | Median steps | Violating eps | Wrist peak |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for lvl in LEVELS:
        leg_sum = r022_cmp["r021"][lvl]["legacy"]["summary"]
        leg_saf = r022_cmp["historical_safety"]["legacy"][lvl]["summary"]
        leg_s = {**leg_sum, **leg_saf}
        r023_s = {**r023_cmp[lvl]["summary"], **r023_cmp[lvl]["safety"]}
        r024_b_s = r024_acc["levels"][lvl]["r024_base"]["summary"]
        r024_p_s = r024_acc["levels"][lvl]["r024_ppo"]["summary"]
        sb_s = audited["softbase"][lvl]["summary"]
        fn_s = audited["r025_final"][lvl]["summary"]
        leg_name = "R019 legacy" if lvl.startswith("l2_") else "R020 legacy"
        lines.append(fmt_row(lvl, leg_name, leg_s))
        lines.append(fmt_row(lvl, "R023 hardened", r023_s))
        lines.append(fmt_row(lvl, "R024 `dwell24_open`", r024_b_s))
        lines.append(fmt_row(lvl, "R024 Zero-Init PPO", r024_p_s))
        lines.append(fmt_row(lvl, "**R025-SoftBase (Stage 1)**", sb_s))
        lines.append(fmt_row(lvl, "**R025 Final (Stage 1+A+B)**", fn_s))

    lines.extend([
        "",
        "## 30-Seed Dev (20-49) vs 10-Seed Formal (100-109) Generalization Check",
        "",
        "| Level | Variant | Dev30 Full | Dev30 Clean (Max/Mean) | Dev30 Mean/Max WF | Formal10 Full | Formal10 Clean (Max/Mean) | Formal10 Max WF |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for lvl in ("l2_mild", "l3_vision_mild", "l3_vision_moderate"):
        pairs = [
            ("R024 `dwell24_open`", r024_dev30_raw[lvl]["summary"], r024_acc["levels"][lvl]["r024_base"]["summary"]),
            ("R025-SoftBase", softbase_raw["dev30_summary"][lvl], audited["softbase"][lvl]["summary"]),
            ("R025 Final", final_raw["dev30_summary"][lvl], audited["r025_final"][lvl]["summary"]),
        ]
        for label, d30, f10 in pairs:
            lines.append(
                f"| {lvl} | {label} | {d30['full']}/30 ({d30['full']/30:.1%}) | "
                f"{d30['longest_clean']} / {d30['mean_clean']:.1f} | {d30['mean_wrist_peak']:.1%} / {d30['wrist_peak']:.1%} | "
                f"{f10['completed']}/10 ({f10['completed']/10:.0%}) | {f10['longest']} / {f10['mean']:.1f} | {f10['wrist_peak']:.1%} |"
            )

    md_text = "\n".join(lines) + "\n"
    (out_dir / "formal_acceptance.md").write_text(md_text, encoding="utf-8")
    (out_dir / "formal_acceptance.json").write_text(
        json.dumps(
            {
                "legacy_matches_r018": legacy_match,
                "softbase_name": softbase_raw["name"],
                "softbase_config": softbase_cfg,
                "r025_final_name": final_raw["name"],
                "r025_final_config": final_cfg,
                "formal_100_109": audited,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\nSaved formal_acceptance.md and formal_acceptance.json", flush=True)


if __name__ == "__main__":
    main()
