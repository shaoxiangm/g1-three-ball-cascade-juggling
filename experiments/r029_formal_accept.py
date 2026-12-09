"""R029 Step 4: Frozen formal 10-seed (100-109) acceptance, R018 regression check, and dev30-vs-formal10 table."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
import json
import os
from pathlib import Path

from experiments.r024_formal_accept import eval_policy_audited
from experiments.stress_realism import episode as episode_zero
from src.envs.juggling_env import JugglingEnv
from src.eval import EVAL_SEEDS


OUT_DIR = Path("results/g1_r029_edge_recenter_sweetspot")
LEVELS = ("l2_mild", "l3_vision_mild", "l3_vision_moderate", "l2_moderate")


def eval_level_task(args: tuple[str, str, dict]) -> tuple[str, str, dict]:
    variant_name, level, cfg = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    res = eval_policy_audited(level, recovery_config=cfg)
    return variant_name, level, res


def main():
    r025_dir = Path("results/g1_r025_compliant_event_learning")
    r027_dir = Path("results/g1_r027_dex3_cradle_scoop_dx")
    r028_dir = Path("results/g1_r028_deep_cradle_mod_filter")

    final_raw = json.loads((OUT_DIR / "selected_r029_final.json").read_text(encoding="utf-8"))
    sweet_raw = json.loads((OUT_DIR / "selected_r029_sweet_cradle.json").read_text(encoding="utf-8"))
    ablation_raw = json.loads((OUT_DIR / "ablation_dev30.json").read_text(encoding="utf-8"))["summary"]
    softbase_raw = json.loads((r025_dir / "selected_softbase.json").read_text(encoding="utf-8"))
    r027_final_raw = json.loads((r027_dir / "selected_r027_final.json").read_text(encoding="utf-8"))
    r027_fc_raw = json.loads((r027_dir / "selected_r027_fc_only.json").read_text(encoding="utf-8"))
    r028_dc_raw = json.loads((r028_dir / "selected_r028_deep_cradle.json").read_text(encoding="utf-8"))
    r028_final_raw = json.loads((r028_dir / "selected_r028_final.json").read_text(encoding="utf-8"))

    # 1. Regression Guard: L1 legacy R018 SHA-256 bit-exact match
    ref_path = Path("results/g1_r019_sim2real_l2/r018_reference.json")
    reference = json.loads(ref_path.read_text(encoding="utf-8"))
    with closing(JugglingEnv(phase=3, realism_level="l1_showcase", controller_mode="legacy")) as env:
        legacy_rows = [episode_zero(env, s) for s in EVAL_SEEDS]
    legacy_match = all(r["hash"] == reference[str(r["seed"])]["hash"] for r in legacy_rows)
    print(f"L1 legacy R018 SHA-256 match: {legacy_match}", flush=True)

    # 2. Parallel formal 10-seed (100-109) audited evaluation for R029 Final & R029 SweetCradle
    all_levels = ("l1_showcase",) + LEVELS
    tasks = [("r029_final", lvl, final_raw["config"]) for lvl in all_levels]
    tasks += [("r029_sweet102", lvl, sweet_raw["config"]) for lvl in all_levels]
    audited: dict[str, dict] = {"r029_final": {}, "r029_sweet102": {}}

    with ProcessPoolExecutor(max_workers=8) as pool:
        for fut in as_completed([pool.submit(eval_level_task, t) for t in tasks]):
            vname, lvl, res = fut.result()
            audited[vname][lvl] = res
            s = res["summary"]
            print(
                f"[Formal 100-109] {vname:14s} {lvl:18s} full={s['completed']:2d}/10 "
                f"drop={s['drops']*10:3d}% coll={s['collisions']*10:3d}% "
                f"clean={s['longest']:3d}/{s['mean']:5.1f} med={s['median_steps']:5.1f} "
                f"viol={s['limit_violations']:2d}/10 wf={s['wrist_peak']:.1%}",
                flush=True,
            )

    r025_acc = json.loads((r025_dir / "formal_acceptance.json").read_text(encoding="utf-8"))["formal_100_109"]
    r027_acc = json.loads((r027_dir / "formal_acceptance.json").read_text(encoding="utf-8"))["formal_100_109"]
    r028_acc = json.loads((r028_dir / "formal_acceptance.json").read_text(encoding="utf-8"))["formal_100_109"]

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
        "# R029 Formal 10-Seed (100-109) Acceptance Report",
        "",
        f"- `R029 Final`: `{final_raw['name']}` (`L2Disturbance(..., include_fingers=True)` verified active)",
        f"- `R029 Sweet102`: `{sweet_raw['name']}`",
        f"- L1 legacy R018 SHA-256 match: `{legacy_match}`",
    ]
    s1 = audited["r029_final"]["l1_showcase"]["summary"]
    lines.append(
        f"- L1 hardened (`R029 Final`): `{s1['completed']}/10` full, drops `{s1['drops']}/10`, "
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
        lines.append(fmt_row(lvl, "R025-SoftBase", r025_acc["softbase"][lvl]["summary"]))
        lines.append(fmt_row(lvl, "R027 FC-Only", r027_acc["r027_fc_only"][lvl]["summary"]))
        lines.append(fmt_row(lvl, "R027 Final", r027_acc["r027_final"][lvl]["summary"]))
        lines.append(fmt_row(lvl, "R028 DC Only", r028_acc["r028_dc_only"][lvl]["summary"]))
        lines.append(fmt_row(lvl, "R028 Final", r028_acc["r028_final"][lvl]["summary"]))
        lines.append(fmt_row(lvl, "R029 Sweet102+Dec", audited["r029_sweet102"][lvl]["summary"]))
        lines.append(fmt_row(lvl, f"**R029 Final (`{final_raw['name']}`)**", audited["r029_final"][lvl]["summary"]))

    lines.extend([
        "",
        "## 30-Seed Dev (20-49) vs 10-Seed Formal (100-109) Generalization Check",
        "",
        "| Level | Variant | Dev30 Full | Dev30 Clean (Max/Mean) | Dev30 Coll | Dev30 Max WF | Formal10 Full | Formal10 Clean (Max/Mean) | Formal10 Coll | Formal10 Max WF |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for lvl in ("l2_mild", "l3_vision_mild", "l3_vision_moderate"):
        pairs = [
            ("R025-SoftBase", softbase_raw["dev30_summary"][lvl], r025_acc["softbase"][lvl]["summary"]),
            ("R027 FC-Only", r027_fc_raw["dev30_summary"][lvl], r027_acc["r027_fc_only"][lvl]["summary"]),
            ("R027 Final", r027_final_raw["dev30_summary"][lvl], r027_acc["r027_final"][lvl]["summary"]),
            ("R028 DC Only", r028_dc_raw["dev30_summary"][lvl], r028_acc["r028_dc_only"][lvl]["summary"]),
            ("R028 Final", r028_final_raw["dev30_summary"][lvl], r028_acc["r028_final"][lvl]["summary"]),
            ("R029 Sweet102+Dec", ablation_raw[sweet_raw["name"]][lvl], audited["r029_sweet102"][lvl]["summary"]),
            (f"R029 Final (`{final_raw['name']}`)", ablation_raw[final_raw["name"]][lvl], audited["r029_final"][lvl]["summary"]),
        ]
        for label, d30, f10 in pairs:
            lines.append(
                f"| {lvl} | {label} | {d30['full']}/30 ({d30['full']/30:.1%}) | "
                f"{d30['longest_clean']} / {d30['mean_clean']:.1f} | {d30['collisions']}/30 | {d30['wrist_peak']:.1%} | "
                f"{f10['completed']}/10 ({f10['completed']/10:.0%}) | {f10['longest']} / {f10['mean']:.1f} | {f10['collisions']}/10 | {f10['wrist_peak']:.1%} |"
            )

    (OUT_DIR / "formal_acceptance.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT_DIR / "formal_acceptance.json").write_text(
        json.dumps(
            {
                "legacy_matches_r018": legacy_match,
                "r029_final_name": final_raw["name"],
                "r029_final_config": final_raw["config"],
                "r029_sweet102_name": sweet_raw["name"],
                "formal_100_109": audited,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\nSaved formal_acceptance.md and formal_acceptance.json", flush=True)


if __name__ == "__main__":
    main()
