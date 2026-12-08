"""Compare legacy and hardened Phase 3 control on paired zero-residual seeds."""

import argparse
from contextlib import closing
import json
from pathlib import Path

from experiments.diagnose_hardening import SEEDS, trace
from experiments.stress_realism import episode, summarize
from src.envs.juggling_env import JugglingEnv

PANELS = ("l1_showcase", "l2_mild", "l2_moderate", "l3_vision_mild", "l3_vision_moderate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    out = args.results / "g1_r021_sim2real_hardening"
    earlier = json.loads((args.results / "g1_r019_sim2real_l2/results.json").read_text(encoding="utf-8"))["runs"]
    r020 = json.loads((args.results / "g1_r020_sim2real_l3/results.json").read_text(encoding="utf-8"))["closed_loop"]
    diagnostics = json.loads((out / "diagnostics.json").read_text(encoding="utf-8"))

    runs = {}
    for level in PANELS:
        runs[level] = {}
        for mode in ("legacy", "hardened"):
            with closing(JugglingEnv(phase=3, realism_level=level, controller_mode=mode)) as env:
                rows = [episode(env, seed) for seed in SEEDS]
            if mode == "legacy":
                if level.startswith("l3_"):
                    key = "mild_kf" if level.endswith("mild") else "moderate_kf"
                    compare = ("seed", "steps", "dropped", "collisions", "cascade")
                    assert all(tuple(a[k] for k in compare) == tuple(b[k] for k in compare)
                               for a,b in zip(rows, r020[key]["episodes"], strict=True))
                else:
                    assert rows == earlier[level]["episodes"]
            score = summarize(rows)
            runs[level][mode] = dict(summary=score, episodes=rows)
            print(level, mode, score, flush=True)

    hardened = [trace("l1_showcase", seed, mode="hardened") for seed in SEEDS]
    tactile = [trace("l3_vision_mild", seed, events=True, mode="hardened") for seed in range(100,105)]
    def safety(rows):
        return dict(
            center_clearance_m=min(value["distance_m"] for row in rows for value in row["airborne_minima"]
                                   if value is not None),
            joint_margin_rad=min(row["joint_margin_rad"] for row in rows),
            wrist_peak_ratio=max(row["wrist_peak_ratio"] for row in rows),
            saturation_steps=sum(row["wrist_saturation_substeps"] for row in rows),
        )
    comparison = dict(legacy=safety(diagnostics["l1_showcase"]), hardened=safety(hardened))
    print("L1 physical clearance and limits", comparison, flush=True)
    info = dict(runs=runs, l1_safety=comparison, hardened_l1_substeps=hardened, hardened_l3_events=tactile)
    (out / "comparison.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# R021 paired zero-residual comparison",
        "",
        "| Level | Controller | Full | Drops | Air collisions | Longest clean | Mean clean | Median steps |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for level, modes in runs.items():
        for mode, val in modes.items():
            s = val["summary"]
            lines.append(f"| {level} | {mode} | {s['completed']}/10 | {s['drops']*10}% | {s['collisions']*10}% "
                         f"| {s['longest']} | {s['mean']:.1f} | {s['median_steps']:g} |")
    lines.extend(("", "## L1 substep safety", "",
                  "| Mode | Minimum airborne centers (mm) | Worst joint margin (rad) | Peak rated wrist torque | Saturated substeps |",
                  "|---|---:|---:|---:|---:|"))
    for k,v in comparison.items():
        lines.append(f"| {k} | {1000*v['center_clearance_m']:.2f} | {v['joint_margin_rad']:.5f} "
                     f"| {v['wrist_peak_ratio']:.1%} | {v['saturation_steps']} |")
    lines.extend(("", "Legacy Substep diagnostics: [diagnostics.json](diagnostics.json).",
                  "All paired rows and hardened substep traces: [comparison.json](comparison.json)."))
    (out / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
