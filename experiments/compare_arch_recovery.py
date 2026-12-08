"""R023 paired formal scoring and read-only joint/torque audit."""

import argparse
from contextlib import closing
import json
from pathlib import Path

from experiments.check_recovery import LEVELS, SEEDS, save, safety, substeps
from experiments.stress_realism import episode, summarize
from src.envs.juggling_env import JugglingEnv


def verify(output: Path, previous_path: Path):
    previous = json.loads(previous_path.read_text(encoding="utf-8"))
    previous_rows = previous["r022"]
    historical = previous["r021"]
    results = {}
    report = [
        "# R023 zero-residual comparisons",
        "",
        "| Level | Version | Full | Drops | Collisions | Longest / mean clean | "
        "Median steps | Joint limit entries | Violating episodes | Rated wrist peak | Saturation entries |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for level in LEVELS:
        with closing(JugglingEnv(phase=3, realism_level=level, controller_mode="hardened")) as env:
            rows = []
            for seed in SEEDS:
                row = episode(env, seed)
                row["adaptation"] = list(env.cascade_prior.adaptation_updates)
                rows.append(row)
        audited = [substeps(level, seed, "hardened") for seed in SEEDS]
        results[level] = {"summary": summarize(rows), "episodes": rows,
                          "safety": safety(audited), "substeps": audited}
        print(level, results[level]["summary"], results[level]["safety"], flush=True)
        origin = "R020 legacy" if level.startswith("l3") else "R019 legacy"
        for name, run, audit in (
            (origin, historical[level]["legacy"], previous["historical_safety"]["legacy"][level]["summary"]),
            ("R022 hardened", previous_rows[level]["hardened"], previous["r022_safety"][level]["summary"]),
            ("R023 hardened", results[level], results[level]["safety"]),
        ):
            summary = run["summary"]
            report.append(
                f"| {level} | {name} | {summary['completed']}/10 | {summary['drops']}/10 | "
                f"{summary['collisions']}/10 | {summary['longest']} / {summary['mean']:.1f} | "
                f"{summary['median_steps']:g} | {audit['joint_limit_events']} | "
                f"{audit['limit_violations']}/10 | {audit['wrist_peak']:.1%} | "
                f"{audit['wrist_saturation_events']} |"
            )
        save(output / "comparison.json", results)
    (output / "comparison.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/g1_r023_arch_recovery"))
    parser.add_argument("--previous", type=Path,
                        default=Path("results/g1_r022_sim2real_recovery/comparison.json"))
    args = parser.parse_args()
    verify(args.output, args.previous)


if __name__ == "__main__":
    main()
