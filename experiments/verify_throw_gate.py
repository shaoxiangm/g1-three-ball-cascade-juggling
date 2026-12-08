"""Evaluate a frozen R023 no-slip calibration without promoting it."""

import argparse
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path

from experiments.diagnose_throw_feedforward import measure_opening
from experiments.stress_realism import episode
from src.controllers.cascade_controller import HARDENED_PATTERN, ThrowFeedforward
from src.envs.juggling_env import JugglingEnv
from src.eval import EVAL_SEEDS


def activate(prior, calibration):
    base = HARDENED_PATTERN
    catch = base.catch.copy()
    catch[1, :2] += calibration["right_catch_delta_xy"]
    prior.pattern = replace(
        base, catch=catch,
        opening_beat=base.opening_beat + calibration["opening_beat_delta"],
        feeder_delay=base.feeder_delay + calibration["feeder_delay_delta"],
    )
    prior.throw_feedforward = ThrowFeedforward(**calibration["feedforward"])


def passes(row):
    crossings = row["crossings"]
    return (
        row["time"] >= 10.0 - 1e-9 and not row["drop"] and not row["collision"]
        and row["min_center_m"] is not None and row["min_center_m"] >= .115
        and all(
            ball in crossings and not crossings[ball]["contact_before"]
            and crossings[ball]["offset_mm"] <= 20.0
            for ball in range(3)
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("results/g1_r023_arch_recovery")
    parser.add_argument("--calibration", type=Path, default=root / "frozen_calibration.json")
    parser.add_argument("--output", type=Path, default=root / "l1_gate.json")
    parser.add_argument("--legacy-reference", type=Path,
                        default=Path("results/g1_r019_sim2real_l2/r018_reference.json"))
    args = parser.parse_args()
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    reference = json.loads(args.legacy_reference.read_text(encoding="utf-8"))

    with closing(JugglingEnv(phase=3, realism_level="l1_showcase", controller_mode="legacy")) as env:
        legacy = [episode(env, seed) for seed in EVAL_SEEDS]
    legacy_matches = all(row["hash"] == reference[str(row["seed"])]["hash"] for row in legacy)

    rows = []
    for seed in EVAL_SEEDS:
        row = measure_opening(seed, lambda prior: activate(prior, calibration))
        row["passed"] = passes(row)
        rows.append(row)
        offsets = {key: round(value["offset_mm"], 3) for key, value in row["crossings"].items()}
        print(f"{seed}: {row['time']:.3f}s, min center {row['min_center_m']}, crossings {offsets}, gate {row['passed']}",
              flush=True)
    gate_passed = legacy_matches and all(row["passed"] for row in rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {"legacy_matches_r018": legacy_matches, "legacy": legacy, "candidate": rows,
              "gate_passed": gate_passed}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Legacy matches R018: {legacy_matches}, complete sensorless gate: {gate_passed}", flush=True)
    if not gate_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
