"""Phase 4 Benchmarks: Mode A 5-level realism + Mode B drift chase, push recovery, and noisy eval (seeds 100-109)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time

import numpy as np

from centaur_b2w.centaur_env import CentaurJugglingEnv
from src.eval import EVAL_SEEDS

OUT_JSON = Path("results/centaur_b2w/phase4_benchmarks.json")
OUT_MD = Path("results/centaur_b2w/phase4_summary.md")

LEVELS = (
    "l1_showcase",
    "l2_mild",
    "l3_vision_mild",
    "l3_vision_moderate",
    "l2_moderate",
)


def _run_episode(task: tuple[str, dict]) -> tuple[str, dict]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    tag, kw = task
    seed = int(kw.pop("seed"))
    max_steps = int(kw.get("max_episode_steps", 500))
    t0 = time.perf_counter()
    env = CentaurJugglingEnv(**kw)
    try:
        env.reset(seed=seed)
        zero = np.zeros(env.action_space.shape, dtype=np.float32)
        while True:
            _, _, term, trunc, info = env.step(zero)
            if term or trunc:
                break
        dt_wall = time.perf_counter() - t0
        return tag, {
            "seed": seed,
            "max_episode_steps": max_steps,
            "wall_s": dt_wall,
            "sim_s": info["steps"] * 0.02,
            "rt_factor": (info["steps"] * 0.02) / max(1e-6, dt_wall),
            **info,
        }
    finally:
        env.close()


def _summarize(rows: list[dict], target_steps: int = 500) -> dict:
    n = len(rows)
    full = sum(
        1 for r in rows
        if r["steps"] >= target_steps and not r["dropped"] and r["air_collision_steps"] == 0
    )
    drops = sum(int(r["dropped"]) for r in rows)
    colls = sum(int(r["air_collision_steps"] > 0) for r in rows)
    cleans = [r["cascade_steps"] if r["air_collision_steps"] == 0 else 0 for r in rows]
    steps_arr = [r["steps"] for r in rows]
    return {
        "n": n,
        "target_steps": target_steps,
        "full": full,
        "drop_rate": drops / n,
        "collision_rate": colls / n,
        "longest_clean": int(max(r["cascade_steps"] for r in rows)),
        "mean_clean": float(np.mean(cleans)),
        "median_steps": float(np.median(steps_arr)),
        "mean_steps": float(np.mean(steps_arr)),
        "limit_violations": sum(int(r["limit_violation"]) for r in rows),
        "wrist_peak": float(max(r["wrist_peak"] for r in rows)),
        "max_roll_deg": float(max(r["max_roll_deg"] for r in rows)),
        "max_pitch_deg": float(max(r["max_pitch_deg"] for r in rows)),
        "max_z_drift_cm": float(max(r["max_z_drift_cm"] for r in rows)),
        "max_x_disp_cm": float(max(r["max_x_disp_cm"] for r in rows)),
        "max_leg_torque_ratio": float(max(r["max_leg_torque_ratio"] for r in rows)),
        "max_wheel_torque_ratio": float(max(r["max_wheel_torque_ratio"] for r in rows)),
        "mean_rt_factor": float(np.mean([r["rt_factor"] for r in rows])),
    }


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[str, dict]] = []

    # Benchmark 1: Mode A across all 5 realism levels (10 seeds each = 50 eps)
    for lvl in LEVELS:
        for seed in EVAL_SEEDS:
            tasks.append((
                f"b1_modeA_{lvl}",
                {"realism_level": lvl, "lower_mode": "A", "max_episode_steps": 500, "seed": int(seed)},
            ))

    # Benchmark 2a: Mode A vs Mode B on 15s (750 steps) continuous X drift 0.15 m/s^2 from t=2.5s
    for mode in ("A", "B"):
        for seed in EVAL_SEEDS:
            tasks.append((
                f"b2a_drift_mode{mode}",
                {
                    "realism_level": "l1_showcase",
                    "lower_mode": mode,
                    "max_episode_steps": 750,
                    "world_x_drift_accel": 0.15,
                    "drift_start_s": 2.5,
                    "seed": int(seed),
                },
            ))

    # Benchmark 2b: Mode A vs Mode B on 60N horizontal trunk push (0.2s at t=3.5s)
    for mode in ("A", "B"):
        for seed in EVAL_SEEDS:
            tasks.append((
                f"b2b_push60N_mode{mode}",
                {
                    "realism_level": "l1_showcase",
                    "lower_mode": mode,
                    "max_episode_steps": 500,
                    "push_time_s": 3.5,
                    "push_dur_s": 0.20,
                    "push_force_x": 60.0,
                    "seed": int(seed),
                },
            ))

    # Benchmark 2c: Mode B on l2_mild and l3_vision_mild (10 seeds each)
    for lvl in ("l2_mild", "l3_vision_mild"):
        for seed in EVAL_SEEDS:
            tasks.append((
                f"b2c_modeB_{lvl}",
                {"realism_level": lvl, "lower_mode": "B", "max_episode_steps": 500, "seed": int(seed)},
            ))

    t_start = time.perf_counter()
    grouped: dict[str, list[dict]] = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for tag, row in pool.map(_run_episode, tasks):
            grouped.setdefault(tag, []).append(row)

    for tag in grouped:
        grouped[tag].sort(key=lambda r: r["seed"])

    summaries: dict[str, dict] = {}
    for tag, rows in grouped.items():
        tgt = 750 if tag.startswith("b2a_") else 500
        summaries[tag] = _summarize(rows, target_steps=tgt)

    payload = {
        "total_wall_s": time.perf_counter() - t_start,
        "summaries": summaries,
        "episodes": grouped,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Phase 4 Benchmarks Summary (Seeds 100-109)",
        "",
        f"Total wall time: {payload['total_wall_s']:.1f} s",
        "",
        "## Benchmark 1: Mode A (5 Realism Levels, 500 steps)",
        "| Level | Full 500 | Drop | Coll | Longest/Mean Clean | Median Steps | Viol | Wrist | Roll/Pitch | Z-drift | Leg/Wheel Tq | RT |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lvl in LEVELS:
        s = summaries[f"b1_modeA_{lvl}"]
        lines.append(
            f"| `{lvl}` | {s['full']}/{s['n']} | {s['drop_rate']:.0%} | {s['collision_rate']:.0%} | "
            f"{s['longest_clean']}/{s['mean_clean']:.1f} | {s['median_steps']:.1f} | {s['limit_violations']}/{s['n']} | "
            f"{s['wrist_peak']:.1%} | {s['max_roll_deg']:.2f}/{s['max_pitch_deg']:.2f}deg | {s['max_z_drift_cm']:.2f}cm | "
            f"{s['max_leg_torque_ratio']:.1%}/{s['max_wheel_torque_ratio']:.1%} | {s['mean_rt_factor']:.2f}x |"
        )

    lines += [
        "",
        "## Benchmark 2: Mode B Active Chase, Push Recovery & Noisy Eval",
        "| Scenario | Full | Drop | Coll | Longest/Mean Clean | Median Steps | Max X disp | Max Pitch | Max Roll | Leg/Wheel Tq |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag in ("b2a_drift_modeA", "b2a_drift_modeB", "b2b_push60N_modeA", "b2b_push60N_modeB", "b2c_modeB_l2_mild", "b2c_modeB_l3_vision_mild"):
        s = summaries[tag]
        lines.append(
            f"| `{tag}` | {s['full']}/{s['n']} | {s['drop_rate']:.0%} | {s['collision_rate']:.0%} | "
            f"{s['longest_clean']}/{s['mean_clean']:.1f} | {s['median_steps']:.1f} | {s['max_x_disp_cm']:.2f}cm | "
            f"{s['max_pitch_deg']:.2f}deg | {s['max_roll_deg']:.2f}deg | "
            f"{s['max_leg_torque_ratio']:.1%}/{s['max_wheel_torque_ratio']:.1%} |"
        )

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
