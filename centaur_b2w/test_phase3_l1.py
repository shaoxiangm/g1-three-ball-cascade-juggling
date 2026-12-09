"""Phase 3 Gate: Test l1_showcase Mode A (seeds 100-109) with 0.8s settle and v2.0 unified config."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np

from centaur_b2w.centaur_env import CentaurJugglingEnv
from src.eval import EVAL_SEEDS


OUT_JSON = Path("results/centaur_b2w/phase3_l1_mode_a.json")


def _run_seed(seed: int) -> dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    env = CentaurJugglingEnv(realism_level="l1_showcase", lower_mode="A", max_episode_steps=500)
    try:
        obs, info = env.reset(seed=seed)
        zero = np.zeros(env.action_space.shape, dtype=np.float32)
        while True:
            obs, _, term, trunc, info = env.step(zero)
            if term or trunc:
                break
        return {"seed": seed, **info}
    finally:
        env.close()


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows = list(pool.map(_run_seed, EVAL_SEEDS))

    for r in rows:
        print(
            f"seed={r['seed']} steps={r['steps']:3d} clean={r['cascade_steps']:3d} "
            f"catches={r['catches']:2d} drop={r['dropped']} coll={r['air_collision_steps']} "
            f"wf={r['wrist_peak']:.1%} roll={r['max_roll_deg']:.2f}deg pitch={r['max_pitch_deg']:.2f}deg "
            f"dz={r['max_z_drift_cm']:.2f}cm dx={r['max_x_disp_cm']:.2f}cm"
        )
    full = sum(1 for r in rows if r["steps"] >= 500 and not r["dropped"] and r["air_collision_steps"] == 0)
    max_rp = max(max(r["max_roll_deg"], r["max_pitch_deg"]) for r in rows)
    summary = {
        "full_500": full,
        "n": len(rows),
        "drops": sum(int(r["dropped"]) for r in rows),
        "collisions": sum(int(r["air_collision_steps"] > 0) for r in rows),
        "longest_clean": max(r["cascade_steps"] for r in rows),
        "mean_clean": float(np.mean([r["cascade_steps"] if r["air_collision_steps"] == 0 else 0 for r in rows])),
        "max_roll_deg": max(r["max_roll_deg"] for r in rows),
        "max_pitch_deg": max(r["max_pitch_deg"] for r in rows),
        "max_z_drift_cm": max(r["max_z_drift_cm"] for r in rows),
        "wrist_peak": max(r["wrist_peak"] for r in rows),
        "limit_violations": sum(int(r["limit_violation"]) for r in rows),
        "passed": bool(full >= 8 and max_rp < 2.0),
    }
    OUT_JSON.write_text(json.dumps({"summary": summary, "episodes": rows}, indent=2), encoding="utf-8")
    print("PHASE 3 SUMMARY:", json.dumps(summary))


if __name__ == "__main__":
    main()
