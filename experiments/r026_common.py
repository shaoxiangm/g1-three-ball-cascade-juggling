"""Shared evaluation and config helpers for R026 AntiCollision + RelayCatch experiments."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
import json
import os
from pathlib import Path
import time

import numpy as np

from src.envs.juggling_env import EPISODE_STEPS, JugglingEnv


LEVELS = ("l1_showcase", "l2_mild", "l3_vision_mild", "l3_vision_moderate")
FAST_SEEDS = list(range(30, 40))
FULL_DEV_SEEDS = list(range(20, 50))
SOFTBASE_PATH = Path("results/g1_r025_compliant_event_learning/selected_softbase.json")
R025_FINAL_PATH = Path("results/g1_r025_compliant_event_learning/selected_r025_final.json")


def load_softbase_config() -> dict:
    return dict(json.loads(SOFTBASE_PATH.read_text(encoding="utf-8"))["config"])


def load_r025_final_config() -> dict:
    return dict(json.loads(R025_FINAL_PATH.read_text(encoding="utf-8"))["config"])


def eval_task(args: tuple[str, dict, str, list[int]]) -> tuple[str, str, dict]:
    name, cfg, level, seeds = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    rows = []
    with closing(
        JugglingEnv(
            phase=3,
            realism_level=level,
            controller_mode="hardened",
            recovery_config=cfg,
        )
    ) as env:
        wrist_ids = np.concatenate([p.motors[-3:] for p in env.kin.palms])
        rating = env.model.actuator_forcerange[wrist_ids, 1]
        zero = np.zeros(env.action_space.shape, dtype=np.float32)
        for seed in seeds:
            env.reset(seed=seed)
            wrist_peak = 0.0
            min_margin = np.inf
            orig_write = env.kin.write_arm_torques

            def audited_write():
                nonlocal wrist_peak, min_margin
                orig_write()
                for palm in env.kin.palms:
                    q = env.data.qpos[palm.qpos]
                    min_margin = min(
                        min_margin,
                        float(np.minimum(q - palm.limits[:, 0], palm.limits[:, 1] - q).min()),
                    )
                ratio = np.abs(env.data.actuator_force[wrist_ids]) / rating
                wrist_peak = max(wrist_peak, float(ratio.max()))

            env.kin.write_arm_torques = audited_write
            try:
                while True:
                    _, _, done, truncated, info = env.step(zero)
                    ratio = np.abs(env.data.actuator_force[wrist_ids]) / rating
                    wrist_peak = max(wrist_peak, float(ratio.max()))
                    for palm in env.kin.palms:
                        q = env.data.qpos[palm.qpos]
                        min_margin = min(
                            min_margin,
                            float(np.minimum(q - palm.limits[:, 0], palm.limits[:, 1] - q).min()),
                        )
                    if done or truncated:
                        break
            finally:
                env.kin.write_arm_torques = orig_write

            steps = int(info["steps"])
            dropped = bool(info["dropped"])
            collisions = int(info["air_collision_steps"])
            cascade = int(info["cascade_steps"])
            rows.append({
                "seed": seed,
                "steps": steps,
                "cascade": cascade,
                "clean_cascade": cascade if collisions == 0 else 0,
                "dropped": dropped,
                "collisions": collisions,
                "catches": int(info["catches"]),
                "anticoll_triggers": int(getattr(env.cascade_prior, "anticoll_triggers", 0)),
                "wrist_peak": float(wrist_peak),
                "min_margin_rad": float(min_margin),
                "limit_violation": bool(min_margin < -1e-6),
            })

    summary = {
        "n": len(rows),
        "full": sum(1 for r in rows if r["steps"] >= EPISODE_STEPS and not r["dropped"] and r["collisions"] == 0),
        "drops": sum(1 for r in rows if r["dropped"]),
        "collisions": sum(1 for r in rows if r["collisions"] > 0),
        "longest_clean": max(r["clean_cascade"] for r in rows),
        "mean_clean": float(np.mean([r["clean_cascade"] for r in rows])),
        "median_steps": float(np.median([r["steps"] for r in rows])),
        "mean_catches": float(np.mean([r["catches"] for r in rows])),
        "mean_anticoll_triggers": float(np.mean([r["anticoll_triggers"] for r in rows])),
        "wrist_peak": float(max(r["wrist_peak"] for r in rows)),
        "mean_wrist_peak": float(np.mean([r["wrist_peak"] for r in rows])),
        "limit_violations": sum(1 for r in rows if r["limit_violation"]),
        "min_margin_rad": float(min(r["min_margin_rad"] for r in rows)),
    }
    return name, level, {"summary": summary, "episodes": rows}


def run_batch(
    candidates: dict[str, dict],
    levels: tuple[str, ...],
    seeds: list[int],
    max_workers: int = 8,
) -> dict:
    tasks = [(name, cfg, lvl, seeds) for name, cfg in candidates.items() for lvl in levels]
    results: dict[str, dict] = {name: {} for name in candidates}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(eval_task, t) for t in tasks]
        for fut in as_completed(futs):
            name, lvl, res = fut.result()
            results[name][lvl] = res
            s = res["summary"]
            print(
                f"[{time.perf_counter()-t0:5.1f}s] {name:20s} {lvl:18s} "
                f"full={s['full']:2d}/{s['n']} clean={s['longest_clean']:3d}/{s['mean_clean']:5.1f} "
                f"med={s['median_steps']:5.1f} drop={s['drops']:2d} coll={s['collisions']:2d} "
                f"trig={s['mean_anticoll_triggers']:4.1f} viol={s['limit_violations']:2d} "
                f"wf={s['wrist_peak']:.3f}({s['mean_wrist_peak']:.3f})",
                flush=True,
            )
    return results


def score_disturbed(lvl_map: dict, levels: tuple[str, ...] = ("l2_mild", "l3_vision_mild", "l3_vision_moderate")) -> tuple:
    full = sum(lvl_map[l]["summary"]["full"] for l in levels)
    mean_clean = sum(lvl_map[l]["summary"]["mean_clean"] for l in levels)
    coll = sum(lvl_map[l]["summary"]["collisions"] for l in levels)
    viol = sum(lvl_map[l]["summary"]["limit_violations"] for l in levels)
    med = sum(lvl_map[l]["summary"]["median_steps"] for l in levels)
    wf = max(lvl_map[l]["summary"]["wrist_peak"] for l in ("l2_mild", "l3_vision_mild"))
    return (full, round(mean_clean, 2), -coll, -viol, round(med, 2), -round(wf, 3))
