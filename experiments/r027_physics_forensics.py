"""R027 physical mechanism verification: Ball 2 micro-hover, release lag, and slip vs baseline."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
import json
import os
from pathlib import Path

import numpy as np

from src.envs.juggling_env import JugglingEnv


DEV_SEEDS = list(range(30, 40))
LEVELS = ("l1_showcase", "l2_mild", "l3_vision_mild")


def eval_physics_task(args: tuple[str, dict, str]) -> tuple[str, str, dict]:
    label, cfg, level = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    b2_hops = []
    rel_lags, rel_y_errs, rel_dv_y, rel_dv_z = [], [], [], []
    colls, drops, fulls = 0, 0, 0
    with closing(JugglingEnv(phase=3, realism_level=level, controller_mode="hardened", recovery_config=cfg)) as env:
        cp = env.cascade_prior
        orig_rel = cp._release

        def hook_rel(side):
            b = cp.hands[side].ball
            h = cp.hands[side]
            p_rel = h.planned_release.copy()
            v_des = h.desired_velocity.copy()
            t_plan = h.release_time
            orig_rel(side)
            p_t = env.data.joint(f"ball_{b}_free").qpos[:3].copy()
            v_t = env.data.joint(f"ball_{b}_free").qvel[:3].copy()
            inward = -1.0 if side == 0 else 1.0
            rel_lags.append(cp.data.time - t_plan)
            rel_y_errs.append((p_t[1] - p_rel[1]) * inward)
            rel_dv_y.append((v_t[1] - v_des[1]) * inward)
            rel_dv_z.append(v_t[2] - v_des[2])

        cp._release = hook_rel
        zero = np.zeros(env.action_space.shape, dtype=np.float32)
        for seed in DEV_SEEDS:
            env.reset(seed=seed)
            max_b2_hop = 0.0
            in_b2_scoop = False
            while True:
                for side in (0, 1):
                    h = cp.hands[side]
                    if h.ball == 2 and h.phase.name == "LOAD" and h.incoming_flight is not None:
                        in_b2_scoop = True
                        b2_p = env.data.joint("ball_2_free").qpos[:3]
                        palm_p = env.data.site_xpos[h.palm.site]
                        r_mat = env.data.site_xmat[h.palm.site].reshape(3, 3)
                        max_b2_hop = max(max_b2_hop, float(np.dot(b2_p - palm_p, r_mat[:, 2])))
                _, _, d, tr, info = env.step(zero)
                if d or tr:
                    break
            if in_b2_scoop:
                b2_hops.append(max_b2_hop * 1000.0)
            fulls += int(info["steps"] >= 500 and not info["dropped"] and info["air_collision_steps"] == 0)
            drops += int(bool(info["dropped"]))
            colls += int(info["air_collision_steps"] > 0)

    return label, level, {
        "full": fulls,
        "drops": drops,
        "collisions": colls,
        "b2_hop_mean_mm": float(np.mean(b2_hops)) if b2_hops else 0.0,
        "b2_hop_max_mm": float(np.max(b2_hops)) if b2_hops else 0.0,
        "lag_mean_ms": float(np.mean(rel_lags) * 1000.0) if rel_lags else 0.0,
        "dy_in_mean_mm": float(np.mean(rel_y_errs) * 1000.0) if rel_y_errs else 0.0,
        "dy_in_std_mm": float(np.std(rel_y_errs) * 1000.0) if rel_y_errs else 0.0,
        "dv_in_mean_mps": float(np.mean(rel_dv_y)) if rel_dv_y else 0.0,
        "dv_z_mean_mps": float(np.mean(rel_dv_z)) if rel_dv_z else 0.0,
    }


def main():
    r025_dir = Path("results/g1_r025_compliant_event_learning")
    r026_dir = Path("results/g1_r026_anticollision_relay")
    out_dir = Path("results/g1_r027_dex3_cradle_scoop_dx")

    variants = {
        "R025-SoftBase": json.loads((r025_dir / "selected_softbase.json").read_text(encoding="utf-8"))["config"],
        "R026 Final": json.loads((r026_dir / "selected_r026_final.json").read_text(encoding="utf-8"))["config"],
        "R027 FC-Only": json.loads((out_dir / "selected_r027_fc_only.json").read_text(encoding="utf-8"))["config"],
        "R027 Final": json.loads((out_dir / "selected_r027_final.json").read_text(encoding="utf-8"))["config"],
    }
    tasks = [(label, cfg, lvl) for label, cfg in variants.items() for lvl in LEVELS]
    res: dict[str, dict] = {label: {} for label in variants}
    with ProcessPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(eval_physics_task, t) for t in tasks]
        for fut in as_completed(futs):
            label, lvl, metrics = fut.result()
            res[label][lvl] = metrics

    lines = [
        "# R027 Physical Mechanism Forensics (Dev Seeds 30-39)",
        "",
        "| Level | Variant | Full | Drop / Coll | B2 Max Hop (mean/max mm) | Release Lag (ms) | Y Inward Offset (mean±std mm) | dv_in (m/s) | dv_z (m/s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lvl in LEVELS:
        for label in variants:
            m = res[label][lvl]
            lines.append(
                f"| {lvl} | {label} | {m['full']}/10 | {m['drops']} / {m['collisions']} | "
                f"{m['b2_hop_mean_mm']:.1f} / {m['b2_hop_max_mm']:.1f} | {m['lag_mean_ms']:+.1f} | "
                f"{m['dy_in_mean_mm']:+.1f} ± {m['dy_in_std_mm']:.1f} | {m['dv_in_mean_mps']:+.3f} | {m['dv_z_mean_mps']:+.3f} |"
            )
    (out_dir / "physics_forensics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "physics_forensics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
