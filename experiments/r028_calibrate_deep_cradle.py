"""Step 1 (R028): Newton-Jacobian sequential calibration of Dex3-1 DeepCradle + Throw Feedforward."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
import json
import os
from pathlib import Path

import numpy as np

from experiments.r026_common import FAST_SEEDS, FULL_DEV_SEEDS, load_softbase_config, run_batch, score_disturbed
from src.envs.juggling_env import JugglingEnv


OUT_DIR = Path("results/g1_r028_deep_cradle_mod_filter")
GRAVITY = 9.81


def _ballistic_landing(p: np.ndarray, v: np.ndarray, t: float, z_target: float) -> tuple[np.ndarray, float]:
    disc = v[2] * v[2] - 2.0 * GRAVITY * (z_target - p[2])
    if disc < 0.0:
        disc = 0.0
    T = (v[2] + np.sqrt(disc)) / GRAVITY
    xy = p[:2] + v[:2] * T
    return xy, t + T


def _run_l1_trace(cfg: dict, seed: int = 30, horizon_steps: int = 500) -> dict:
    throws = []
    b2_hops = []
    min_center = float("inf")
    wrist_peak = 0.0
    min_margin = float("inf")
    with closing(JugglingEnv(phase=3, realism_level="l1_showcase", controller_mode="hardened", recovery_config=cfg)) as env:
        cp = env.cascade_prior
        wrist_ids = np.concatenate([p.motors[-3:] for p in env.kin.palms])
        rating = env.model.actuator_forcerange[wrist_ids, 1]
        orig_rel = cp._release

        def hook_rel(side: int):
            h = cp.hands[side]
            b = h.ball
            in_flight = h.incoming_flight
            cat = "open" if in_flight is None else ("feeder" if in_flight.from_feeder else "return")
            orig_rel(side)
            p_t = env.data.joint(f"ball_{b}_free").qpos[:3].copy()
            v_t = env.data.joint(f"ball_{b}_free").qvel[:3].copy()
            aim_z = float(cp.pattern.catch[1 - side][2])
            xy_land, t_land = _ballistic_landing(p_t, v_t, float(cp.data.time), aim_z)
            throws.append({
                "idx": len(throws),
                "side": side,
                "ball": b,
                "cat": cat,
                "t": float(cp.data.time),
                "p": p_t,
                "v": v_t,
                "xy_land": xy_land,
                "t_land": float(t_land),
                "T_est": float(t_land - cp.data.time),
            })

        cp._release = hook_rel
        env.reset(seed=seed)
        zero = np.zeros(env.action_space.shape, dtype=np.float32)
        max_hop = 0.0
        prev_b2 = False
        while True:
            cur_b2 = False
            for side in (0, 1):
                h = cp.hands[side]
                if h.ball == 2 and h.phase.name == "LOAD" and h.incoming_flight is not None:
                    cur_b2 = True
                    b2_p = env.data.joint("ball_2_free").qpos[:3]
                    palm_p = env.data.site_xpos[h.palm.site]
                    r_mat = env.data.site_xmat[h.palm.site].reshape(3, 3)
                    max_hop = max(max_hop, float(np.dot(b2_p - palm_p, r_mat[:, 2])))
            if prev_b2 and not cur_b2:
                b2_hops.append(max_hop * 1000.0)
                max_hop = 0.0
            prev_b2 = cur_b2

            _, _, d, tr, info = env.step(zero)
            for i in range(3):
                for j in range(i + 1, 3):
                    pi = env.data.joint(f"ball_{i}_free").qpos[:3]
                    pj = env.data.joint(f"ball_{j}_free").qpos[:3]
                    min_center = min(min_center, float(np.linalg.norm(pi - pj)))
            ratio = np.abs(env.data.actuator_force[wrist_ids]) / rating
            wrist_peak = max(wrist_peak, float(ratio.max()))
            for palm in env.kin.palms:
                q = env.data.qpos[palm.qpos]
                min_margin = min(min_margin, float(np.minimum(q - palm.limits[:, 0], palm.limits[:, 1] - q).min()))
            if d or tr or int(info["steps"]) >= horizon_steps:
                break
        if prev_b2:
            b2_hops.append(max_hop * 1000.0)

    return {
        "steps": int(info["steps"]),
        "full": int(info["steps"] >= 500 and not info["dropped"] and info["air_collision_steps"] == 0),
        "dropped": bool(info["dropped"]),
        "collisions": int(info["air_collision_steps"]),
        "cascade": int(info["cascade_steps"]),
        "b2_hop_max_mm": max(b2_hops) if b2_hops else 0.0,
        "b2_hop_first_mm": b2_hops[0] if b2_hops else 0.0,
        "min_center_mm": min_center * 1000.0,
        "wrist_peak": wrist_peak,
        "min_margin_rad": min_margin,
        "throws": throws,
    }


def _throw_dv_fix(th: dict, sth: dict, gain: float) -> tuple[np.ndarray, float]:
    inward = -1.0 if th["side"] == 0 else 1.0
    T = max(0.35, sth["T_est"])
    err_xy = th["xy_land"] - sth["xy_land"]
    err_t = th["t_land"] - sth["t_land"]
    dv_fix = np.array([
        -err_xy[0] / T,
        -(err_xy[1] * inward) / T,
        -(GRAVITY * 0.5) * err_t,
    ])
    err_norm = float(np.linalg.norm(err_xy))
    return gain * np.clip(dv_fix, -0.55, 0.55), err_norm


def _target_vec(th: dict) -> np.ndarray:
    return np.array([th["xy_land"][0], th["xy_land"][1], th["t_land"]], dtype=float)


def _solve_throw_newton(
    cfg: dict, key: str, idx: int, horizon: int, target_th: dict, max_iters: int = 8
) -> np.ndarray:
    dv = np.zeros(3, dtype=float)

    def set_dv(v: np.ndarray) -> None:
        if key == "open0":
            cur = np.array(cfg.get("finger_opening_dv", [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), dtype=float)
            cur[0] = np.round(v, 5)
            cfg["finger_opening_dv"] = cur.tolist()
        elif key == "open1":
            cur = np.array(cfg.get("finger_opening_dv", [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), dtype=float)
            cur[1] = np.round(v, 5)
            cfg["finger_opening_dv"] = cur.tolist()
        elif key == "feeder":
            cfg["finger_feeder_dv"] = np.round(v, 5).tolist()

    y_tgt = _target_vec(target_th)
    eps = 0.04
    for it in range(max_iters):
        set_dv(dv)
        tr0 = _run_l1_trace(cfg, 30, horizon)
        if len(tr0["throws"]) <= idx:
            break
        y0 = _target_vec(tr0["throws"][idx])
        err = y0 - y_tgt
        if float(np.linalg.norm(err[:2])) < 0.003 and abs(float(err[2])) < 0.003:
            break
        J = np.zeros((3, 3), dtype=float)
        for j in range(3):
            dv_p = dv.copy()
            dv_p[j] += eps
            set_dv(dv_p)
            trp = _run_l1_trace(cfg, 30, horizon)
            if len(trp["throws"]) > idx:
                J[:, j] = (_target_vec(trp["throws"][idx]) - y0) / eps
        reg = 0.002 if float(np.linalg.norm(err[:2])) < 0.04 else 0.008
        step = -np.linalg.solve(J.T @ J + reg * np.eye(3), J.T @ err)
        dv = np.clip(dv + np.clip(step, -0.25, 0.25), -0.80, 0.80)
    set_dv(dv)
    return dv


def calibrate_variant(args: tuple[str, dict, list[dict]]) -> tuple[str, dict]:
    name, patch, soft_throws = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    cfg = dict(load_softbase_config())
    cfg.update(patch)
    cfg["finger_opening_dv"] = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    cfg["finger_feeder_dv"] = [0.0, 0.0, 0.0]
    cfg["finger_return_dv"] = [0.0, 0.0, 0.0]

    _solve_throw_newton(cfg, "open0", 0, 42, soft_throws[0], max_iters=8)
    _solve_throw_newton(cfg, "open1", 1, 42, soft_throws[1], max_iters=8)
    _solve_throw_newton(cfg, "feeder", 2, 70, soft_throws[2], max_iters=8)

    ret_dv = np.zeros(3, dtype=float)
    best = None
    for it in range(10):
        cfg["finger_return_dv"] = np.round(ret_dv, 5).tolist()
        tr = _run_l1_trace(cfg, 30, 500)
        b2_hop = tr["b2_hop_max_mm"]
        score = (tr["full"], tr["steps"], -tr["collisions"], tr["min_center_mm"] if tr["full"] else 0.0, -b2_hop)
        if best is None or score > best[0]:
            best = (score, json.loads(json.dumps(cfg)), tr)
        fixes = []
        for idx in range(3, min(10, len(tr["throws"]), len(soft_throws))):
            th, sth = tr["throws"][idx], soft_throws[idx]
            if th["cat"] == "return" and th["side"] == sth["side"]:
                fr, er = _throw_dv_fix(th, sth, 0.60 if it < 5 else 0.35)
                if er < 0.25:
                    fixes.append(fr)
        if fixes:
            ret_dv = np.clip(ret_dv + np.mean(fixes, axis=0), -0.40, 0.40)
        if tr["full"] == 1 and tr["min_center_mm"] >= 118.0 and it >= 3:
            break

    _, best_cfg, best_tr = best
    return name, {
        "name": name,
        "config": best_cfg,
        "l1_seed30": {
            "full": best_tr["full"],
            "steps": best_tr["steps"],
            "collisions": best_tr["collisions"],
            "b2_hop_max_mm": round(best_tr["b2_hop_max_mm"], 2),
            "b2_hop_first_mm": round(best_tr["b2_hop_first_mm"], 2),
            "min_center_mm": round(best_tr["min_center_mm"], 2),
            "wrist_peak": round(best_tr["wrist_peak"], 4),
            "min_margin_rad": round(best_tr["min_margin_rad"], 4),
        },
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    soft_cfg = load_softbase_config()
    soft_tr = _run_l1_trace(soft_cfg, seed=30)
    print(
        f"SoftBase L1 seed=30: full={soft_tr['full']} steps={soft_tr['steps']} "
        f"b2_hop={soft_tr['b2_hop_max_mm']:.2f}mm min_center={soft_tr['min_center_mm']:.2f}mm wf={soft_tr['wrist_peak']:.3f}",
        flush=True,
    )
    soft_throws = soft_tr["throws"]

    base_dc = {
        "finger_cradle": True, "finger_catch_thumb": 0.10, "finger_catch_im": 0.10,
        "finger_open_thumb": 0.0, "finger_open_im": 0.0,
        "finger_opening_cradle_thumb": 0.33, "finger_opening_cradle_im": 0.33,
        "finger_opening_thumb2_scale": 0.25, "finger_opening_close_delay_s": 0.023,
        "finger_opening_open_lead_s": 0.047,
        "finger_cradle_kp_start": 0.55, "finger_cradle_kp": 3.0,
        "finger_cradle_kv_start": 0.05, "finger_cradle_kv": 0.085,
        "finger_open_kp": 3.6, "finger_open_kv": 0.072,
        "finger_close_delay_s": 0.0, "finger_close_dur_s": 0.036,
        "finger_smooth_cradle": 0.25, "finger_smooth_open": 0.42,
    }
    specs = {
        "dc_im098_t46_ol60": dict(finger_cradle_thumb=0.46, finger_cradle_thumb2_scale=1.00, finger_cradle_im=0.98, finger_open_lead_s=0.060),
        "dc_im100_t46_ol58": dict(finger_cradle_thumb=0.46, finger_cradle_thumb2_scale=1.00, finger_cradle_im=1.00, finger_open_lead_s=0.058),
        "dc_im100_t46_ol72": dict(finger_cradle_thumb=0.46, finger_cradle_thumb2_scale=1.00, finger_cradle_im=1.00, finger_open_lead_s=0.072, finger_open_kp=4.2),
        "dc_im100_t46_ol84": dict(finger_cradle_thumb=0.46, finger_cradle_thumb2_scale=1.00, finger_cradle_im=1.00, finger_open_lead_s=0.084, finger_open_kp=4.5),
        "dc_im102_t46_ol58": dict(finger_cradle_thumb=0.46, finger_cradle_thumb2_scale=0.90, finger_cradle_im=1.02, finger_open_lead_s=0.058),
        "dc_im102_t46_ol74": dict(finger_cradle_thumb=0.46, finger_cradle_thumb2_scale=0.95, finger_cradle_im=1.02, finger_open_lead_s=0.074, finger_open_kp=4.2),
        "dc_im102_t48_ol86": dict(finger_cradle_thumb=0.48, finger_cradle_thumb2_scale=0.95, finger_cradle_im=1.02, finger_open_lead_s=0.086, finger_open_kp=4.6),
        "dc_im105_t50_ol82": dict(finger_cradle_thumb=0.50, finger_cradle_thumb2_scale=1.00, finger_cradle_im=1.05, finger_open_lead_s=0.082, finger_cradle_kp=3.15, finger_open_kp=4.6),
    }
    grid = {k: {**base_dc, **v} for k, v in specs.items()}

    calibrated = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(calibrate_variant, (k, p, soft_throws)) for k, p in grid.items()]
        for fut in as_completed(futs):
            name, item = fut.result()
            l1 = item["l1_seed30"]
            print(
                f"[CAL] {name:23s} full={l1['full']} steps={l1['steps']:3d} "
                f"b2_hop={l1['b2_hop_max_mm']:5.2f}mm min_c={l1['min_center_mm']:6.2f}mm "
                f"wf={l1['wrist_peak']:.3f} viol={l1['min_margin_rad']:.3f}",
                flush=True,
            )
            calibrated[name] = item

    passing = {
        k: v["config"] for k, v in calibrated.items()
        if v["l1_seed30"]["full"] == 1
        and v["l1_seed30"]["b2_hop_max_mm"] <= 4.5
        and v["l1_seed30"]["min_margin_rad"] >= 0.0
    }
    print(f"\nPassing L1 calibration & b2_hop<=4.5mm: {list(passing.keys())}", flush=True)
    if not passing:
        passing = {
            k: v["config"] for k, v in sorted(
                calibrated.items(),
                key=lambda kv: (kv[1]["l1_seed30"]["full"], kv[1]["l1_seed30"]["b2_hop_max_mm"] <= 4.5, kv[1]["l1_seed30"]["steps"]),
                reverse=True,
            )[:4]
        }

    fast_res = run_batch(passing, ("l1_showcase", "l2_mild", "l3_vision_mild"), FAST_SEEDS, max_workers=8)
    l1_pass = {
        k: cfg for k, cfg in passing.items()
        if fast_res[k]["l1_showcase"]["summary"]["full"] == len(FAST_SEEDS)
        and fast_res[k]["l1_showcase"]["summary"]["limit_violations"] == 0
    }
    print(f"\nL1 10/10 on fast seeds 30-39: {list(l1_pass.keys())}", flush=True)
    eval_pool = l1_pass if l1_pass else passing
    ranked = sorted(
        eval_pool.keys(),
        key=lambda k: score_disturbed(fast_res[k], ("l2_mild", "l3_vision_mild")),
        reverse=True,
    )
    print("\nRanked calibrated DeepCradle (fast 30-39):", flush=True)
    for k in ranked:
        s2 = fast_res[k]["l2_mild"]["summary"]
        s3 = fast_res[k]["l3_vision_mild"]["summary"]
        l1m = calibrated[k]["l1_seed30"]
        print(
            f"  {k:23s} b2_hop={l1m['b2_hop_max_mm']:4.2f}mm min_c={l1m['min_center_mm']:5.1f}mm | "
            f"L2_mild={s2['full']}/10 clean={s2['mean_clean']:5.1f} wf={s2['wrist_peak']:.3f} | "
            f"L3_mild={s3['full']}/10 clean={s3['mean_clean']:5.1f} wf={s3['wrist_peak']:.3f}",
            flush=True,
        )

    best_name = ranked[0]
    best_cfg = calibrated[best_name]["config"]
    top_check = {k: calibrated[k]["config"] for k in ranked[:3]}
    full_l1 = run_batch(top_check, ("l1_showcase",), FULL_DEV_SEEDS, max_workers=8)
    for k in ranked[:3]:
        if full_l1[k]["l1_showcase"]["summary"]["full"] == len(FULL_DEV_SEEDS) and full_l1[k]["l1_showcase"]["summary"]["limit_violations"] == 0:
            best_name = k
            best_cfg = calibrated[k]["config"]
            break

    payload = {
        "best_name": best_name,
        "config": best_cfg,
        "l1_seed30": calibrated[best_name]["l1_seed30"],
        "fast_summary": {k: {lvl: fast_res[k][lvl]["summary"] for lvl in fast_res[k]} for k in ranked},
        "full_dev_l1": {k: full_l1[k]["l1_showcase"]["summary"] for k in full_l1},
        "all_calibrated": {k: {"l1_seed30": calibrated[k]["l1_seed30"], "config": calibrated[k]["config"]} for k in calibrated},
    }
    out_path = OUT_DIR / "calibrated_deep_cradle.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved calibrated DeepCradle ({best_name}) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
