"""Module C (R029): Sequential 4-stage Newton calibration of SweetCradle (im 0.68-0.98)."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import numpy as np

from experiments.r026_common import FAST_SEEDS, FULL_DEV_SEEDS, load_softbase_config, run_batch, score_disturbed
from experiments.r028_calibrate_deep_cradle import _run_l1_trace, _target_vec, _throw_dv_fix


OUT_DIR = Path("results/g1_r029_edge_recenter_sweetspot")


def _solve_newton_key(cfg: dict, key: str, idx: int, horizon: int, target_th: dict, max_iters: int = 7) -> np.ndarray:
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
        elif key == "return3":
            cfg["finger_return_dv"] = np.round(v, 5).tolist()

    y_tgt = _target_vec(target_th)
    eps = 0.04
    for _ in range(max_iters):
        set_dv(dv)
        tr0 = _run_l1_trace(cfg, 30, horizon)
        if len(tr0["throws"]) <= idx:
            break
        y0 = _target_vec(tr0["throws"][idx])
        err = y0 - y_tgt
        if float(np.linalg.norm(err[:2])) < 0.004 and abs(float(err[2])) < 0.004:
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


def calibrate_sweet(args: tuple[str, dict, list[dict]]) -> tuple[str, dict]:
    name, patch, soft_throws = args
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    cfg = dict(load_softbase_config())
    cfg.update(patch)
    cfg["finger_opening_dv"] = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    cfg["finger_feeder_dv"] = [0.0, 0.0, 0.0]
    cfg["finger_return_dv"] = [0.0, 0.0, 0.0]

    _solve_newton_key(cfg, "open0", 0, 42, soft_throws[0], max_iters=7)
    _solve_newton_key(cfg, "open1", 1, 42, soft_throws[1], max_iters=7)
    _solve_newton_key(cfg, "feeder", 2, 70, soft_throws[2], max_iters=7)
    ret_dv = _solve_newton_key(cfg, "return3", 3, 95, soft_throws[3], max_iters=6)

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
                fr, er = _throw_dv_fix(th, sth, 0.55 if it < 5 else 0.30)
                if er < 0.35:
                    fixes.append(fr)
        if fixes:
            ret_dv = np.clip(ret_dv + np.mean(fixes, axis=0), -0.45, 0.45)
        if tr["full"] == 1 and tr["min_center_mm"] >= 118.0 and it >= 3:
            break

    _, best_cfg, best_tr = best
    ret_throws = [th for th in best_tr["throws"][3:10] if th["cat"] == "return"]
    dv_z_mean = float(np.mean([th["v"][2] - soft_throws[th["idx"]]["v"][2] for th in ret_throws if th["idx"] < len(soft_throws)])) if ret_throws else 0.0
    return name, {
        "name": name,
        "config": best_cfg,
        "l1_seed30": {
            "full": best_tr["full"],
            "steps": best_tr["steps"],
            "collisions": best_tr["collisions"],
            "b2_hop_max_mm": round(best_tr["b2_hop_max_mm"], 2),
            "min_center_mm": round(best_tr["min_center_mm"], 2),
            "wrist_peak": round(best_tr["wrist_peak"], 4),
            "min_margin_rad": round(best_tr["min_margin_rad"], 4),
            "dv_z_vs_soft": round(dv_z_mean, 3),
        },
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    soft_cfg = load_softbase_config()
    soft_tr = _run_l1_trace(soft_cfg, seed=30)
    soft_throws = soft_tr["throws"]

    base_sc = {
        "finger_cradle": True, "finger_catch_thumb": 0.10, "finger_catch_im": 0.10,
        "finger_open_thumb": 0.0, "finger_open_im": 0.0,
        "finger_opening_cradle_thumb": 0.33, "finger_opening_cradle_im": 0.33,
        "finger_opening_thumb2_scale": 0.25, "finger_opening_close_delay_s": 0.023,
        "finger_opening_open_lead_s": 0.047,
        "finger_cradle_kp_start": 0.55, "finger_cradle_kp": 3.10,
        "finger_cradle_kv_start": 0.05, "finger_cradle_kv": 0.085,
        "finger_open_kp": 4.4, "finger_open_kv": 0.072,
        "finger_close_delay_s": 0.0, "finger_close_dur_s": 0.036,
        "finger_smooth_cradle": 0.25, "finger_smooth_open": 0.42,
    }
    specs = {
        "sc_im70_t48_s110": dict(finger_cradle_im=0.70, finger_cradle_thumb=0.48, finger_cradle_thumb2_scale=1.10, finger_open_lead_s=0.062),
        "sc_im78_t48_s110": dict(finger_cradle_im=0.78, finger_cradle_thumb=0.48, finger_cradle_thumb2_scale=1.10, finger_open_lead_s=0.065),
        "sc_im84_t48_s105": dict(finger_cradle_im=0.84, finger_cradle_thumb=0.48, finger_cradle_thumb2_scale=1.05, finger_open_lead_s=0.068),
        "sc_im88_t48_s105": dict(finger_cradle_im=0.88, finger_cradle_thumb=0.48, finger_cradle_thumb2_scale=1.05, finger_open_lead_s=0.070),
        "sc_im90_t48_s105": dict(finger_cradle_im=0.90, finger_cradle_thumb=0.48, finger_cradle_thumb2_scale=1.05, finger_open_lead_s=0.072),
        "sc_im92_t48_s100": dict(finger_cradle_im=0.92, finger_cradle_thumb=0.48, finger_cradle_thumb2_scale=1.00, finger_open_lead_s=0.074),
        "sc_im95_t50_s100": dict(finger_cradle_im=0.95, finger_cradle_thumb=0.50, finger_cradle_thumb2_scale=1.00, finger_open_lead_s=0.076),
        "sc_im98_t50_s100": dict(finger_cradle_im=0.98, finger_cradle_thumb=0.50, finger_cradle_thumb2_scale=1.00, finger_open_lead_s=0.078),
    }
    grid = {k: {**base_sc, **v} for k, v in specs.items()}

    calibrated = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(calibrate_sweet, (k, p, soft_throws)) for k, p in grid.items()]
        for fut in as_completed(futs):
            name, item = fut.result()
            l1 = item["l1_seed30"]
            print(
                f"[CAL] {name:20s} full={l1['full']} steps={l1['steps']:3d} "
                f"b2_hop={l1['b2_hop_max_mm']:5.2f}mm min_c={l1['min_center_mm']:6.2f}mm "
                f"wf={l1['wrist_peak']:.3f} viol={l1['min_margin_rad']:.3f}",
                flush=True,
            )
            calibrated[name] = item

    passing = {
        k: v["config"] for k, v in calibrated.items()
        if v["l1_seed30"]["full"] == 1
        and v["l1_seed30"]["b2_hop_max_mm"] <= 3.5
        and v["l1_seed30"]["min_margin_rad"] >= 0.0
    }
    print(f"\nPassing L1 calibration & b2_hop<=3.5mm: {list(passing.keys())}", flush=True)
    if not passing:
        passing = {
            k: v["config"] for k, v in sorted(
                calibrated.items(),
                key=lambda kv: (kv[1]["l1_seed30"]["full"], kv[1]["l1_seed30"]["b2_hop_max_mm"] <= 4.5, kv[1]["l1_seed30"]["steps"]),
                reverse=True,
            )[:4]
        }

    vis_dec = {
        "decoupled_vision_filter": True,
        "l2_catch_limit": 0.10928,
        "load_orient_relax_s": 0.08,
        "wrist_margin_relax_band": 0.13,
        "wrist_margin_relax_max": 0.90,
        "catch_wrist_filter_wn": 32.0, "catch_wrist_acc_limit": 42.0,
        "wrist_filter_wn": 34.0, "wrist_acc_limit": 46.0,
        "catch_ref_filter_wn": 38.0, "catch_ref_acc_limit": 24.0,
        "ref_filter_wn": 34.0, "ref_acc_limit": 20.0,
        "catch_only_wrist_lead": True, "wrist_lead_scale": 0.72,
        "catch_limit": 0.102,
    }
    eval_cands = {k: {**cfg, **vis_dec} for k, cfg in passing.items()}
    fast_res = run_batch(eval_cands, ("l1_showcase", "l2_mild", "l3_vision_mild"), FAST_SEEDS, max_workers=8)
    l1_pass = {
        k: eval_cands[k] for k in eval_cands
        if fast_res[k]["l1_showcase"]["summary"]["full"] == len(FAST_SEEDS)
        and fast_res[k]["l1_showcase"]["summary"]["limit_violations"] == 0
    }
    print(f"\nL1 10/10 passing (fast 30-39): {list(l1_pass.keys())}", flush=True)
    pool_keys = list(l1_pass.keys()) if l1_pass else list(eval_cands.keys())
    ranked = sorted(pool_keys, key=lambda k: score_disturbed(fast_res[k], ("l2_mild", "l3_vision_mild")), reverse=True)
    for k in ranked:
        s2 = fast_res[k]["l2_mild"]["summary"]
        s3 = fast_res[k]["l3_vision_mild"]["summary"]
        l1m = calibrated[k]["l1_seed30"]
        print(
            f"  {k:20s} hop={l1m['b2_hop_max_mm']:4.2f}mm | "
            f"L2m={s2['full']}/10({s2['mean_clean']:5.1f},drop={s2['drops']}) | "
            f"L3m={s3['full']}/10({s3['mean_clean']:5.1f},drop={s3['drops']},coll={s3['collisions']})",
            flush=True,
        )

    best_name = ranked[0]
    best_raw_cfg = calibrated[best_name]["config"]
    full_l1 = run_batch({best_name: best_raw_cfg}, ("l1_showcase",), FULL_DEV_SEEDS, max_workers=8)
    (OUT_DIR / "calibrated_sweet_cradle.json").write_text(
        json.dumps({
            "best_name": best_name,
            "config": best_raw_cfg,
            "l1_seed30": calibrated[best_name]["l1_seed30"],
            "full_dev_l1": full_l1[best_name]["l1_showcase"]["summary"],
            "all_calibrated": {k: {"l1_seed30": calibrated[k]["l1_seed30"], "config": calibrated[k]["config"]} for k in calibrated},
            "fast_summary": {k: {lvl: fast_res[k][lvl]["summary"] for lvl in fast_res[k]} for k in ranked},
        }, indent=2),
        encoding="utf-8",
    )
    print(f"Saved calibrated SweetCradle ({best_name}) -> calibrated_sweet_cradle.json", flush=True)


if __name__ == "__main__":
    main()
