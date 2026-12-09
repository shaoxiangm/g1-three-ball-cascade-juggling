"""Fine-tune SweetCradle sweet spot (im 0.90 vs 0.96-1.02 with high thumb/early crisp open) for b2_hop<=3.5mm & L1 30/30."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

from experiments.r026_common import FAST_SEEDS, FULL_DEV_SEEDS, load_softbase_config, run_batch, score_disturbed
from experiments.r028_calibrate_deep_cradle import _run_l1_trace
from experiments.r029_calibrate_sweet_cradle import calibrate_sweet


OUT_DIR = Path("results/g1_r029_edge_recenter_sweetspot")


def main():
    soft_cfg = load_softbase_config()
    soft_throws = _run_l1_trace(soft_cfg, seed=30)["throws"]

    base_sc = {
        "finger_cradle": True, "finger_catch_thumb": 0.10, "finger_catch_im": 0.10,
        "finger_open_thumb": 0.0, "finger_open_im": 0.0,
        "finger_opening_cradle_thumb": 0.33, "finger_opening_cradle_im": 0.33,
        "finger_opening_thumb2_scale": 0.25, "finger_opening_close_delay_s": 0.023,
        "finger_opening_open_lead_s": 0.047,
        "finger_cradle_kp_start": 0.55, "finger_cradle_kp": 3.15,
        "finger_cradle_kv_start": 0.05, "finger_cradle_kv": 0.085,
        "finger_open_kv": 0.070,
        "finger_close_delay_s": 0.0, "finger_close_dur_s": 0.036,
        "finger_smooth_cradle": 0.25, "finger_smooth_open": 0.48,
    }
    specs = {
        "sc_im96_t52_s115_ol84": dict(finger_cradle_im=0.96, finger_cradle_thumb=0.52, finger_cradle_thumb2_scale=1.15, finger_open_lead_s=0.084, finger_open_kp=4.8),
        "sc_im98_t52_s110_ol84": dict(finger_cradle_im=0.98, finger_cradle_thumb=0.52, finger_cradle_thumb2_scale=1.10, finger_open_lead_s=0.084, finger_open_kp=4.8),
        "sc_im100_t50_s110_ol85": dict(finger_cradle_im=1.00, finger_cradle_thumb=0.50, finger_cradle_thumb2_scale=1.10, finger_open_lead_s=0.085, finger_open_kp=5.0),
        "sc_im102_t50_s105_ol86": dict(finger_cradle_im=1.02, finger_cradle_thumb=0.50, finger_cradle_thumb2_scale=1.05, finger_open_lead_s=0.086, finger_open_kp=5.0),
        "sc_im102_t52_s105_ol88": dict(finger_cradle_im=1.02, finger_cradle_thumb=0.52, finger_cradle_thumb2_scale=1.05, finger_open_lead_s=0.088, finger_open_kp=5.2),
        "sc_im90_t52_s120_kp34": dict(finger_cradle_im=0.90, finger_cradle_thumb=0.52, finger_cradle_thumb2_scale=1.20, finger_cradle_kp=3.4, finger_open_lead_s=0.072, finger_open_kp=4.6),
    }
    grid = {k: {**base_sc, **v} for k, v in specs.items()}
    prev = json.loads((OUT_DIR / "calibrated_sweet_cradle.json").read_text(encoding="utf-8"))["all_calibrated"]

    calibrated = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for fut in as_completed([pool.submit(calibrate_sweet, (k, p, soft_throws)) for k, p in grid.items()]):
            name, item = fut.result()
            l1 = item["l1_seed30"]
            print(
                f"[CAL] {name:23s} full={l1['full']} steps={l1['steps']:3d} "
                f"b2_hop={l1['b2_hop_max_mm']:5.2f}mm dvz={l1['dv_z_vs_soft']:+.3f} "
                f"min_c={l1['min_center_mm']:6.2f}mm wf={l1['wrist_peak']:.3f}",
                flush=True,
            )
            calibrated[name] = item

    # Include sc_im90_t48_s105 from previous run as shallow-sweet comparison
    calibrated["sc_im90_t48_s105"] = prev["sc_im90_t48_s105"]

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
    passing = {
        k: {**v["config"], **vis_dec}
        for k, v in calibrated.items()
        if v["l1_seed30"]["full"] == 1 and v["l1_seed30"]["min_margin_rad"] >= 0.0
    }
    print(f"\nPassing L1 seed=30: {list(passing.keys())}", flush=True)
    fast_res = run_batch(passing, ("l1_showcase", "l2_mild", "l3_vision_mild"), FAST_SEEDS, max_workers=8)
    l1_ok = [
        k for k in passing
        if fast_res[k]["l1_showcase"]["summary"]["full"] == len(FAST_SEEDS)
        and fast_res[k]["l1_showcase"]["summary"]["limit_violations"] == 0
    ]
    print(f"\nL1 10/10 passing (fast 30-39): {l1_ok}", flush=True)
    if not l1_ok:
        l1_ok = list(passing.keys())

    # Verify full 30-seed L1 showcase for all 10/10 candidates in parallel!
    full_l1 = run_batch({k: calibrated[k]["config"] for k in l1_ok}, ("l1_showcase",), FULL_DEV_SEEDS, max_workers=8)
    l1_30 = [
        k for k in l1_ok
        if full_l1[k]["l1_showcase"]["summary"]["full"] == len(FULL_DEV_SEEDS)
        and full_l1[k]["l1_showcase"]["summary"]["limit_violations"] == 0
    ]
    print(f"\nL1 30/30 passing (20-49): {l1_30}", flush=True)
    ranked = sorted(l1_30 if l1_30 else l1_ok, key=lambda k: (calibrated[k]["l1_seed30"]["b2_hop_max_mm"] <= 3.5, score_disturbed(fast_res[k], ("l2_mild", "l3_vision_mild"))), reverse=True)
    best_name = ranked[0]
    (OUT_DIR / "calibrated_sweet_cradle.json").write_text(
        json.dumps({
            "best_name": best_name,
            "config": calibrated[best_name]["config"],
            "l1_seed30": calibrated[best_name]["l1_seed30"],
            "l1_30_passing": {k: calibrated[k]["config"] for k in l1_30},
            "full_dev_l1": {k: full_l1[k]["l1_showcase"]["summary"] for k in full_l1},
            "fast_summary": {k: {lvl: fast_res[k][lvl]["summary"] for lvl in fast_res[k]} for k in ranked},
            "all_calibrated": {k: {"l1_seed30": calibrated[k]["l1_seed30"], "config": calibrated[k]["config"]} for k in calibrated},
        }, indent=2),
        encoding="utf-8",
    )
    print(f"Saved sweet spot winner: {best_name} (hop={calibrated[best_name]['l1_seed30']['b2_hop_max_mm']}mm)", flush=True)


if __name__ == "__main__":
    main()
