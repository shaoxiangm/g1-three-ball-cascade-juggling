"""R026 Step 1: Fine-grained collision and drop forensics for R025-SoftBase on dev seeds 20-49."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path

import mujoco
import numpy as np

from src.control.ball_estimator import VISION_LEVELS
from src.controllers.cascade_controller import CascadeController, predict_landing
from src.controllers.g1_kinematics import G1Kinematics, MODEL_PATH
from src.controllers.realism import realism_options

LEVELS = ("l2_mild", "l3_vision_mild", "l3_vision_moderate")
DEV_SEEDS = list(range(20, 50))


def run_forensic_episode(args: tuple[str, int, dict]) -> dict:
    level, seed, cfg = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    startup, motor, l2_cfg, eff = realism_options(level)
    vcfg = VISION_LEVELS.get(level)
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    kin = G1Kinematics(model, data, motor)
    ctrl = CascadeController(
        kin,
        startup_mode=startup,
        l2_settings=l2_cfg,
        effects=eff,
        vision_settings=vcfg,
        controller_mode="hardened",
        recovery_config=cfg,
    )
    rng = np.random.default_rng(seed)
    ctrl.reset(rng=rng)

    touched_after_last_release = [False, False, False]
    min_palm_dist = [float("inf"), float("inf"), float("inf")]
    prev_in_hand = {0: True, 1: True, 2: False}
    last_landing_err = [None, None, None]

    coll_event = None
    drop_event = None

    for step in range(500):
        for sub in range(10):
            ctrl.step()
            # Track palm touches per ball since flight start
            for b in range(3):
                fl = ctrl.flights.get(b)
                if fl is not None:
                    p_palm = data.site_xpos[kin.palms[fl.receiver].site]
                    d_bp = float(np.linalg.norm(ctrl.ball_qpos[b][:3] - p_palm))
                    if d_bp < min_palm_dist[b]:
                        min_palm_dist[b] = d_bp
                    if ctrl.ball_qvel[b][2] < -0.2 and abs(ctrl.ball_qpos[b][2] - ctrl.pattern.catch[fl.receiver, 2]) < 0.04:
                        last_landing_err[b] = (ctrl.ball_qpos[b][:2] - ctrl.pattern.catch[fl.receiver, :2]).tolist()
                    if fl.contacted:
                        touched_after_last_release[b] = True
                elif prev_in_hand.get(b, False):
                    min_palm_dist[b] = float("inf")
                    touched_after_last_release[b] = False
                prev_in_hand[b] = any(h.ball == b for h in ctrl.hands)

            # Check physics ball-ball collision
            if ctrl.air_collisions > 0 and coll_event is None:
                # Find the closest airborne pair
                best_pair = None
                best_d = 999.0
                for a in range(3):
                    for b in range(a + 1, 3):
                        d = float(np.linalg.norm(ctrl.ball_qpos[a][:3] - ctrl.ball_qpos[b][:3]))
                        if d < best_d:
                            best_d = d
                            best_pair = (a, b)
                a, b = best_pair
                pa, va = ctrl.ball_qpos[a][:3], ctrl.ball_qvel[a][:3]
                pb, vb = ctrl.ball_qpos[b][:3], ctrl.ball_qvel[b][:3]
                fa = ctrl.flights.get(a)
                fb = ctrl.flights.get(b)
                # Order as (rising, falling) if opposite vz signs
                if va[2] >= 0 and vb[2] < 0:
                    r_b, f_b, pr, vr, pf, vf, fr, ff = a, b, pa, va, pb, vb, fa, fb
                    kind = "rising_vs_falling"
                elif vb[2] >= 0 and va[2] < 0:
                    r_b, f_b, pr, vr, pf, vf, fr, ff = b, a, pb, vb, pa, va, fb, fa
                    kind = "rising_vs_falling"
                elif va[2] >= 0 and vb[2] >= 0:
                    r_b, f_b, pr, vr, pf, vf, fr, ff = a, b, pa, va, pb, vb, fa, fb
                    kind = "both_rising"
                else:
                    r_b, f_b, pr, vr, pf, vf, fr, ff = a, b, pa, va, pb, vb, fa, fb
                    kind = "both_falling"
                rel = pr - pf
                coll_event = {
                    "step": step + 1,
                    "time_s": round(float(data.time), 3),
                    "releases": int(ctrl.releases),
                    "pair": f"{min(a,b)}-{max(a,b)}",
                    "kind": kind,
                    "rising_ball": int(r_b),
                    "falling_ball": int(f_b),
                    "rising_from_feeder": bool(fr.from_feeder) if fr else False,
                    "falling_from_feeder": bool(ff.from_feeder) if ff else False,
                    "rising_age_s": round(float(data.time - fr.released_at), 3) if (fr and fr.released_at is not None) else None,
                    "falling_age_s": round(float(data.time - ff.released_at), 3) if (ff and ff.released_at is not None) else None,
                    "vz_rising": round(float(vr[2]), 2),
                    "vz_falling": round(float(vf[2]), 2),
                    "dx_mm": round(float(rel[0] * 1000.0), 1),
                    "dy_mm": round(float(rel[1] * 1000.0), 1),
                    "dz_mm": round(float(rel[2] * 1000.0), 1),
                    "dist_mm": round(float(np.linalg.norm(rel) * 1000.0), 1),
                    "z_m": round(float(0.5 * (pr[2] + pf[2])), 3),
                }
                break

            if ctrl.dropped and drop_event is None:
                b = sorted(ctrl.dropped)[0]
                # Classify drop cause
                if any(h.ball == b for h in ctrl.hands):
                    cause = "in_hand_slip_to_floor"
                elif touched_after_last_release[b] or min_palm_dist[b] < 0.085:
                    cause = "post_touch_bounce_or_rim_roll"
                else:
                    cause = "out_of_workspace_missed_palm"
                drop_event = {
                    "step": step + 1,
                    "time_s": round(float(data.time), 3),
                    "releases": int(ctrl.releases),
                    "ball": int(b),
                    "cause": cause,
                    "min_palm_dist_mm": round(float(min_palm_dist[b] * 1000.0), 1) if min_palm_dist[b] < 10.0 else None,
                    "last_landing_err_mm": [round(x * 1000.0, 1) for x in last_landing_err[b]] if last_landing_err[b] else None,
                }
                break

        if coll_event is not None or drop_event is not None:
            break

    outcome = "full" if (coll_event is None and drop_event is None) else ("collision" if coll_event else "drop")
    return {
        "level": level,
        "seed": seed,
        "outcome": outcome,
        "steps": int(ctrl.data.time / 0.02) if outcome != "full" else 500,
        "catches": int(ctrl.catches),
        "collision": coll_event,
        "drop": drop_event,
    }


def main():
    out_dir = Path("results/g1_r026_anticollision_relay")
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(Path("results/g1_r025_compliant_event_learning/selected_softbase.json").read_text(encoding="utf-8"))["config"]

    tasks = [(lvl, s, cfg) for lvl in LEVELS for s in DEV_SEEDS]
    rows = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(run_forensic_episode, t) for t in tasks]
        for fut in as_completed(futs):
            rows.append(fut.result())
    rows.sort(key=lambda r: (LEVELS.index(r["level"]), r["seed"]))

    md = [
        "# R026 Step 1: R025-SoftBase Failure Forensics (Dev Seeds 20-49)",
        "",
    ]
    summary = {}
    for lvl in LEVELS:
        sub = [r for r in rows if r["level"] == lvl]
        n = len(sub)
        full = [r for r in sub if r["outcome"] == "full"]
        colls = [r["collision"] for r in sub if r["outcome"] == "collision"]
        drops = [r["drop"] for r in sub if r["outcome"] == "drop"]

        # Collision breakdown
        pair_counts = {}
        kind_counts = {}
        beat_bins = {"<=4 throws (opening/early)": 0, "5-8 throws (cycle 2)": 0, ">=9 throws": 0}
        dx_abs = [abs(c["dx_mm"]) for c in colls]
        dy_abs = [abs(c["dy_mm"]) for c in colls]
        dz_abs = [abs(c["dz_mm"]) for c in colls]
        ages_r = [c["rising_age_s"] for c in colls if c["rising_age_s"] is not None]
        for c in colls:
            pair_counts[c["pair"]] = pair_counts.get(c["pair"], 0) + 1
            kind_counts[c["kind"]] = kind_counts.get(c["kind"], 0) + 1
            rel = c["releases"]
            if rel <= 4:
                beat_bins["<=4 throws (opening/early)"] += 1
            elif rel <= 8:
                beat_bins["5-8 throws (cycle 2)"] += 1
            else:
                beat_bins[">=9 throws"] += 1

        # Drop breakdown
        drop_causes = {}
        drop_balls = {}
        for d in drops:
            drop_causes[d["cause"]] = drop_causes.get(d["cause"], 0) + 1
            drop_balls[str(d["ball"])] = drop_balls.get(str(d["ball"]), 0) + 1

        summary[lvl] = {
            "n": n,
            "full": len(full),
            "collisions": len(colls),
            "drops": len(drops),
            "pair_counts": pair_counts,
            "kind_counts": kind_counts,
            "beat_bins": beat_bins,
            "mean_abs_dx_dy_dz_mm": [
                round(float(np.mean(dx_abs)), 1) if dx_abs else 0.0,
                round(float(np.mean(dy_abs)), 1) if dy_abs else 0.0,
                round(float(np.mean(dz_abs)), 1) if dz_abs else 0.0,
            ],
            "mean_rising_age_s": round(float(np.mean(ages_r)), 3) if ages_r else None,
            "drop_causes": drop_causes,
            "drop_balls": drop_balls,
        }

        md.extend([
            f"## {lvl} (n={n}: full={len(full)}, coll={len(colls)}, drop={len(drops)})",
            "",
            f"- **Collision pairs**: `{pair_counts}` | **Flight state**: `{kind_counts}`",
            f"- **Collision timing (throws)**: `{beat_bins}` | **Mean rising age**: `{summary[lvl]['mean_rising_age_s']} s`",
            f"- **Mean |dx, dy, dz| at collision (mm)**: `{summary[lvl]['mean_abs_dx_dy_dz_mm']}`",
            f"- **Drop causes**: `{drop_causes}` | **Dropped balls**: `{drop_balls}`",
            "",
            "| Seed | Outcome | Step | Time (s) | Throws | Detail |",
            "|---:|---|---:|---:|---:|---|",
        ])
        for r in sub:
            if r["outcome"] == "collision":
                c = r["collision"]
                det = f"pair `{c['pair']}` ({c['kind']}) r_ball={c['rising_ball']}(age={c['rising_age_s']}s,vz={c['vz_rising']}) f_ball={c['falling_ball']}(vz={c['vz_falling']}) rel=({c['dx_mm']},{c['dy_mm']},{c['dz_mm']})mm z={c['z_m']}m"
                md.append(f"| {r['seed']} | coll | {c['step']} | {c['time_s']} | {c['releases']} | {det} |")
            elif r["outcome"] == "drop":
                d = r["drop"]
                det = f"ball={d['ball']} `{d['cause']}` min_palm={d['min_palm_dist_mm']}mm err={d['last_landing_err_mm']}"
                md.append(f"| {r['seed']} | drop | {d['step']} | {d['time_s']} | {d['releases']} | {det} |")

        md.append("")

    (out_dir / "forensics_softbase.md").write_text("\n".join(md), encoding="utf-8")
    (out_dir / "forensics_softbase.json").write_text(json.dumps({"summary": summary, "episodes": rows}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
