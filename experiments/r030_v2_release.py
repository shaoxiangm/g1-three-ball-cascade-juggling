"""R030 Close-Out: Single unified v2.0-sim2real config 5-level formal (100-109) acceptance and showcase GIF export."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path

from experiments.r024_formal_accept import eval_policy_audited
from experiments.r029_render_gifs import render_episode_gif


OUT_DIR = Path("results/g1_r030_v2_release")
GIF_DIR = OUT_DIR / "gifs"
ALL_LEVELS = ("l1_showcase", "l2_mild", "l3_vision_mild", "l3_vision_moderate", "l2_moderate")


def _eval_level(args: tuple[str, dict]) -> tuple[str, dict]:
    level, cfg = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    return level, eval_policy_audited(level, recovery_config=cfg)


def main():
    unified_path = OUT_DIR / "selected_v2_unified.json"
    raw = json.loads(unified_path.read_text(encoding="utf-8"))
    cfg = raw["config"]

    audited: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for fut in as_completed([pool.submit(_eval_level, (lvl, cfg)) for lvl in ALL_LEVELS]):
            lvl, res = fut.result()
            audited[lvl] = res
            s = res["summary"]
            print(
                f"[v2.0 Formal 100-109] {lvl:18s} full={s['completed']:2d}/10 "
                f"drop={s['drops']*10:3d}% coll={s['collisions']*10:3d}% "
                f"clean={s['longest']:3d}/{s['mean']:5.1f} med={s['median_steps']:5.1f} "
                f"viol={s['limit_violations']:2d}/10 wf={s['wrist_peak']:.1%}",
                flush=True,
            )

    # Render v2.0 obs_lab_34 offscreen GIF for l3_vision_moderate full-500 showcase (prefer seed=100 if full500)
    mod_eps = audited["l3_vision_moderate"]["episodes"]
    full_mod_eps = [
        ep for ep in mod_eps
        if ep["steps"] >= 500 and not ep["dropped"] and ep["collisions"] == 0
    ]
    if full_mod_eps:
        chosen = min(full_mod_eps, key=lambda ep: (0 if ep["seed"] == 100 else 1, -ep["cascade"], ep["seed"]))
        outcome = "full500"
    else:
        chosen = max(mod_eps, key=lambda ep: (ep["cascade"], ep["steps"]))
        outcome = "best"

    GIF_DIR.mkdir(parents=True, exist_ok=True)
    seed = int(chosen["seed"])
    steps = int(chosen["steps"])
    gif_name = f"v2_unified_l3_vision_moderate_s{seed}_{outcome}_step{steps}.gif"
    gif_path = GIF_DIR / gif_name
    stride = 3 if steps >= 400 else 2
    gif_meta = render_episode_gif(cfg, "l3_vision_moderate", seed, gif_path, width=480, height=360, stride=stride)
    gif_meta["level"] = "l3_vision_moderate"
    gif_meta["outcome"] = outcome
    gif_meta["wrist_peak"] = float(chosen["wrist_peak"])
    gif_meta["min_margin_rad"] = float(chosen["min_margin_rad"])
    gif_meta["catches"] = int(chosen["catches"])

    # Verify GIF89a header
    header = gif_path.read_bytes()[:6]
    if header != b"GIF89a":
        raise RuntimeError(f"Invalid GIF header for {gif_path}: {header!r}")
    print(
        f"[GIF] {gif_name} frames={gif_meta['frames']} size={gif_meta['bytes']/1024:.1f} KB "
        f"clean={gif_meta['clean_cascade']} catches={gif_meta['catches']} wf={gif_meta['wrist_peak']:.1%} "
        f"mrg={gif_meta['min_margin_rad']:+.2f}",
        flush=True,
    )

    lines = [
        "# v2.0-sim2real Unified Config Formal 10-Seed (100-109) Acceptance",
        "",
        f"- Unified config: `{unified_path.as_posix()}` (`{raw['name']}`)",
        "- Sensor-mode branching: strictly checks `self.vision_settings is not None`",
        "",
        "| Level | Full 500 | Drop rate | Collision rate | Longest / Mean clean | Median steps | Violating eps | Wrist peak | Min margin (rad) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lvl in ALL_LEVELS:
        s = audited[lvl]["summary"]
        lines.append(
            f"| `{lvl}` | {s['completed']}/10 | {s['drops']*10:.0f}% | {s['collisions']*10:.0f}% | "
            f"{s['longest']} / {s['mean']:.1f} | {s['median_steps']:.1f} | {s['limit_violations']}/10 | "
            f"{s['wrist_peak']:.1%} | {s['min_margin_rad']:+.4f} |"
        )
    lines.extend([
        "",
        "## Per-Episode Seeds (100-109)",
        "",
        "| Level | Seed | Steps | Clean cascade | Catches | Outcome | Wrist peak | Min margin (rad) |",
        "|---|---:|---:|---:|---:|---|---:|---:|",
    ])
    for lvl in ALL_LEVELS:
        for ep in audited[lvl]["episodes"]:
            clean = ep["cascade"] if ep["collisions"] == 0 else 0
            lines.append(
                f"| `{lvl}` | {ep['seed']} | {ep['steps']} | {clean} | {ep['catches']} | "
                f"{ep['outcome']} | {ep['wrist_peak']:.1%} | {ep['min_margin_rad']:+.4f} |"
            )

    (OUT_DIR / "formal_acceptance.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT_DIR / "formal_acceptance.json").write_text(
        json.dumps({"config_name": raw["name"], "levels": audited}, indent=2),
        encoding="utf-8",
    )
    (OUT_DIR / "gif_manifest.json").write_text(json.dumps([gif_meta], indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
