"""R028 Physical Forensics: Ball 2 micro-hover, release lag, and lateral slip comparison on seeds 30-39."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

from experiments.r027_physics_forensics import LEVELS, eval_physics_task


OUT_DIR = Path("results/g1_r028_deep_cradle_mod_filter")


def main():
    r025_dir = Path("results/g1_r025_compliant_event_learning")
    r027_dir = Path("results/g1_r027_dex3_cradle_scoop_dx")

    variants = {
        "R025-SoftBase": json.loads((r025_dir / "selected_softbase.json").read_text(encoding="utf-8"))["config"],
        "R027 Final": json.loads((r027_dir / "selected_r027_final.json").read_text(encoding="utf-8"))["config"],
        "R028 DC Only": json.loads((OUT_DIR / "selected_r028_deep_cradle.json").read_text(encoding="utf-8"))["config"],
        "R028 Final": json.loads((OUT_DIR / "selected_r028_final.json").read_text(encoding="utf-8"))["config"],
    }

    tasks = [(label, cfg, lvl) for label, cfg in variants.items() for lvl in LEVELS]
    res: dict[str, dict] = {label: {} for label in variants}
    with ProcessPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(eval_physics_task, t) for t in tasks]
        for fut in as_completed(futs):
            label, lvl, metrics = fut.result()
            res[label][lvl] = metrics

    lines = [
        "# R028 Physical Mechanism Forensics (Dev Seeds 30-39)",
        "",
        "| Level | Variant | Full | Drop | Coll | B2 Hover Mean / Max (mm) | Release Lag (ms) | Y-Inward Slip Mean (Std) (mm) | dv_in (m/s) | dv_z (m/s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lvl in LEVELS:
        for label in variants:
            m = res[label][lvl]
            lines.append(
                f"| {lvl} | {label} | {m['full']}/10 | {m['drops']} | {m['collisions']} | "
                f"{m['b2_hop_mean_mm']:.2f} / {m['b2_hop_max_mm']:.2f} | {m['lag_mean_ms']:+.1f} | "
                f"{m['dy_in_mean_mm']:+.1f} ({m['dy_in_std_mm']:.1f}) | {m['dv_in_mean_mps']:+.3f} | {m['dv_z_mean_mps']:+.3f} |"
            )

    (OUT_DIR / "physics_forensics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT_DIR / "physics_forensics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
