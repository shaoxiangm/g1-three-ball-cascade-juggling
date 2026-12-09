"""Phase 5: Export 5 MuJoCo offscreen GIF89a demos, CSV telemetry logs, and pure-NumPy PNG plots."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import struct
import zlib

import mujoco
import numpy as np

from centaur_b2w.centaur_env import CentaurJugglingEnv
from experiments.r029_render_gifs import write_gif89a

OUT_DIR = Path("results/centaur_b2w")
MEDIA_DIR = OUT_DIR / "media"


# Minimal 5x7 uppercase/digit font for crisp pure-NumPy PNG labels (no matplotlib dependency)
_FONT_5X7: dict[str, tuple[str, ...]] = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    "/": ("00001", "00010", "00100", "00100", "01000", "10000", "00000"),
    "%": ("11001", "11010", "00100", "00100", "01011", "10011", "00000"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    "=": ("00000", "00000", "11111", "00000", "11111", "00000", "00000"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}


def _draw_text(img: np.ndarray, x0: int, y0: int, text: str, color: tuple[int, int, int], scale: int = 2) -> None:
    h, w, _ = img.shape
    cx = x0
    for ch in text.upper():
        pat = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for r, row in enumerate(pat):
            for c, bit in enumerate(row):
                if bit == "1":
                    y1, y2 = max(0, y0 + r * scale), min(h, y0 + (r + 1) * scale)
                    x1, x2 = max(0, cx + c * scale), min(w, cx + (c + 1) * scale)
                    if y2 > y1 and x2 > x1:
                        img[y1:y2, x1:x2] = color
        cx += 6 * scale


def _draw_line(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int], thick: int = 2) -> None:
    n = max(abs(x1 - x0), abs(y1 - y0), 1)
    xs = np.round(np.linspace(x0, x1, n + 1)).astype(int)
    ys = np.round(np.linspace(y0, y1, n + 1)).astype(int)
    h, w, _ = img.shape
    r = thick // 2
    for x, y in zip(xs, ys):
        xa, xb = max(0, x - r), min(w, x + r + 1)
        ya, yb = max(0, y - r), min(h, y + r + 1)
        if xb > xa and yb > ya:
            img[ya:yb, xa:xb] = color


def _write_png(path: Path, rgb: np.ndarray) -> None:
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))
    compressed = zlib.compress(raw, level=6)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", compressed) + chunk(b"IEND", b"")
    path.write_bytes(png)


def _plot_telemetry_png(rows: list[dict], title: str, out_path: Path) -> None:
    w, h = 1200, 840
    img = np.full((h, w, 3), 252, dtype=np.uint8)
    _draw_text(img, 28, 16, title, (25, 32, 44), scale=2)

    t = np.array([r["t_s"] for r in rows], dtype=float)
    t_max = max(float(t[-1]), 1.0)
    panels = [
        (
            "TRUNK ATTITUDE (DEG)",
            [
                ("ROLL", np.array([r["roll_deg"] for r in rows]), (30, 100, 210)),
                ("PITCH", np.array([r["pitch_deg"] for r in rows]), (210, 65, 45)),
            ],
            (-1.5, 1.5),
        ),
        (
            "CHASSIS DISP / Z-DRIFT (CM)",
            [
                ("X DISP", np.array([r["x_disp_cm"] for r in rows]), (16, 145, 95)),
                ("Z DRIFT", np.array([r["z_drift_cm"] for r in rows]), (155, 70, 195)),
            ],
            None,
        ),
        (
            "LOWER LEG AND WHEEL TORQUE (%)",
            [
                ("LEG MAX%", np.array([r["leg_tq_pct"] for r in rows]), (220, 120, 20)),
                ("WHEEL MAX%", np.array([r["wheel_tq_pct"] for r in rows]), (45, 165, 180)),
            ],
            (0.0, 50.0),
        ),
        (
            "UPPER WRIST TORQUE (%) AND CASCADE",
            [
                ("WRIST%", np.array([r["wrist_tq_pct"] for r in rows]), (185, 35, 95)),
            ],
            (0.0, 100.0),
        ),
    ]

    px0, pw = 90, w - 130
    py_start, ph_tot, gap = 58, 165, 30
    for idx, (ptitle, series_list, fixed_yl) in enumerate(panels):
        py0 = py_start + idx * (ph_tot + gap)
        # Box & horizontal grid
        img[py0 : py0 + ph_tot, px0 : px0 + pw] = (246, 248, 251)
        _draw_line(img, px0, py0, px0 + pw, py0, (190, 198, 210), 1)
        _draw_line(img, px0, py0 + ph_tot, px0 + pw, py0 + ph_tot, (90, 100, 115), 1)
        _draw_line(img, px0, py0, px0, py0 + ph_tot, (90, 100, 115), 1)
        _draw_line(img, px0 + pw, py0, px0 + pw, py0 + ph_tot, (190, 198, 210), 1)

        if fixed_yl is None:
            all_y = np.concatenate([s[1] for s in series_list])
            lo, hi = float(np.min(all_y)), float(np.max(all_y))
            span = max(2.0, hi - lo)
            ylo, yhi = lo - 0.12 * span, hi + 0.12 * span
        else:
            ylo, yhi = fixed_yl
        for g in (0.25, 0.5, 0.75):
            gy = int(py0 + g * ph_tot)
            _draw_line(img, px0 + 1, gy, px0 + pw - 1, gy, (224, 229, 238), 1)
        for sec in range(2, int(t_max) + 1, 2):
            gx = int(px0 + (sec / t_max) * pw)
            _draw_line(img, gx, py0 + 1, gx, py0 + ph_tot - 1, (224, 229, 238), 1)

        _draw_text(img, px0 + 8, py0 + 6, ptitle, (35, 42, 55), scale=1)
        _draw_text(img, 14, py0 + 2, f"{yhi:+.1f}", (70, 75, 90), scale=1)
        _draw_text(img, 14, py0 + ph_tot - 10, f"{ylo:+.1f}", (70, 75, 90), scale=1)

        lx = px0 + 340
        for sname, vals, col in series_list:
            xs = (px0 + (t / t_max) * (pw - 2)).astype(int)
            norm = np.clip((vals - ylo) / max(1e-6, yhi - ylo), 0.0, 1.0)
            ys = (py0 + ph_tot - 2 - norm * (ph_tot - 4)).astype(int)
            for k in range(len(xs) - 1):
                _draw_line(img, int(xs[k]), int(ys[k]), int(xs[k + 1]), int(ys[k + 1]), col, 2)
            _draw_line(img, lx, py0 + 10, lx + 20, py0 + 10, col, 3)
            _draw_text(img, lx + 26, py0 + 6, f"{sname} ({float(np.max(np.abs(vals))):.2f})", col, scale=1)
            lx += 220

    _draw_text(img, px0, h - 18, f"TIME 0.0 TO {t_max:.1f} S (CENTAUR B2-W + G1 V2.0)", (50, 58, 70), scale=1)
    _write_png(out_path, img)


def _record_episode(
    *,
    env_kwargs: dict,
    seed: int,
    gif_path: Path | None = None,
    camera: str = "obs_lab_34",
    csv_path: Path | None = None,
    png_path: Path | None = None,
    png_title: str = "",
    stride: int = 2,
    fps: int = 25,
) -> dict:
    env = CentaurJugglingEnv(**env_kwargs)
    frames: list[np.ndarray] = []
    rows: list[dict] = []
    renderer = mujoco.Renderer(env.model, height=360, width=480) if gif_path is not None else None
    try:
        env.reset(seed=seed)
        zero = np.zeros(env.action_space.shape, dtype=np.float32)
        for step_idx in range(env.max_episode_steps):
            _, _, term, trunc, info = env.step(zero)
            if renderer is not None and (step_idx % stride == 0 or term or trunc):
                renderer.update_scene(env.data, camera=camera)
                frames.append(renderer.render().copy())
            st = env.lower.get_trunk_state()
            wrist_now = float(
                np.max(np.abs(env.data.actuator_force[env.wrist_acts]) / env.wrist_ratings)
            ) * 100.0
            rows.append({
                "step": step_idx + 1,
                "t_s": round((step_idx + 1) * 0.02, 3),
                "roll_deg": round(float(np.degrees(st["roll"])), 4),
                "pitch_deg": round(float(np.degrees(st["pitch"])), 4),
                "z_drift_cm": round((st["z"] - env.z_origin) * 100.0, 4),
                "x_disp_cm": round((st["x"] - env.x_origin) * 100.0, 4),
                "leg_tq_pct": round(float(np.max(np.abs(env.lower.last_leg_torques) / env.lower.all_leg_limits[:, 1])) * 100.0, 2),
                "wheel_tq_pct": round(float(np.max(np.abs(env.lower.last_wheel_torques) / env.lower.all_wheel_limits[:, 1])) * 100.0, 2),
                "wrist_tq_pct": round(wrist_now, 2),
                "cascade_steps": int(info["cascade_steps"]),
                "catches": int(info["catches"]),
            })
            if term or trunc:
                break
        if gif_path is not None:
            write_gif89a(gif_path, frames, fps=fps)
        if csv_path is not None and rows:
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
        if png_path is not None and rows:
            _plot_telemetry_png(rows, png_title, png_path)
        return {
            "seed": seed,
            "camera": camera,
            "frames": len(frames),
            "gif": str(gif_path) if gif_path else None,
            "gif_kb": round(gif_path.stat().st_size / 1024.0, 1) if gif_path and gif_path.exists() else 0.0,
            **info,
        }
    finally:
        if renderer is not None:
            renderer.close()
        env.close()


def main() -> None:
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [
        dict(
            name="mode_a_l1_overview",
            env_kwargs={"realism_level": "l1_showcase", "lower_mode": "A", "max_episode_steps": 500},
            seed=101,
            gif_path=MEDIA_DIR / "mode_a_l1_overview.gif",
            camera="obs_lab_34",
            csv_path=OUT_DIR / "telemetry_mode_a.csv",
            png_path=OUT_DIR / "telemetry_mode_a.png",
            png_title="CENTAUR B2-W + G1 MODE A (L1_SHOWCASE, SEED 101)",
        ),
        dict(
            name="mode_a_side_closeup",
            env_kwargs={"realism_level": "l1_showcase", "lower_mode": "A", "max_episode_steps": 500},
            seed=101,
            gif_path=MEDIA_DIR / "mode_a_side_closeup.gif",
            camera="obs_side",
        ),
        dict(
            name="mode_a_noisy_best",
            env_kwargs={"realism_level": "l3_vision_mild", "lower_mode": "A", "max_episode_steps": 500},
            seed=101,
            gif_path=MEDIA_DIR / "mode_a_noisy_best.gif",
            camera="obs_lab_34",
        ),
        dict(
            name="mode_b_active_chase",
            env_kwargs={
                "realism_level": "l1_showcase",
                "lower_mode": "B",
                "max_episode_steps": 750,
                "world_x_drift_accel": 0.15,
                "drift_start_s": 2.5,
            },
            seed=109,
            gif_path=MEDIA_DIR / "mode_b_active_chase.gif",
            camera="obs_lab_34",
            csv_path=OUT_DIR / "telemetry_mode_b_chase.csv",
        ),
        dict(
            name="mode_b_push_recovery",
            env_kwargs={
                "realism_level": "l1_showcase",
                "lower_mode": "B",
                "max_episode_steps": 500,
                "push_time_s": 3.5,
                "push_dur_s": 0.20,
                "push_force_x": 60.0,
            },
            seed=101,
            gif_path=MEDIA_DIR / "mode_b_push_recovery.gif",
            camera="obs_lab_34",
            csv_path=OUT_DIR / "telemetry_mode_b.csv",
            png_path=OUT_DIR / "telemetry_mode_b.png",
            png_title="CENTAUR B2-W + G1 MODE B (60N PUSH AT 3.5S, SEED 101)",
        ),
    ]

    manifest = {}
    for j in jobs:
        name = j.pop("name")
        res = _record_episode(**j)
        manifest[name] = res
        print(f"{name:22s}: steps={res['steps']} clean={res['cascade_steps']} frames={res['frames']} size={res['gif_kb']} KB")

    (OUT_DIR / "media_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
