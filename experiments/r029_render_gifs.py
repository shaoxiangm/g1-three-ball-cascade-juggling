"""R029 Step 4: Pure-Python/NumPy MuJoCo offscreen GIF89a diagnostic exporter (obs_lab_34, seeds 100-109)."""

from contextlib import closing
import json
from pathlib import Path
import struct

import mujoco
import numpy as np

from src.envs.juggling_env import JugglingEnv


OUT_DIR = Path("results/g1_r029_edge_recenter_sweetspot")
GIF_DIR = OUT_DIR / "gifs"
TARGET_LEVELS = ("l2_mild", "l3_vision_mild", "l3_vision_moderate")


def _build_676_palette() -> tuple[bytes, np.ndarray]:
    # 6 x 7 x 6 = 252 colors + 4 grayscale entries = 256-entry RGB palette for crisp rendering
    r_levels = np.round(np.linspace(0, 255, 6)).astype(np.uint8)
    g_levels = np.round(np.linspace(0, 255, 7)).astype(np.uint8)
    b_levels = np.round(np.linspace(0, 255, 6)).astype(np.uint8)
    pal = bytearray(256 * 3)
    idx = 0
    for r in r_levels:
        for g in g_levels:
            for b in b_levels:
                pal[3 * idx : 3 * idx + 3] = bytes((int(r), int(g), int(b)))
                idx += 1
    while idx < 256:
        v = (idx - 252) * 64
        pal[3 * idx : 3 * idx + 3] = bytes((v, v, v))
        idx += 1
    return bytes(pal), np.array([6, 7, 6], dtype=np.int32)


_PALETTE_BYTES, _DIMS = _build_676_palette()


def _quantize_frame(rgb: np.ndarray) -> np.ndarray:
    # Fast nearest-bucket mapping onto 6x7x6 RGB lattice
    r_idx = (rgb[:, :, 0].astype(np.uint16) * 5 + 127) // 255
    g_idx = (rgb[:, :, 1].astype(np.uint16) * 6 + 127) // 255
    b_idx = (rgb[:, :, 2].astype(np.uint16) * 5 + 127) // 255
    return (r_idx * 42 + g_idx * 6 + b_idx).astype(np.uint8)


def _lzw_encode(indices: np.ndarray, min_code_size: int = 8) -> bytes:
    """Standard GIF variable-width LZW encoder operating on flat uint8 indices."""
    flat = indices.tobytes()
    clear_code = 1 << min_code_size
    eoi_code = clear_code + 1
    next_code = eoi_code + 1
    code_size = min_code_size + 1
    table: dict[bytes, int] = {bytes([i]): i for i in range(clear_code)}

    out = bytearray()
    bit_buf = 0
    bit_count = 0

    def emit(code: int) -> None:
        nonlocal bit_buf, bit_count
        bit_buf |= code << bit_count
        bit_count += code_size
        while bit_count >= 8:
            out.append(bit_buf & 0xFF)
            bit_buf >>= 8
            bit_count -= 8

    emit(clear_code)
    w = flat[:1]
    for k_byte in flat[1:]:
        k = bytes((k_byte,))
        wk = w + k
        if wk in table:
            w = wk
        else:
            emit(table[w])
            if next_code < 4096:
                table[wk] = next_code
                next_code += 1
                if next_code > (1 << code_size) and code_size < 12:
                    code_size += 1
            else:
                emit(clear_code)
                table = {bytes([i]): i for i in range(clear_code)}
                next_code = eoi_code + 1
                code_size = min_code_size + 1
            w = k
    if w:
        emit(table[w])
    emit(eoi_code)
    if bit_count > 0:
        out.append(bit_buf & 0xFF)
    # Chunk into <=255-byte GIF sub-blocks
    blocks = bytearray()
    for pos in range(0, len(out), 255):
        chunk = out[pos : pos + 255]
        blocks.append(len(chunk))
        blocks.extend(chunk)
    blocks.append(0)
    return bytes(blocks)


def write_gif89a(path: Path, frames_rgb: list[np.ndarray], fps: int = 25) -> None:
    if not frames_rgb:
        raise ValueError("No frames to encode")
    h, w, _ = frames_rgb[0].shape
    delay_cs = max(2, int(round(100.0 / fps)))  # centiseconds per frame
    buf = bytearray()
    # Header + Logical Screen Descriptor (global color table 256 colors: flags=0xF7)
    buf.extend(b"GIF89a")
    buf.extend(struct.pack("<HHBBB", w, h, 0xF7, 0, 0))
    buf.extend(_PALETTE_BYTES)
    # Netscape 2.0 infinite loop extension
    buf.extend(b"\x21\xFF\x0BNETSCAPE2.0\x03\x01\x00\x00\x00")
    for rgb in frames_rgb:
        # Graphic Control Extension (8 bytes: intro, label, size=4, packed=0, delay_cs, transp=0, term=0)
        buf.extend(struct.pack("<BBBBHBB", 0x21, 0xF9, 4, 0, delay_cs, 0, 0))
        # Image Descriptor
        buf.extend(struct.pack("<BHHHHB", 0x2C, 0, 0, w, h, 0))
        buf.append(8)  # LZW min code size
        buf.extend(_lzw_encode(_quantize_frame(rgb), 8))
    buf.append(0x3B)  # Trailer
    path.write_bytes(bytes(buf))


def _clean_cascade(r: dict) -> int:
    return int(r["cascade"]) if int(r["collisions"]) == 0 else 0


def _pick_best_and_fail(episodes: list[dict]) -> tuple[dict, dict]:
    # Best: full 500 first, else longest clean_cascade / steps
    best = max(
        episodes,
        key=lambda r: (
            int(r["steps"] >= 500 and not r["dropped"] and r["collisions"] == 0),
            _clean_cascade(r),
            r["steps"],
            -r["collisions"],
        ),
    )
    fails = [r for r in episodes if not (r["steps"] >= 500 and not r["dropped"] and r["collisions"] == 0)]
    if fails:
        # Typical failure: median-step failure (representative rather than shortest freak outlier)
        fails_sorted = sorted(fails, key=lambda r: (r["steps"], -r["collisions"]))
        fail = fails_sorted[len(fails_sorted) // 2]
    else:
        fail = min(episodes, key=lambda r: (_clean_cascade(r), r["steps"]))
    return best, fail


def render_episode_gif(cfg: dict, level: str, seed: int, out_path: Path, width: int = 480, height: int = 360, stride: int = 2) -> dict:
    frames: list[np.ndarray] = []
    with closing(JugglingEnv(phase=3, realism_level=level, controller_mode="hardened", recovery_config=cfg)) as env:
        env.reset(seed=seed)
        renderer = mujoco.Renderer(env.model, height=height, width=width)
        try:
            zero = np.zeros(env.action_space.shape, dtype=np.float32)
            step_idx = 0
            while True:
                if step_idx % stride == 0:
                    renderer.update_scene(env.data, camera="obs_lab_34")
                    frames.append(renderer.render().copy())
                _, _, d, tr, info = env.step(zero)
                step_idx += 1
                if d or tr:
                    renderer.update_scene(env.data, camera="obs_lab_34")
                    for _ in range(4):  # Pause briefly on terminal frame
                        frames.append(renderer.render().copy())
                    break
        finally:
            renderer.close()

    # Env runs at 50 Hz; stride=2 -> 25 fps real-time playback
    write_gif89a(out_path, frames, fps=max(1, int(round(50 / stride))))
    return {
        "seed": seed,
        "steps": int(info["steps"]),
        "clean_cascade": int(info["cascade_steps"]) if int(info["air_collision_steps"]) == 0 else 0,
        "dropped": bool(info["dropped"]),
        "collisions": int(info["air_collision_steps"]),
        "frames": len(frames),
        "bytes": out_path.stat().st_size,
        "path": str(out_path),
    }


def _run_one(item: tuple) -> tuple[str, dict]:
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    cfg, lvl, role, outcome, seed, fname, stride = item
    meta = render_episode_gif(cfg, lvl, seed, GIF_DIR / fname, width=480, height=360, stride=stride)
    meta["level"] = lvl
    meta["role"] = role
    meta["outcome"] = outcome
    return fname, meta


def main():
    from concurrent.futures import ProcessPoolExecutor, as_completed
    GIF_DIR.mkdir(parents=True, exist_ok=True)
    acc = json.loads((OUT_DIR / "formal_acceptance.json").read_text(encoding="utf-8"))
    cfg = acc["r029_final_config"]
    formal_r029 = acc["formal_100_109"]["r029_final"]

    tasks = []
    for lvl in TARGET_LEVELS:
        eps = formal_r029[lvl]["episodes"]
        best_ep, fail_ep = _pick_best_and_fail(eps)
        for role, ep in [("best", best_ep), ("fail", fail_ep)]:
            seed = int(ep["seed"])
            steps = int(ep["steps"])
            if ep["collisions"] > 0:
                outcome = "collision"
            elif ep["dropped"]:
                outcome = "drop"
            elif steps >= 500:
                outcome = "full500"
            else:
                outcome = "other"
            fname = f"r029_final_{lvl}_{role}_s{seed}_{outcome}_step{steps}.gif"
            # 25 fps (stride=2) for short/medium fails, ~17 fps (stride=3) for long/full episodes keeps GIF <= 4 MB
            stride = 3 if steps >= 400 else 2
            tasks.append((cfg, lvl, role, outcome, seed, fname, stride))

    manifest = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        for fut in as_completed([pool.submit(_run_one, t) for t in tasks]):
            fname, meta = fut.result()
            manifest.append(meta)
            print(
                f"[GIF] {fname:58s} frames={meta['frames']:3d} size={meta['bytes']/1024:7.1f} KB",
                flush=True,
            )

    (OUT_DIR / "gif_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
