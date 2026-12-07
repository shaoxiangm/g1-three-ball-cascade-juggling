"""Fetch the pinned Menagerie xArm7 and manufacturer PSYONIC visual assets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import struct
import time
from urllib.error import URLError
from urllib.request import urlopen

ARM_REV = "526cc497b73413ecd990200b926be9357c6e6b26"
HAND_REV = "26ca07956df2caa471b935b6dafd2ced40c887a8"
ARM = "ufactory_xarm7"
HAND = "psyonic_ability_hand"
HAND_MESHES = (
    "FB_palm_ref.STL", "FB_palm_ref_MIR.STL", "wristmesh.STL",
    "idx-F1.STL", "idx-F2-Lg.STL", "idx-F2.STL",
    "thumb-F1.STL", "thumb-F1-MIR.STL", "thumb-F2-left.STL", "thumb-F2-right.STL",
    "idx-F1-hull.STL", "idx-F2-hull.STL", "idx-F2-Lg-hull.STL",
    "palm_hull.STL", "palm_hull_mir.STL",
    "thumb-F1-hull.STL", "thumb-F1-MIR-hull.STL", "thumb-F2-hull.STL",
)
ROOT = Path(__file__).resolve().parents[1] / "src" / "assets" / "menagerie"


def entries():
    arm_url = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{ARM_REV}/{ARM}"
    hand_url = f"https://raw.githubusercontent.com/psyonicinc/ability-hand-api/{HAND_REV}"
    for name in (
        "LICENSE", "xarm7_nohand.xml", "assets/link_base.stl",
        *(f"assets/link{i}.stl" for i in range(1, 8)), "assets/end_tool.stl",
    ):
        yield f"{arm_url}/{name}", Path(ARM) / name
    yield f"{hand_url}/LICENSE", Path(HAND) / "LICENSE"
    for side in ("left", "right"):
        name = f"ability_hand_{side}_large.urdf"
        yield f"{hand_url}/URDF/{name}", Path(HAND) / name
    for name in HAND_MESHES:
        yield f"{hand_url}/URDF/models/{name}", Path(HAND) / "models" / name


def valid(data: bytes, path: Path) -> bool:
    if path.suffix.lower() == ".stl":
        return len(data) > 84 and len(data) == 84 + 50 * struct.unpack_from("<I", data, 80)[0]
    return len(data) > 100 and not data.lstrip().lower().startswith(b"<!doctype html")


def fetch(url: str, path: Path, root: Path):
    target = root / path
    if target.is_file() and valid(target.read_bytes(), path):
        return
    for attempt in range(4):
        try:
            with urlopen(url, timeout=30) as response:
                content = response.read()
            if not valid(content, path):
                raise ValueError(f"Invalid asset: {url}")
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_suffix(target.suffix + ".part")
            temp.write_bytes(content)
            temp.replace(target)
            return
        except (URLError, OSError, ValueError) as error:
            if attempt == 3:
                raise RuntimeError(f"Could not fetch {path}") from error
            time.sleep(2**attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    assets = list(entries())
    with ThreadPoolExecutor(max_workers=6) as pool:
        pending = [pool.submit(fetch, url, path, args.output_dir) for url, path in assets]
        for task in pending:
            task.result()
    print(f"Verified {len(assets)} pinned assets in {args.output_dir}")


if __name__ == "__main__":
    main()
