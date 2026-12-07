"""Download the pinned Unitree model, its license, and all referenced STL files."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
import struct
import time
from urllib.request import urlopen
import xml.etree.ElementTree as ET

REVISION = "526cc497b73413ecd990200b926be9357c6e6b26"
BASE = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{REVISION}/unitree_g1"
OUTPUT = Path(__file__).resolve().parents[1] / "src" / "assets" / "unitree_g1"


def valid(data: bytes, name: str) -> bool:
    if name.endswith(".xml"):
        return ET.fromstring(data).tag == "mujoco"
    if name.lower().endswith(".stl"):
        return len(data) > 84 and len(data) == 84 + 50 * struct.unpack_from("<I", data, 80)[0]
    return len(data) > 100 and b"Redistribution" in data


def fetch(name: str) -> bytes:
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Invalid asset path: {name}")
    path = OUTPUT / relative
    for attempt in range(4):
        try:
            if path.is_file():
                data = path.read_bytes()
                try:
                    if valid(data, name):
                        return data
                except ET.ParseError:
                    pass
            with urlopen(f"{BASE}/{name}", timeout=30) as reply:
                data = reply.read()
            if not valid(data, name):
                raise ValueError(f"Invalid upstream content: {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            pending = path.with_suffix(path.suffix + ".part")
            pending.write_bytes(data)
            pending.replace(path)
            return data
        except (OSError, ValueError, ET.ParseError) as exc:
            if attempt == 3:
                raise RuntimeError(f"Failed to fetch {name}") from exc
            time.sleep(2**attempt)
    raise AssertionError("Unreachable")


def main() -> None:
    root = ET.fromstring(fetch("g1_with_hands.xml"))
    meshdir = root.find("compiler").get("meshdir", "")
    names = sorted({str(PurePosixPath(meshdir, mesh.attrib["file"]))
                    for mesh in root.findall("./asset/mesh")})
    fetch("LICENSE")
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, names))
    print(f"Verified G1 source, license and {len(names)} meshes")


if __name__ == "__main__":
    main()
