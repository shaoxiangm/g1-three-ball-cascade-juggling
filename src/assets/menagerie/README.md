# Industrial visual meshes

- UFACTORY xArm7 from MuJoCo Menagerie at `526cc497b73413ecd990200b926be9357c6e6b26`. See the bundled BSD-3-Clause license and reference MJCF.
- PSYONIC Ability Hand from the manufacturer's API repository at `26ca07956df2caa471b935b6dafd2ced40c887a8`. See the bundled MIT license and both large-hand URDFs.

Run `python scripts/fetch_menagerie_assets.py` from the project root to restore the pinned files. The juggling MJCF aligns and scales those original visual parts onto its articulated bodies and keeps the compliant analytical contacts and joint dynamics in the demonstration model. The vendored MJCF and URDFs serve as source references.
