"""Render the TRUE 512x512 tight-framing pool (``data/pool512``).

Thin wrapper around ``scripts/generate_pool.py`` that only pre-sets defaults;
every generate_pool flag can still be given and wins over the preset:

    pool root      data/pool512          (never data/pool)
    logs           data/logs/pool512
    blend          assets/grey_model_fast.blend
    render script  scripts/render_clip_fast.py
    resolution     512, 16 TAA samples, masks on
    framing        tight512  (sensor 10.9 mm, shift_y -0.142; see blender/nru_blender.py)
    regions        regions.npz per clip
    frames / fps   from the plan (120 / 24)

Examples
--------
Subset (first 20 train plans, 3 workers):
    .venv/Scripts/python.exe scripts/generate_pool512.py --splits train --limit-per-split 20 --workers 3 --resume
Explicit clip list:
    .venv/Scripts/python.exe scripts/generate_pool512.py --clip-list tmp/a2p/clips.txt --workers 3 --resume
Full pool (645 clips), resumable:
    .venv/Scripts/python.exe scripts/generate_pool512.py --workers 3 --resume
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import generate_pool  # noqa: E402

PRESET = [
    ("--pool-root", str(REPO_ROOT / "data" / "pool512")),
    ("--logs-root", str(REPO_ROOT / "data" / "logs" / "pool512")),
    ("--blend", str(REPO_ROOT / "assets" / "grey_model_fast.blend")),
    ("--render-script", str(REPO_ROOT / "scripts" / "render_clip_fast.py")),
    ("--resolution", "512"),
    ("--samples", "16"),
    ("--framing", "tight512"),
]


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    given = {a.split("=", 1)[0] for a in argv if a.startswith("--")}
    preset: list[str] = []
    for flag, value in PRESET:
        if flag not in given:
            preset += [flag, value]
    if "--regions" not in given:
        preset.append("--regions")
    pool_root = None
    full = preset + argv
    for i, a in enumerate(full):
        if a == "--pool-root":
            pool_root = Path(full[i + 1])
        elif a.startswith("--pool-root="):
            pool_root = Path(a.split("=", 1)[1])
    if pool_root is not None and pool_root.resolve() == (REPO_ROOT / "data" / "pool").resolve():
        print("ERROR: generate_pool512 refuses to write into data/pool (the frozen 256 pool)")
        return 2
    return generate_pool.main(full)


if __name__ == "__main__":
    raise SystemExit(main())
