"""Freeze the held-out test sets into SHA256 manifests.

Once frozen, any byte change in a meta file, params file, frame PNG or mask
PNG makes ``--verify`` fail.  The script refuses to overwrite an existing
frozen manifest unless ``--force`` is explicitly passed; normal iteration
should create a new version file instead (e.g. combo_test_v1.json).

Examples
--------
python scripts/freeze_testset.py
python scripts/freeze_testset.py --verify
python scripts/freeze_testset.py --combo-root data/testsets/combo --skip-mocap
"""

from __future__ import annotations

import argparse
import getpass
import os
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nru.data.manifest import build_manifest, load_manifest, save_manifest, utc_now, verify_manifest

COMBO_CANDIDATES = (
    REPO_ROOT / "data" / "pool" / "combo_test",
    REPO_ROOT / "data" / "testsets" / "combo",
    REPO_ROOT / "data" / "pool" / "combo",
)
MOCAP_CANDIDATES = (
    REPO_ROOT / "data" / "pool" / "mocap_test",
    REPO_ROOT / "data" / "testsets" / "mocap",
    REPO_ROOT / "data" / "pool" / "mocap",
)


def resolve_root(explicit: Path | None, candidates: Sequence[Path]) -> Path:
    if explicit is not None:
        return explicit
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.rglob("meta.json")):
            return candidate
    return candidates[0]


def count_clips(root: Path) -> int:
    return sum(1 for _ in root.rglob("meta.json")) if root.is_dir() else 0


def has_clips(root: Path) -> bool:
    return count_clips(root) > 0


def freeze(
    root: Path,
    out_path: Path,
    name: str,
    *,
    frozen_by: str,
    force: bool = False,
    allow_empty: bool = False,
    expected_clips: int | None = None,
) -> dict[str, Any]:
    if out_path.exists() and not force:
        raise FileExistsError(
            f"refusing to overwrite frozen manifest {out_path}; "
            "bump the version (new filename) or pass --force"
        )
    if not root.is_dir():
        raise FileNotFoundError(f"test-set root does not exist: {root}")
    if not has_clips(root) and not allow_empty:
        raise FileNotFoundError(f"no clips (meta.json) found under {root}")

    try:
        source_root = root.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        source_root = root.resolve().as_posix()
    manifest = build_manifest(
        root,
        name,
        extra={
            "frozen_at": utc_now(),
            "frozen_by": frozen_by,
            "source_root": source_root,
            "split": name.replace("_v0", ""),
        },
    )
    if expected_clips is not None and int(manifest["total_clips"]) != int(expected_clips):
        raise RuntimeError(
            f"{name}: found {manifest['total_clips']} clips, expected {expected_clips}; "
            "refusing to freeze a partial test set (use --allow-partial only for tests)"
        )
    errors = verify_manifest(manifest, root)
    if errors:
        raise RuntimeError("freshly built manifest does not verify:\n  " + "\n  ".join(errors))
    save_manifest(manifest, out_path)
    loaded = load_manifest(out_path)
    errors = verify_manifest(loaded, root)
    if errors:
        raise RuntimeError("saved manifest does not verify:\n  " + "\n  ".join(errors))
    return loaded


def verify(out_path: Path, root: Path | None = None) -> list[str]:
    if not out_path.is_file():
        return [f"manifest not found: {out_path}"]
    manifest = load_manifest(out_path)
    if root is None:
        source_root = manifest.get("source_root")
        if not source_root:
            return [f"{out_path}: manifest has no source_root; pass --root"]
        root = Path(source_root)
        if not root.is_absolute():
            root = REPO_ROOT / root
    return verify_manifest(manifest, root)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Freeze combo/mocap test-set manifests")
    parser.add_argument("--combo-root", type=Path, default=None)
    parser.add_argument("--mocap-root", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "manifests")
    parser.add_argument("--combo-out", type=Path, default=None)
    parser.add_argument("--mocap-out", type=Path, default=None)
    parser.add_argument("--frozen-by", type=str, default=None)
    parser.add_argument("--skip-combo", action="store_true")
    parser.add_argument("--skip-mocap", action="store_true")
    parser.add_argument("--allow-empty", action="store_true")
    parser.add_argument("--allow-partial", action="store_true", help="allow fewer clips than expected (tests only)")
    parser.add_argument("--expected-combo", type=int, default=40)
    parser.add_argument("--expected-mocap", type=int, default=5)
    parser.add_argument("--force", action="store_true", help="overwrite an existing frozen manifest")
    parser.add_argument("--verify", action="store_true", help="verify existing manifests instead of freezing")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    combo_out = args.combo_out or args.out_dir / "combo_test_v0.json"
    mocap_out = args.mocap_out or args.out_dir / "mocap_test_v0.json"

    if args.verify:
        failed = False
        for out_path in ([] if args.skip_combo else [combo_out]) + ([] if args.skip_mocap else [mocap_out]):
            errors = verify(out_path)
            if errors:
                failed = True
                print(f"FAIL {out_path}")
                for error in errors:
                    print(f"  - {error}")
            else:
                manifest = load_manifest(out_path)
                print(f"OK   {out_path} ({manifest.get('total_clips')} clips, {manifest.get('total_frames')} frames)")
        return 1 if failed else 0

    frozen_by = args.frozen_by or os.environ.get("NRU_FROZEN_BY") or getpass.getuser() or "A1"
    outputs: list[tuple[str, Path, Path, int | None]] = []
    if not args.skip_combo:
        outputs.append(
            ("combo_test_v0", resolve_root(args.combo_root, COMBO_CANDIDATES), combo_out,
             None if args.allow_partial else args.expected_combo)
        )
    if not args.skip_mocap:
        outputs.append(
            ("mocap_test_v0", resolve_root(args.mocap_root, MOCAP_CANDIDATES), mocap_out,
             None if args.allow_partial else args.expected_mocap)
        )

    # Preflight every split before writing anything, so a partial pool never
    # leaves one manifest frozen and the other one missing.
    not_ready = False
    for name, root, out_path, expected in outputs:
        found = count_clips(root)
        if found == 0:
            not_ready = True
            print(
                f"WAITING: {name}: no rendered clips under {root} "
                f"(expected {out_path}, clips={expected})"
            )
        elif expected is not None and found != expected:
            not_ready = True
            print(
                f"NOT READY: {name}: found {found} clips under {root}, expected {expected}; "
                "refusing to freeze a partial test set"
            )
    if not_ready and not args.allow_empty:
        return 2

    for name, root, out_path, expected in outputs:
        try:
            manifest = freeze(
                root,
                out_path,
                name,
                frozen_by=frozen_by,
                force=args.force,
                allow_empty=args.allow_empty,
                expected_clips=expected,
            )
        except (FileExistsError, FileNotFoundError, RuntimeError) as exc:
            print(f"ERROR: {exc}")
            return 2
        print(
            f"froze {out_path}: {manifest['total_clips']} clips, "
            f"{manifest['total_frames']} frames, by {frozen_by}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
