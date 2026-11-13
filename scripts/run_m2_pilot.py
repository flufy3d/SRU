"""One-command M2 pilot orchestration for Base Family v2.

Steps:
1. assemble ``data/b8/mingyue`` from A/B outputs;
2. run C's ``--check-data`` (fails with exit 2 until B's per-frame LDI exists);
3. run a 2-step real-data smoke;
4. optionally run the 500-step M2 pilot.

This script is intentionally thin: it does not modify A/B/C/D code and it does
not hide failures.  Use ``--dry-run`` to print the commands only.

Examples::

    .venv/Scripts/python.exe scripts/run_m2_pilot.py --dry-run
    .venv/Scripts/python.exe scripts/run_m2_pilot.py --smoke-only
    .venv/Scripts/python.exe scripts/run_m2_pilot.py --train
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
CONFIG = ROOT / "configs" / "neural_shader_mingyue.yaml"
BUILD = ROOT / "scripts" / "build_b8_dataset.py"
DATASET = ROOT / "data" / "b8" / "mingyue"

DEFAULT_CLIPS = [
    "clip_000000",
    "clip_000001",
    "pilot_04_turn_pitch",
    "pilot_05_heldout",
    "pilot_06_expr",
    "pilot_07_neutral",
    "pilot_08_heldout_turn",
]
DEFAULT_VAL = ["pilot_05_heldout", "pilot_08_heldout_turn"]


def run(cmd: list[str], *, dry: bool, check: bool = True) -> int:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    if dry:
        return 0
    return subprocess.run([str(c) for c in cmd], cwd=str(ROOT), check=check).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", nargs="*", default=DEFAULT_CLIPS)
    parser.add_argument("--val-clips", nargs="*", default=DEFAULT_VAL)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--out-root", type=Path, default=DATASET)
    parser.add_argument("--control-root", type=Path, default=None)
    parser.add_argument("--h3-labels", type=Path, default=None)
    parser.add_argument("--residual-root", type=Path, default=None)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--skip-check", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--smoke-steps", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not PY.is_file():
        raise SystemExit(f"python not found: {PY}")
    if not args.config.is_file():
        raise SystemExit(f"config not found: {args.config}")

    if not args.skip_build:
        code = run(
            [
                PY,
                BUILD,
                "--clips",
                *args.clips,
                "--val-clips",
                *args.val_clips,
                "--out-root",
                str(args.out_root),
                *(["--control-root", str(args.control_root)] if args.control_root else []),
                *(["--h3-labels", str(args.h3_labels)] if args.h3_labels else []),
                *(["--residual-root", str(args.residual_root)] if args.residual_root else []),
                "--force",
            ],
            dry=args.dry_run,
            check=False,
        )
        # build_b8_dataset returns 1 when optional sources (e.g. pilot_08) are
        # missing; only fail on a hard error (no clips at all).
        if code not in (0, 1):
            return code

    if not args.skip_check:
        code = run(
            [PY, "-m", "nru.train_shader", "--config", str(args.config), "--check-data"],
            dry=args.dry_run,
            check=False,
        )
        if code != 0:
            print(
                "\nM2 data check failed. Wait for B's per-frame residual LDI, "
                "then rerun this command.",
                file=sys.stderr,
            )
            return code

    smoke_dir = ROOT / "runs" / "neural_shader" / f"{args.out_root.name}_smoke"
    code = run(
        [
            PY,
            "-m",
            "nru.train_shader",
            "--config",
            str(args.config),
            "--max-steps",
            str(args.smoke_steps),
            "--run-dir",
            str(smoke_dir),
        ],
        dry=args.dry_run,
        check=False,
    )
    if code != 0:
        return code
    if args.smoke_only or not args.train:
        print("\nSmoke complete. Re-run with --train to start the M2 pilot.")
        return 0

    run_dir = ROOT / "runs" / "neural_shader" / f"{args.out_root.name}_pilot"
    return run(
        [
            PY,
            "-m",
            "nru.train_shader",
            "--config",
            str(args.config),
            "--max-steps",
            str(args.max_steps),
            "--run-dir",
            str(run_dir),
        ],
        dry=args.dry_run,
        check=False,
    )


if __name__ == "__main__":
    raise SystemExit(main())
