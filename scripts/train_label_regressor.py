"""Train the W2 18D face-crop regressor.

    # 1) render the face-crop cache once (~1-2 min on 16 cores)
    .venv/Scripts/python.exe scripts/train_label_regressor.py --build-cache
    # 2) train
    .venv/Scripts/python.exe scripts/train_label_regressor.py --config configs/label_regressor.yaml

Use ``--limit``/``--max-steps`` for a smoke run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nru.labels.regressor.dataset import build_cache  # noqa: E402
from nru.labels.regressor.train import load_config, run_training  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the W2 18D label regressor")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "label_regressor.yaml")
    parser.add_argument("--build-cache", action="store_true", help="render the face-crop cache first")
    parser.add_argument("--cache-workers", type=int, default=10)
    parser.add_argument("--overwrite-cache", action="store_true")
    parser.add_argument("--epochs", type=int, help="override train.epochs")
    parser.add_argument("--max-steps", type=int, help="stop after N optimizer steps")
    parser.add_argument("--max-train-batches", type=int, help="cap batches per epoch (smoke)")
    parser.add_argument("--limit", type=int, help="cap frames per dataset (smoke)")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--device", default=None)
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    data = config["data"]

    if args.build_cache:
        meta = build_cache(
            ROOT / data["root"],
            data["split"],
            ROOT / data["cache_dir"],
            pad=float(data.get("crop_pad", 0.30)),
            size=int(data.get("cache_size", 256)),
            quality=95,
            workers=int(args.cache_workers),
            overwrite=bool(args.overwrite_cache),
        )
        print(f"[cache] {meta}")

    summary = run_training(
        config,
        device=args.device,
        epochs=args.epochs,
        max_steps=args.max_steps,
        max_train_batches=args.max_train_batches,
        limit=args.limit,
        run_dir=args.run_dir,
        verbose=not args.quiet,
    )
    print(
        f"[train] best_epoch={summary['best_epoch']} "
        f"best_score={summary['best_score']:.5f} "
        f"time={summary['train_seconds']:.0f}s -> {summary['run_dir']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
