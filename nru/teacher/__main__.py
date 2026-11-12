"""Command line entry point: ``python -m nru.teacher``."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .b1 import main as b1_main
from .client import RunningHubClient
from .config import load_config
from .registry import ModelRegistry


def cmd_check(_args: argparse.Namespace) -> int:
    config = load_config()
    registry = ModelRegistry(config.registry_path)
    with RunningHubClient(config, registry) as client:
        account = client.check()
    points = RunningHubClient.points(account)
    print(
        json.dumps(
            {
                "status": "ready" if points > 0 else "no_quota",
                "key_prefix": config.masked_key,
                "points": points,
                "remainPoint": account.get("remainPoint"),
                "remainMoney": account.get("remainMoney"),
                "remainCoins": account.get("remainCoins"),
                "apiType": account.get("apiType"),
                "runningTasks": account.get("currentTaskCounts"),
                "base_url": config.base_url,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    parser = argparse.ArgumentParser(prog="python -m nru.teacher")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="check API key, quota and concurrency").set_defaults(func=cmd_check)
    b1 = sub.add_parser("b1", help="generate B1 reference images in three styles")
    b1.add_argument("--styles", default="anime,3dcg,photo")
    b1.add_argument("--variants", type=int, default=2)
    b1.add_argument("--budget-cny", type=float, default=10.0)
    b1.add_argument("--out-dir", default=None)
    b1.add_argument("--dry-run", action="store_true")
    b1.add_argument("--resume", action="store_true")
    b1.set_defaults(func=None)  # handled separately to keep b1's argparse defaults

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.command == "b1":
        forwarded = ["--styles", args.styles, "--variants", str(args.variants),
                     "--budget-cny", str(args.budget_cny)]
        if args.out_dir:
            forwarded += ["--out-dir", args.out_dir]
        if args.dry_run:
            forwarded.append("--dry-run")
        if args.resume:
            forwarded.append("--resume")
        return b1_main(forwarded)

    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
