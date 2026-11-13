"""Generate B1 reference images in three visual styles."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from urllib.parse import urlparse

from .client import (
    RHAuthError,
    RHError,
    RHInsufficientBalance,
    RunningHubClient,
)
from .config import PROJECT_ROOT, load_config
from .prompts import (
    STYLE_LABELS,
    build_b1_payload,
    default_composition_ref,
    default_identity_ref,
)
from .registry import ModelRegistry, SchemaError
from .tasks import TaskRecord, TaskStore, task_key

logger = logging.getLogger("nru.teacher.b1")

B1_ENDPOINT = "rhart-image-n-nb21-official/image-to-image"


def _load_pricing(path: Path) -> list[dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return []
    return list(data.get("pricing") or ())


def estimate_cost_cny(pricing: list[dict], endpoint: str, payload: dict) -> float | None:
    for item in pricing:
        if item.get("endpoint") != endpoint:
            continue
        if item.get("pricing_type") == "fixed":
            price = item.get("price")
            return float(price) if price is not None else None
        if item.get("pricing_type") == "parameter_based":
            depends = item.get("depends_on") or []
            for rule in item.get("rules") or ():
                when = rule.get("when") or {}
                if all(str(payload.get(k)) == str(v) for k, v in when.items()):
                    price = rule.get("price")
                    return float(price) if price is not None else None
            return None
        note = item.get("note") or ""
        if "2K" in note and str(payload.get("resolution", "")).lower() == "2k":
            for token in note.replace("，", " ").replace(",", " ").split():
                try:
                    return float(token)
                except ValueError:
                    continue
        return None
    return None


def _extension(url: str) -> str:
    suffix = Path(urlparse(url).path).suffix.lower()
    return suffix if suffix in {".png", ".jpg", ".jpeg", ".webp"} else ".png"


def run_b1(
    *,
    styles: list[str],
    variants: int,
    dry_run: bool,
    budget_cny: float,
    out_dir: Path,
    resume: bool,
) -> int:
    config = load_config()
    registry = ModelRegistry(config.registry_path)
    pricing = _load_pricing(config.pricing_path)
    store = TaskStore(config.runs_dir)

    identity_ref = default_identity_ref(PROJECT_ROOT)
    composition_ref = default_composition_ref(PROJECT_ROOT)
    if not identity_ref.is_file():
        raise FileNotFoundError(f"identity reference missing: {identity_ref}")
    if not composition_ref.is_file():
        raise FileNotFoundError(f"composition reference missing: {composition_ref}")

    out_dir.mkdir(parents=True, exist_ok=True)

    # Build all payloads first.  Dry-run uses placeholder URLs so validation is
    # still exercised without touching the network.
    jobs: list[tuple[str, int, dict]] = []
    for style in styles:
        for index in range(1, variants + 1):
            payload = build_b1_payload(
                "https://example.invalid/identity.png",
                "https://example.invalid/composition.png",
                style,
            )
            try:
                registry.validate(B1_ENDPOINT, payload)
            except SchemaError as exc:
                raise SystemExit(f"schema error: {exc}") from exc
            jobs.append((style, index, payload))

    unit_cost = estimate_cost_cny(pricing, B1_ENDPOINT, jobs[0][2]) if jobs else None
    total_estimate = (unit_cost or 0.0) * len(jobs)
    print(f"B1 endpoint: {B1_ENDPOINT}")
    print(f"jobs: {len(jobs)} ({', '.join(STYLE_LABELS[s] for s in styles)})")
    print(f"estimated cost: CNY {total_estimate:.2f}" + ("" if unit_cost else " (price not parsed; budget check skipped)"))
    print(f"output: {out_dir}")

    if dry_run:
        for style, index, payload in jobs:
            print(f"\n--- {STYLE_LABELS[style]} / v{index} ---")
            print(payload["prompt"][:800] + ("..." if len(payload["prompt"]) > 800 else ""))
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        print("\ndry-run: no API calls, no uploads, no spend.")
        return 0

    spent_estimate = 0.0
    errors = 0
    with RunningHubClient(config, registry) as client:
        account_before = client.check()
        points_before = client.points(account_before)
        print(
            f"account: points={points_before:.3f} money={account_before.get('remainMoney')!r} "
            f"type={account_before.get('apiType')!r} running={account_before.get('currentTaskCounts')!r}"
        )

        identity_url = client.upload(identity_ref)
        composition_url = client.upload(composition_ref)

        for style, index, base_payload in jobs:
            payload = dict(base_payload)
            payload["imageUrls"] = [identity_url, composition_url]
            key = task_key(B1_ENDPOINT, payload)

            if resume:
                previous = store.successful(key)
                if previous and previous.get("outputs"):
                    print(f"skip {style}/v{index}: already succeeded ({previous['task_id']})")
                    continue

            if unit_cost is not None and spent_estimate + unit_cost > budget_cny:
                print(f"budget stop: spent CNY {spent_estimate:.2f} + CNY {unit_cost:.2f} > CNY {budget_cny:.2f}")
                break

            print(f"\n{STYLE_LABELS[style]} / v{index}: submitting...")
            try:
                result = client.run(B1_ENDPOINT, payload, timeout_s=config.image_timeout_s)
            except (RHAuthError, RHInsufficientBalance):
                raise
            except RHError as exc:
                errors += 1
                logger.error("task failed: %s", exc)
                print(f"  FAILED: {exc}")
                continue

            spent_estimate += unit_cost or 0.0
            raw_path = store.save_raw(result.task_id, result.raw)
            saved: list[str] = []
            style_dir = out_dir / style
            style_dir.mkdir(parents=True, exist_ok=True)
            for output_index, url in enumerate(result.outputs):
                suffix = _extension(url)
                name = f"v{index}{suffix}" if len(result.outputs) == 1 else f"v{index}_{output_index}{suffix}"
                path = client.download(url, style_dir / name)
                saved.append(str(path))

            points_after = client.points(client.check())
            store.append(
                TaskRecord(
                    key=key,
                    endpoint=B1_ENDPOINT,
                    payload=payload,
                    task_id=result.task_id,
                    status=result.status,
                    outputs=saved,
                    points_before=points_before,
                    points_after=points_after,
                    elapsed_s=round(result.elapsed_s, 2),
                    raw_path=str(raw_path),
                )
            )
            print(f"  task={result.task_id} status={result.status} {result.elapsed_s:.1f}s")
            for path in saved:
                print(f"  saved: {path}")

        account_after = client.check()
        points_after = client.points(account_after)
        print(f"\naccount after: points={points_after:.3f} (delta {points_after - points_before:+.3f})")
        print(f"estimated spend: CNY {spent_estimate:.2f}; errors: {errors}")

    return 0 if errors == 0 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate B1 Mingyue reference images in three styles.")
    parser.add_argument("--styles", default="anime,3dcg,photo", help="comma separated: anime,3dcg,photo")
    parser.add_argument("--variants", type=int, default=2, help="variants per style")
    parser.add_argument("--budget-cny", type=float, default=10.0)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data" / "teacher" / "b1")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)

    styles = [s.strip() for s in args.styles.split(",") if s.strip()]
    unknown = [s for s in styles if s not in STYLE_LABELS]
    if unknown:
        parser.error(f"unknown style(s): {unknown}; choose from {sorted(STYLE_LABELS)}")
    if args.variants < 1:
        parser.error("--variants must be >= 1")

    return run_b1(
        styles=styles,
        variants=args.variants,
        dry_run=args.dry_run,
        budget_cny=args.budget_cny,
        out_dir=args.out_dir,
        resume=args.resume,
    )


if __name__ == "__main__":
    sys.exit(main())
