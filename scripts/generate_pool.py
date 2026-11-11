"""Render every plan in ``data/plans`` through Blender.

One plan -> one Blender process:

    blender.exe -b assets/grey_model.blend -P blender/render_clip.py -- \
        --plan-json <plan> --out-dir <clip> --frames 120 --fps 24 \
        --resolution 256 --mask

Supports parallel workers, resume, limits, dry-run and per-clip logs.  A
machine-readable progress/failure report is written to ``data/logs``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_BLENDER = Path(r"D:\Tools\blender-4.5.16-windows-x64\blender.exe")
DEFAULT_BLEND = REPO_ROOT / "assets" / "grey_model.blend"
DEFAULT_RENDER_SCRIPT = REPO_ROOT / "blender" / "render_clip.py"
SPLIT_ORDER = ("train", "combo_test", "mocap_test")


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def png_count(directory: Path) -> int:
    if not directory.is_dir():
        return 0
    return sum(1 for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".png")


def clip_complete(
    out_dir: Path,
    num_frames: int,
    expect_mask: bool,
    *,
    clip_id: str | None = None,
    split: str | None = None,
    source: str | None = None,
    expect_regions: bool = False,
    resolution: int | None = None,
) -> bool:
    meta_path = out_dir / "meta.json"
    if not meta_path.is_file():
        return False
    if expect_regions and not (out_dir / "regions.npz").is_file():
        return False
    if not (out_dir / "params.npz").is_file():
        return False
    if png_count(out_dir / "frames") != num_frames:
        return False
    if expect_mask and png_count(out_dir / "masks") != num_frames:
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - malformed meta means not complete
        return False
    if clip_id is not None and meta.get("clip_id") != clip_id:
        return False
    if split is not None and meta.get("split") != split:
        return False
    if source is not None and meta.get("source") != source:
        return False
    if resolution is not None and meta.get("resolution") != [int(resolution), int(resolution)]:
        return False
    return True


def load_items(
    plans_root: Path,
    pool_root: Path,
    splits: Sequence[str],
    limit: int | None,
    frames_override: int | None,
    fps_override: int | None,
    resolution: int,
    blender: Path,
    blend: Path,
    render_script: Path,
    expect_mask: bool,
    extra_render_args: Sequence[str] = (),
    limit_per_split: int | None = None,
    clip_ids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    items: list[dict[str, Any]] = []
    errors: list[str] = []
    seen_ids: set[str] = set()

    for split in splits:
        split_dir = plans_root / split
        if not split_dir.is_dir():
            errors.append(f"plan directory missing: {split_dir}")
            continue
        taken = 0
        for plan_path in sorted(split_dir.glob("*.json")):
            if limit_per_split is not None and taken >= max(0, int(limit_per_split)):
                break
            try:
                plan = json.loads(plan_path.read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{plan_path}: cannot parse plan JSON: {exc}")
                continue
            if not isinstance(plan, dict) or not plan.get("clip_id"):
                errors.append(f"{plan_path}: plan has no clip_id")
                continue
            clip_id = str(plan["clip_id"])
            if clip_ids is not None and clip_id not in clip_ids:
                continue
            if clip_id in seen_ids:
                errors.append(f"duplicate clip_id {clip_id!r} ({plan_path})")
                continue
            seen_ids.add(clip_id)
            plan_split = plan.get("split")
            if plan_split not in (None, split):
                errors.append(f"{plan_path}: plan split {plan_split!r} != directory {split!r}")
            num_frames = int(frames_override if frames_override is not None else plan.get("num_frames", 120))
            fps = int(fps_override if fps_override is not None else plan.get("fps", 24))
            out_dir = pool_root / split / Path(clip_id).name
            source = "mocap" if split == "mocap_test" else ("combo" if split == "combo_test" else "procedural")
            cmd = [
                str(blender),
                "-b",
                str(blend),
                "-P",
                str(render_script),
                "--",
                "--plan-json",
                str(plan_path),
                "--out-dir",
                str(out_dir),
                "--frames",
                str(num_frames),
                "--fps",
                str(fps),
                "--resolution",
                str(resolution),
            ]
            if expect_mask:
                cmd.append("--mask")
            # The plan is the single source of truth, but render_clip.py also
            # accepts explicit split/source tags and a mocap npz.  Passing them
            # keeps meta.json correct and prevents the renderer from
            # synthesising a procedural curve for a mocap plan.
            cmd += ["--split", split, "--source", source]
            if source == "mocap":
                motion_npz = (plan.get("extra") or {}).get("motion_npz")
                if not motion_npz:
                    errors.append(f"{plan_path}: mocap plan has no extra.motion_npz")
                    continue
                npz_path = Path(str(motion_npz))
                if not npz_path.is_absolute():
                    npz_path = REPO_ROOT / npz_path
                if not npz_path.is_file():
                    errors.append(f"{plan_path}: mocap motion_npz missing: {npz_path}")
                    continue
                cmd += ["--motion-npz", str(npz_path)]
            cmd += list(extra_render_args)
            taken += 1
            items.append(
                {
                    "clip_id": clip_id,
                    "split": split,
                    "plan": str(plan_path),
                    "out_dir": str(out_dir),
                    "num_frames": num_frames,
                    "fps": fps,
                    "source": source,
                    "command": cmd,
                }
            )

    if limit is not None:
        items = items[: max(0, int(limit))]
    return items, errors


def write_report(report: dict[str, Any], logs_root: Path) -> Path:
    logs_root.mkdir(parents=True, exist_ok=True)
    run_id = report["run_id"]
    path = logs_root / f"generate_pool_{run_id}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    latest = logs_root / "generate_pool_report.json"
    latest.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def run_one(item: dict[str, Any], logs_root: Path, timeout: float | None, expect_mask: bool,
            complete_kwargs: dict[str, Any] | None = None) -> dict[str, Any]:
    out_dir = Path(item["out_dir"])
    log_path = logs_root / "pool" / item["split"] / f"{Path(item['clip_id']).name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    result = dict(item)
    result.update({"status": "failed", "returncode": None, "duration_s": 0.0,
                   "log": str(log_path), "error": None})
    started = time.time()
    try:
        with log_path.open("w", encoding="utf-8") as log:
            log.write("$ " + subprocess.list2cmdline(item["command"]) + "\n\n")
            log.flush()
            proc = subprocess.run(
                item["command"],
                cwd=str(REPO_ROOT),
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout,
            )
        result["returncode"] = int(proc.returncode)
        if proc.returncode != 0:
            result["error"] = f"Blender exited with code {proc.returncode}; see {log_path}"
        elif not clip_complete(
            out_dir,
            int(item["num_frames"]),
            expect_mask,
            clip_id=item["clip_id"],
            split=item["split"],
            source=item["source"],
            **(complete_kwargs or {}),
        ):
            result["error"] = f"Blender exited 0 but output is incomplete: {out_dir}"
        else:
            result["status"] = "completed"
    except subprocess.TimeoutExpired:
        result["error"] = f"timeout after {timeout}s"
    except Exception as exc:  # noqa: BLE001 - always report the failing clip
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["duration_s"] = round(time.time() - started, 3)
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render the plan pool with Blender")
    parser.add_argument("--plans-root", type=Path, default=REPO_ROOT / "data" / "plans")
    parser.add_argument("--pool-root", type=Path, default=REPO_ROOT / "data" / "pool")
    parser.add_argument("--logs-root", type=Path, default=REPO_ROOT / "data" / "logs")
    parser.add_argument("--blender", type=Path, default=DEFAULT_BLENDER)
    parser.add_argument("--blend", type=Path, default=DEFAULT_BLEND)
    parser.add_argument("--render-script", type=Path, default=DEFAULT_RENDER_SCRIPT)
    parser.add_argument("--splits", type=str, default="train,combo_test,mocap_test")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--frames", type=int, default=None, help="override plan num_frames")
    parser.add_argument("--fps", type=int, default=None, help="override plan fps")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--no-mask", action="store_true")
    parser.add_argument("--resume", action="store_true", help="skip clips that already look complete")
    parser.add_argument("--dry-run", action="store_true", help="print commands and write a report, run nothing")
    parser.add_argument("--timeout", type=float, default=None, help="per-clip timeout in seconds")
    # --- opt-in extensions; when absent the Blender command line is unchanged ---
    parser.add_argument("--samples", type=int, default=None, help="pass --samples to the render script")
    parser.add_argument("--framing", type=str, default=None,
                        help="pass --framing (camera override preset, e.g. tight512)")
    parser.add_argument("--regions", action="store_true",
                        help="pass --regions (write regions.npz) and require it for --resume")
    parser.add_argument("--limit-per-split", type=int, default=None,
                        help="take only the first N plans of every split")
    parser.add_argument("--clip-list", type=Path, default=None,
                        help="text file with one clip_id per line (e.g. train/clip_000007); others are ignored")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    splits = [part.strip() for part in args.splits.split(",") if part.strip()]
    for split in splits:
        if split not in SPLIT_ORDER:
            print(f"ERROR: unknown split {split!r}; expected one of {SPLIT_ORDER}")
            return 2

    expect_mask = not args.no_mask
    extra_render_args: list[str] = []
    complete_kwargs: dict[str, Any] = {}
    if args.samples is not None:
        extra_render_args += ["--samples", str(int(args.samples))]
    if args.framing:
        extra_render_args += ["--framing", str(args.framing)]
    if args.regions:
        extra_render_args.append("--regions")
        complete_kwargs["expect_regions"] = True
    if extra_render_args:
        # An extended pool must not "resume" over clips of another resolution.
        complete_kwargs["resolution"] = int(args.resolution)
    clip_ids = None
    if args.clip_list is not None:
        clip_ids = {
            line.strip() for line in args.clip_list.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
    items, load_errors = load_items(
        plans_root=args.plans_root,
        pool_root=args.pool_root,
        splits=splits,
        limit=args.limit,
        frames_override=args.frames,
        fps_override=args.fps,
        resolution=args.resolution,
        blender=args.blender,
        blend=args.blend,
        render_script=args.render_script,
        expect_mask=expect_mask,
        extra_render_args=extra_render_args,
        limit_per_split=args.limit_per_split,
        clip_ids=clip_ids,
    )
    if load_errors:
        for error in load_errors:
            print(f"ERROR: {error}")
        return 2
    if not items:
        print(f"ERROR: no plans found under {args.plans_root}")
        return 2

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report: dict[str, Any] = {
        "run_id": run_id,
        "started_at": utc_now(),
        "finished_at": None,
        "dry_run": bool(args.dry_run),
        "workers": max(1, int(args.workers)),
        "plans_root": str(args.plans_root),
        "pool_root": str(args.pool_root),
        "blender": str(args.blender),
        "blend": str(args.blend),
        "render_script": str(args.render_script),
        "resolution": args.resolution,
        "mask": expect_mask,
        **({"extra_render_args": extra_render_args} if extra_render_args else {}),
        "dependencies": {
            "blender": args.blender.is_file(),
            "blend": args.blend.is_file(),
            "render_script": args.render_script.is_file(),
        },
        "counts": {},
        "items": [],
    }
    missing = [name for name, ok in report["dependencies"].items() if not ok]
    if missing:
        print("WAITING: missing dependencies: " + ", ".join(missing))
        print(f"  blender: {args.blender}")
        print(f"  blend: {args.blend}")
        print(f"  render script: {args.render_script}")

    selected = []
    skipped = []
    for item in items:
        out_dir = Path(item["out_dir"])
        if args.resume and clip_complete(
            out_dir,
            int(item["num_frames"]),
            expect_mask,
            clip_id=item["clip_id"],
            split=item["split"],
            source=item["source"],
            **complete_kwargs,
        ):
            skipped.append({**item, "status": "skipped", "returncode": None, "duration_s": 0.0,
                            "log": None, "error": None})
        else:
            selected.append(item)

    print(
        f"{len(items)} plans selected ({len(skipped)} already complete, {len(selected)} to render), "
        f"workers={max(1, int(args.workers))}"
    )

    if args.dry_run:
        for item in selected:
            print(subprocess.list2cmdline(item["command"]))
        report["items"] = [
            {**item, "status": "planned", "returncode": None, "duration_s": 0.0, "log": None, "error": None}
            for item in selected
        ] + skipped
        report["counts"] = {
            "total": len(items),
            "planned": len(selected),
            "skipped": len(skipped),
            "completed": 0,
            "failed": 0,
            "waiting": len(missing),
        }
        report["finished_at"] = utc_now()
        path = write_report(report, args.logs_root)
        print(f"report: {path}")
        return 0

    if missing:
        report["items"] = [
            {**item, "status": "waiting", "returncode": None, "duration_s": 0.0, "log": None,
             "error": "missing dependency"}
            for item in selected
        ] + skipped
        report["counts"] = {
            "total": len(items),
            "planned": 0,
            "skipped": len(skipped),
            "completed": 0,
            "failed": 0,
            "waiting": len(selected),
        }
        report["finished_at"] = utc_now()
        path = write_report(report, args.logs_root)
        print(f"report: {path}")
        return 2

    results: list[dict[str, Any]] = list(skipped)
    completed = 0
    failed = 0
    workers = max(1, min(int(args.workers), 32))
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(run_one, item, args.logs_root, args.timeout, expect_mask, complete_kwargs): item
                for item in selected
            }
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                if result["status"] == "completed":
                    completed += 1
                    print(f"[ok]   {result['clip_id']} ({result['duration_s']:.1f}s)")
                else:
                    failed += 1
                    print(f"[fail] {result['clip_id']}: {result['error']}")
    except KeyboardInterrupt:
        print("interrupted; writing partial report")
    finally:
        report["items"] = results
        report["counts"] = {
            "total": len(items),
            "planned": len(selected),
            "skipped": len(skipped),
            "completed": completed,
            "failed": failed,
            "waiting": 0,
        }
        report["finished_at"] = utc_now()
        path = write_report(report, args.logs_root)
        print(f"report: {path}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
