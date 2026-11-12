"""Run the B2 H3 batch (4 teacher clips + 3 pairing-length tests).

Serial, one RunningHub task at a time.  Each job shells out to h3_video.py so
the exact CLI recipe stays reproducible.  The wrapper:

- prints the account point balance before every call;
- reads chargedPoint from <out>/<name>_task.json after success;
- records the point delta even when a task fails before writing task.json;
- retries a failed job at most once;
- aborts if a single failed call costs more than 15 points, or if the
  cumulative spend would exceed --budget (default 100).

Jobs
----
runs/b2_head_turn     1 s head-turn ref   -> 5 s
runs/b2_expression    1 s expression ref  -> 5 s
runs/b2_camera        1 s camera ref      -> 5 s
runs/b2_orbit         1 s orbit ref       -> 5 s
tests/length24        1 s head-turn ref   -> 1 s   (length=24)
tests/ref2s           2 s head-turn ref   -> 2 s   (length=48)
tests/ref5s_proxy     5 s skin proxy ref  -> 5 s   (length=124)
tests/camera_proxy    1 s colour camera ref -> 5 s (extra diagnostic)

Usage:
    .venv/Scripts/python.exe tools/runninghub/b2_h3_batch.py --stage runs
    .venv/Scripts/python.exe tools/runninghub/b2_h3_batch.py --stage tests
    .venv/Scripts/python.exe tools/runninghub/b2_h3_batch.py --only b2_head_turn
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "runninghub"))

import h3_video  # noqa: E402

H3 = ROOT / "tools" / "runninghub" / "h3_video.py"
DRIVERS = ROOT / "data" / "teacher" / "b2" / "drivers"
LEDGER = ROOT / "data" / "teacher" / "b2" / "h3_batch_ledger.json"

RUNS = {
    "b2_head_turn": {"ref": "b2_head_turn_1s.mp4", "length": 124, "stage": "runs"},
    "b2_expression": {"ref": "b2_expression_1s.mp4", "length": 124, "stage": "runs"},
    "b2_camera": {"ref": "b2_camera_1s.mp4", "length": 124, "stage": "runs"},
    "b2_orbit": {"ref": "b2_orbit_1s.mp4", "length": 124, "stage": "runs"},
    "length24": {"ref": "b2_head_turn_1s.mp4", "length": 24, "stage": "tests"},
    "ref2s": {"ref": "b2_head_turn_2s.mp4", "length": 48, "stage": "tests"},
    "ref5s_proxy": {"ref": "b2_head_turn_proxy_5s.mp4", "length": 124, "stage": "tests"},
    "camera_proxy": {"ref": "b2_camera_proxy_1s.mp4", "length": 124, "stage": "tests"},
}


def out_dir(name: str, stage: str) -> Path:
    if stage == "runs":
        return ROOT / "data" / "teacher" / "b2" / "runs" / name
    return ROOT / "data" / "teacher" / "b2" / "tests" / name


def load_ledger() -> dict:
    if LEDGER.exists():
        return json.loads(LEDGER.read_text(encoding="utf-8"))
    return {"jobs": []}


def save_ledger(ledger: dict) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def charged_from_task(path: Path) -> float | None:
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8")).get("raw") or {}
        value = (raw.get("usage") or {}).get("chargedPoint")
        return float(value) if value not in (None, "") else None
    except Exception:
        return None


def run_job(name: str, spec: dict, attempt: int) -> dict:
    stage = spec["stage"]
    odir = out_dir(name, stage)
    odir.mkdir(parents=True, exist_ok=True)
    ref = DRIVERS / spec["ref"]
    if not ref.is_file():
        raise SystemExit(f"missing ref video {ref}")
    cmd = [
        sys.executable, str(H3),
        "--image", str(ROOT / "data" / "teacher" / "b1" / "final" / "mingyue_b1_final.png"),
        "--ref-video", str(ref),
        "--out-dir", str(odir),
        "--name", name,
        "--length", str(spec["length"]),
    ]
    log = odir / f"run_attempt{attempt}.log"
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=2400)
    text = (proc.stdout or "") + (proc.stderr or "")
    log.write_text(text, encoding="utf-8")
    print(f"--- {name} attempt {attempt}: exit={proc.returncode} log={log.relative_to(ROOT)}")
    print("\n".join(text.strip().splitlines()[-14:]))
    task = odir / f"{name}_task.json"
    mp4 = odir / f"{name}_0.mp4"
    return {
        "name": name,
        "stage": stage,
        "attempt": attempt,
        "length_requested": spec["length"],
        "ref": ref.relative_to(ROOT).as_posix(),
        "out_dir": odir.relative_to(ROOT).as_posix(),
        "task_json": task.relative_to(ROOT).as_posix() if task.exists() else None,
        "mp4": mp4.relative_to(ROOT).as_posix() if mp4.exists() else None,
        "charged_point": charged_from_task(task),
        "success": task.exists() and mp4.exists(),
        "exit_code": proc.returncode,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["runs", "tests", "all"], default="all")
    parser.add_argument("--only", default=None, help="comma separated job names")
    parser.add_argument("--budget", type=float, default=100.0)
    parser.add_argument("--max-single-failure", type=float, default=15.0)
    args = parser.parse_args()

    names = [n for n, s in RUNS.items() if args.stage in ("all", s["stage"])]
    if args.stage == "runs":
        names = [n for n in names if RUNS[n]["stage"] == "runs"]
    if args.stage == "tests":
        names = [n for n in names if RUNS[n]["stage"] == "tests"]
    if args.only:
        names = [n.strip() for n in args.only.split(",") if n.strip()]
        bad = [n for n in names if n not in RUNS]
        if bad:
            raise SystemExit(f"unknown job(s): {bad}")

    key, host = h3_video.load_key()
    ledger = load_ledger()
    # The account is shared with other sessions, so the point delta can include
    # unrelated spend.  Budget with the per-task chargedPoint; fall back to the
    # delta only for calls that failed before writing task.json.
    spent = sum(float(j.get("charged_point") if j.get("charged_point") is not None
                      else j.get("point_delta") or 0.0)
                for j in ledger["jobs"])

    for name in names:
        spec = RUNS[name]
        before = h3_video.points(host, key)
        print(f"\n=== {name} ({spec['stage']}, length={spec['length']}) "
              f"points={before:.2f} spent_so_far={spent:.2f} ===")
        if before - 12.0 < 0 or spent + 12.0 > args.budget:
            raise SystemExit(f"budget guard: spent={spent:.2f}, points={before:.2f}, budget={args.budget}")

        entry = None
        for attempt in (1, 2):
            entry = run_job(name, spec, attempt)
            after = h3_video.points(host, key)
            delta = round(before - after, 2)
            entry["points_before"] = round(before, 2)
            entry["points_after"] = round(after, 2)
            entry["point_delta"] = delta
            if entry["charged_point"] is None:
                entry["charged_point"] = delta
            ledger["jobs"].append(entry)
            save_ledger(ledger)
            spent += float(entry["charged_point"] or 0.0)
            before = after
            print(f"{name}: success={entry['success']} charged={entry['charged_point']} "
                  f"delta={delta} points_now={after:.2f} spent={spent:.2f}")
            if entry["success"]:
                break
            if delta > args.max_single_failure:
                raise SystemExit(f"single failed call charged {delta:.2f} > "
                                 f"{args.max_single_failure}; stopping")
            print(f"{name}: retrying once")
        if entry is None or not entry["success"]:
            print(f"{name}: FAILED after retry; continuing is unsafe, stopping")
            return 1

    print(f"\nall requested jobs finished; spent this run={spent:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
