"""Task manifest and resume bookkeeping for teacher data generation."""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def task_key(endpoint: str, payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(f"{endpoint}\n{canonical}".encode("utf-8")).hexdigest()


@dataclass
class TaskRecord:
    key: str
    endpoint: str
    payload: dict[str, Any]
    task_id: str
    status: str
    outputs: list[str] = field(default_factory=list)
    points_before: float | None = None
    points_after: float | None = None
    elapsed_s: float | None = None
    created_at: str = field(default_factory=utc_now)
    raw_path: str | None = None


class TaskStore:
    def __init__(self, runs_dir: str | Path):
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.raw_dir = self.runs_dir / "raw"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.runs_dir / "manifest.jsonl"
        self._lock = threading.Lock()

    def append(self, record: TaskRecord) -> None:
        line = json.dumps(asdict(record), ensure_ascii=False)
        with self._lock:
            with self.manifest_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")

    def save_raw(self, task_id: str, raw: dict[str, Any]) -> Path:
        path = self.raw_dir / f"{task_id}.json"
        path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def load(self) -> list[dict[str, Any]]:
        if not self.manifest_path.exists():
            return []
        records = []
        for line in self.manifest_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return records

    def find(self, key: str) -> dict[str, Any] | None:
        for record in reversed(self.load()):
            if record.get("key") == key:
                return record
        return None

    def find_task(self, task_id: str) -> dict[str, Any] | None:
        for record in reversed(self.load()):
            if record.get("task_id") == task_id:
                return record
        return None

    def successful(self, key: str) -> dict[str, Any] | None:
        record = self.find(key)
        if record and record.get("status") == "SUCCESS":
            return record
        return None
