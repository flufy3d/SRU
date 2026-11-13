"""Configuration for the RunningHub teacher-data client.

The API key lives in ``configs/runninghub.local.json`` (gitignored) or in the
``RUNNINGHUB_API_KEY`` environment variable.  It is never written to logs or
committed to the repository.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "runninghub.local.json"
DEFAULT_REGISTRY_PATH = PROJECT_ROOT / "configs" / "runninghub" / "model-registry.public.json"
DEFAULT_PRICING_PATH = PROJECT_ROOT / "configs" / "runninghub" / "pricing.public.json"

DEFAULT_BASE_URL = "https://www.runninghub.cn/openapi/v2"
DEFAULT_ACCOUNT_STATUS_URL = "https://www.runninghub.cn/uc/openapi/accountStatus"


class ConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class RHConfig:
    api_key: str
    base_url: str
    account_status_url: str
    max_concurrency: int
    poll_interval_s: float
    image_timeout_s: float
    video_timeout_s: float
    max_consecutive_poll_errors: int
    output_dir: Path
    runs_dir: Path
    registry_path: Path
    pricing_path: Path

    def __post_init__(self) -> None:
        if not self.api_key:
            raise ConfigError("empty RunningHub API key")

    @property
    def masked_key(self) -> str:
        return self.api_key[:4] + "****"


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError as exc:
        raise ConfigError(f"invalid config JSON: {path}: {exc}") from exc


def load_config(path: str | Path | None = None) -> RHConfig:
    config_path = Path(path) if path else Path(os.environ.get("NRU_RH_CONFIG", DEFAULT_CONFIG_PATH))
    raw = _read_json(config_path)

    api_key = os.environ.get("RUNNINGHUB_API_KEY") or raw.get("api_key")
    if not api_key:
        raise ConfigError(
            "RunningHub API key not found. Put it in configs/runninghub.local.json "
            "or set RUNNINGHUB_API_KEY."
        )

    output_dir = Path(raw.get("output_dir") or (PROJECT_ROOT / "data" / "teacher"))
    runs_dir = Path(raw.get("runs_dir") or (PROJECT_ROOT / "runs" / "teacher"))
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    if not runs_dir.is_absolute():
        runs_dir = PROJECT_ROOT / runs_dir

    registry_path = Path(raw.get("registry_path") or DEFAULT_REGISTRY_PATH)
    pricing_path = Path(raw.get("pricing_path") or DEFAULT_PRICING_PATH)
    if not registry_path.is_absolute():
        registry_path = PROJECT_ROOT / registry_path
    if not pricing_path.is_absolute():
        pricing_path = PROJECT_ROOT / pricing_path

    return RHConfig(
        api_key=str(api_key),
        base_url=str(raw.get("base_url") or DEFAULT_BASE_URL).rstrip("/"),
        account_status_url=str(raw.get("account_status_url") or DEFAULT_ACCOUNT_STATUS_URL),
        max_concurrency=int(raw.get("max_concurrency", 3)),
        poll_interval_s=float(raw.get("poll_interval_s", 5)),
        image_timeout_s=float(raw.get("image_timeout_s", 600)),
        video_timeout_s=float(raw.get("video_timeout_s", 1800)),
        max_consecutive_poll_errors=int(raw.get("max_consecutive_poll_errors", 3)),
        output_dir=output_dir,
        runs_dir=runs_dir,
        registry_path=registry_path,
        pricing_path=pricing_path,
    )
