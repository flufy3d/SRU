"""Minimal, contract-following RunningHub OpenAPI client.

Lifecycle::

    upload local media -> POST /{endpoint} -> taskId -> POST /query -> results

Only documented endpoints and registry-declared parameters are used.  The
client never puts local paths into model payloads, never logs the API key, and
never retries deterministic business errors.
"""

from __future__ import annotations

import hashlib
import json
import logging
import mimetypes
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from .config import RHConfig
from .registry import ModelRegistry, SchemaError

logger = logging.getLogger("nru.teacher.runninghub")

TERMINAL_SUCCESS = "SUCCESS"
TERMINAL_FAILURE = {"FAILED", "CANCEL"}
NON_TERMINAL = {"CREATE", "QUEUED", "RUNNING"}
RETRY_STATUS = {429, 500, 502, 503, 504}


class RHError(RuntimeError):
    pass


class RHConfigError(RHError):
    pass


class RHAPIError(RHError):
    def __init__(self, message: str, *, code: Any = None, status_code: int | None = None, body: Any = None):
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.body = body


class RHTransientError(RHError):
    pass


class RHAuthError(RHAPIError):
    pass


class RHInsufficientBalance(RHAPIError):
    pass


class RHContentPolicyError(RHAPIError):
    pass


class RHTaskFailed(RHError):
    def __init__(self, task_id: str, status: str, raw: dict[str, Any]):
        super().__init__(f"task {task_id} ended with {status}")
        self.task_id = task_id
        self.status = status
        self.raw = raw


class RHTaskTimeout(RHError):
    def __init__(self, task_id: str, last_status: str | None):
        super().__init__(f"task {task_id} timed out (last status: {last_status})")
        self.task_id = task_id
        self.last_status = last_status


@dataclass(frozen=True)
class RHResult:
    endpoint: str
    task_id: str
    status: str
    outputs: list[str]
    raw: dict[str, Any]
    elapsed_s: float


def _json_or_none(text: str) -> Any:
    try:
        return json.loads(text) if text else None
    except json.JSONDecodeError:
        return None


def _error_text(body: Any) -> str:
    if isinstance(body, dict):
        for key in ("msg", "message", "errorMessages", "error"):
            value = body.get(key)
            if value:
                return str(value)
    return json.dumps(body, ensure_ascii=False)[:500] if body is not None else ""


def _classify_api_error(message: str, *, code: Any, status_code: int | None, body: Any) -> RHAPIError:
    lowered = message.lower()
    if any(word in lowered for word in ("balance", "quota", "insufficient", "余额", "积分不足", "额度")):
        return RHInsufficientBalance(message, code=code, status_code=status_code, body=body)
    if any(word in lowered for word in ("unauthorized", "forbidden", "api key", "apikey", "鉴权", "无效的key")):
        return RHAuthError(message, code=code, status_code=status_code, body=body)
    if any(word in lowered for word in ("moderation", "policy", "violation", "nsfw", "审核", "违规", "敏感")):
        return RHContentPolicyError(message, code=code, status_code=status_code, body=body)
    return RHAPIError(message, code=code, status_code=status_code, body=body)


class RunningHubClient:
    def __init__(
        self,
        config: RHConfig,
        registry: ModelRegistry,
        *,
        transport: httpx.BaseTransport | None = None,
        timeout_s: float = 60.0,
    ):
        self.config = config
        self.registry = registry
        self._client = httpx.Client(
            base_url=config.base_url,
            headers={"Authorization": f"Bearer {config.api_key}"},
            timeout=timeout_s,
            transport=transport,
            follow_redirects=True,
        )
        self._download_client = httpx.Client(timeout=timeout_s, follow_redirects=True)
        self._upload_cache: dict[str, str] = {}
        self._upload_lock = threading.Lock()

    # ------------------------------------------------------------------ context
    def __enter__(self) -> "RunningHubClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()
        self._download_client.close()

    # ------------------------------------------------------------------ account
    def check(self) -> dict[str, Any]:
        """Account status used for self-diagnosis (same endpoint as RH CLI)."""
        body = self._request_json(
            "POST",
            self.config.account_status_url,
            json_body={"apikey": self.config.api_key},
        )
        data = body.get("data") or {}
        return dict(data)

    @staticmethod
    def points(account: dict[str, Any]) -> float:
        for key in ("remainPoint", "remainCoins", "remainMoney"):
            value = account.get(key)
            if value is not None:
                try:
                    return float(value)
                except (TypeError, ValueError):
                    continue
        return 0.0

    # ------------------------------------------------------------------ upload
    def upload(self, path: str | Path, field: str = "file") -> str:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = _sha256_file(path)
        with self._upload_lock:
            cached = self._upload_cache.get(digest)
        if cached:
            return cached

        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        with path.open("rb") as handle:
            body = self._request_json(
                "POST",
                "media/upload/binary",
                files={field: (path.name, handle, mime)},
                retries=3,
            )
        data = body.get("data") or {}
        url = data.get("download_url") or data.get("downloadUrl")
        if not url:
            raise RHAPIError("upload response has no data.download_url", body=body)
        with self._upload_lock:
            self._upload_cache[digest] = str(url)
        logger.info("uploaded %s -> %s", path.name, str(url).split("?")[0])
        return str(url)

    # ------------------------------------------------------------------ submit
    def submit(self, endpoint: str, payload: dict[str, Any]) -> str:
        try:
            payload = self.registry.validate(endpoint, payload)
        except SchemaError as exc:
            raise exc
        body = self._request_json("POST", endpoint.lstrip("/"), json_body=payload, retries=3)
        task_id = body.get("taskId") or body.get("task_id")
        if not task_id:
            data = body.get("data") or {}
            task_id = data.get("taskId") or data.get("task_id")
        if not task_id:
            raise RHAPIError("submit response has no taskId/task_id", body=body)
        logger.info("submit endpoint=%s task_id=%s", endpoint, task_id)
        return str(task_id)

    # ------------------------------------------------------------------ query
    def query(self, task_id: str) -> dict[str, Any]:
        return self._request_json("POST", "query", json_body={"taskId": task_id}, retries=3)

    def poll(self, task_id: str, *, timeout_s: float) -> dict[str, Any]:
        start = time.monotonic()
        last_status: str | None = None
        consecutive_errors = 0
        while True:
            elapsed = time.monotonic() - start
            if elapsed >= timeout_s:
                raise RHTaskTimeout(task_id, last_status)
            try:
                raw = self.query(task_id)
                consecutive_errors = 0
            except RHTransientError as exc:
                consecutive_errors += 1
                if consecutive_errors > self.config.max_consecutive_poll_errors:
                    raise RHTaskTimeout(task_id, last_status) from exc
                logger.warning("poll transient error %d/%d: %s", consecutive_errors,
                               self.config.max_consecutive_poll_errors, exc)
                time.sleep(self.config.poll_interval_s)
                continue

            status = extract_status(raw)
            if status != last_status:
                logger.info("task %s status=%s", task_id, status)
                last_status = status

            if status == TERMINAL_SUCCESS:
                return raw
            if status in TERMINAL_FAILURE:
                raise RHTaskFailed(task_id, status, raw)
            if status not in NON_TERMINAL:
                raise RHAPIError(f"unknown task status {status!r}; refusing to guess", body=raw)

            remaining = timeout_s - (time.monotonic() - start)
            time.sleep(max(0.0, min(self.config.poll_interval_s, remaining)))

    # ------------------------------------------------------------------ run
    def run(self, endpoint: str, payload: dict[str, Any], *, timeout_s: float | None = None) -> RHResult:
        timeout_s = timeout_s if timeout_s is not None else self.config.video_timeout_s
        start = time.monotonic()
        task_id = self.submit(endpoint, payload)
        raw = self.poll(task_id, timeout_s=timeout_s)
        outputs = parse_outputs(raw)
        if not outputs:
            logger.warning("task %s succeeded but no output URL/text was parsed", task_id)
        return RHResult(
            endpoint=endpoint,
            task_id=task_id,
            status=extract_status(raw),
            outputs=outputs,
            raw=raw,
            elapsed_s=time.monotonic() - start,
        )

    # ------------------------------------------------------------------ download
    def download(self, url: str, path: str | Path, *, retries: int = 3) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        last_error: Exception | None = None
        for attempt in range(retries):
            try:
                with self._download_client.stream("GET", url) as response:
                    if response.status_code in RETRY_STATUS:
                        raise RHTransientError(f"download HTTP {response.status_code}")
                    response.raise_for_status()
                    with path.open("wb") as handle:
                        for chunk in response.iter_bytes(1024 * 256):
                            handle.write(chunk)
                if path.stat().st_size == 0:
                    raise RHTransientError("downloaded file is empty")
                logger.info("downloaded %s (%d bytes)", path, path.stat().st_size)
                return path
            except (httpx.TransportError, httpx.TimeoutException, RHTransientError) as exc:
                last_error = exc
                if attempt + 1 < retries:
                    time.sleep(2 ** attempt)
                    continue
                raise
        raise RHError(f"download failed: {last_error}")

    # ------------------------------------------------------------------ http
    def _request_json(
        self,
        method: str,
        url: str,
        *,
        json_body: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
        retries: int = 3,
    ) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(retries):
            try:
                response = self._client.request(method, url, json=json_body, files=files)
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_error = exc
                if attempt + 1 < retries:
                    time.sleep(2 ** attempt)
                    continue
                raise RHTransientError(f"network error calling {url}: {exc}") from exc

            if response.status_code in RETRY_STATUS:
                last_error = RHTransientError(f"HTTP {response.status_code} from {url}")
                if attempt + 1 < retries:
                    time.sleep(2 ** attempt)
                    continue
                raise last_error

            if response.status_code >= 400:
                body = _json_or_none(response.text)
                message = _error_text(body) or f"HTTP {response.status_code} from {url}"
                raise _classify_api_error(
                    message, code=(body or {}).get("code") if isinstance(body, dict) else None,
                    status_code=response.status_code, body=body,
                )

            try:
                body = response.json()
            except ValueError as exc:
                last_error = RHTransientError(f"invalid JSON from {url}")
                if attempt + 1 < retries:
                    time.sleep(2 ** attempt)
                    continue
                raise last_error from exc

            if isinstance(body, dict) and body.get("code") not in (None, 0):
                raise _classify_api_error(
                    _error_text(body) or f"API error code {body.get('code')}",
                    code=body.get("code"), status_code=response.status_code, body=body,
                )
            if not isinstance(body, dict):
                raise RHAPIError(f"unexpected response type from {url}: {type(body).__name__}", body=body)
            return body
        raise RHTransientError(f"request failed: {last_error}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_status(raw: dict[str, Any]) -> str:
    status = raw.get("status")
    if not status:
        data = raw.get("data")
        if isinstance(data, dict):
            status = data.get("status")
    return str(status or "").upper()


def parse_outputs(raw: dict[str, Any]) -> list[str]:
    results = raw.get("results")
    if results is None:
        data = raw.get("data")
        if isinstance(data, dict):
            results = data.get("results")
    if results is None:
        results = []
    if isinstance(results, (str, dict)):
        results = [results]

    outputs: list[str] = []

    def add(value: Any) -> None:
        if isinstance(value, str) and value and value not in outputs:
            outputs.append(value)

    for item in results:
        if isinstance(item, str):
            add(item)
            continue
        if not isinstance(item, dict):
            continue
        for key in ("url", "outputUrl"):
            if item.get(key):
                add(item[key])
                break
        else:
            for key in ("text", "content", "output"):
                if item.get(key):
                    add(item[key])
                    break

    for key in ("outputUrl", "url"):
        if raw.get(key):
            add(raw[key])
    return outputs
