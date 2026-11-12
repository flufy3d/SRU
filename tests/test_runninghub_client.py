from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from nru.teacher.client import (
    RHAuthError,
    RHInsufficientBalance,
    RHTaskFailed,
    RHTaskTimeout,
    RunningHubClient,
    parse_outputs,
)
from nru.teacher.config import RHConfig
from nru.teacher.registry import ModelRegistry, SchemaError
from nru.teacher.tasks import task_key

REGISTRY = {
    "version": "test",
    "models": [
        {
            "endpoint": "test/image",
            "display_name": "test image",
            "output_type": "image",
            "params": [
                {"fieldKey": "prompt", "type": "STRING", "required": True},
                {
                    "fieldKey": "resolution",
                    "type": "LIST",
                    "required": True,
                    "options": [{"value": "1k"}, {"value": "2k"}],
                },
                {
                    "fieldKey": "imageUrls",
                    "type": "IMAGE",
                    "required": False,
                    "multipleInputs": True,
                    "maxInputNum": 2,
                },
                {"fieldKey": "watermark", "type": "BOOLEAN", "required": False},
            ],
        }
    ],
}


@pytest.fixture()
def registry(tmp_path: Path) -> ModelRegistry:
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(REGISTRY), encoding="utf-8")
    return ModelRegistry(path)


@pytest.fixture()
def config(tmp_path: Path) -> RHConfig:
    return RHConfig(
        api_key="test-key-1234",
        base_url="https://api.test/openapi/v2",
        account_status_url="https://api.test/uc/openapi/accountStatus",
        max_concurrency=3,
        poll_interval_s=0.01,
        image_timeout_s=2.0,
        video_timeout_s=2.0,
        max_consecutive_poll_errors=2,
        output_dir=tmp_path / "out",
        runs_dir=tmp_path / "runs",
        registry_path=tmp_path / "registry.json",
        pricing_path=tmp_path / "pricing.json",
    )


class Handler:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        if not self.responses:
            return httpx.Response(500, json={"code": 500, "msg": "no more responses"})
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def make_client(config, registry, handler):
    return RunningHubClient(
        config,
        registry,
        transport=httpx.MockTransport(handler),
    )


def test_upload_uses_file_field_and_returns_download_url(tmp_path, config, registry):
    image = tmp_path / "a.png"
    image.write_bytes(b"fake-png")
    handler = Handler([httpx.Response(200, json={"code": 0, "data": {"download_url": "https://cdn.test/a.png"}})])
    with make_client(config, registry, handler) as client:
        url = client.upload(image)
    assert url == "https://cdn.test/a.png"
    request = handler.calls[0]
    assert request.url.path == "/openapi/v2/media/upload/binary"
    assert b'name="file"' in request.content


def test_run_submits_polls_and_parses_outputs(config, registry):
    handler = Handler(
        [
            httpx.Response(200, json={"taskId": "task-1"}),
            httpx.Response(200, json={"status": "QUEUED"}),
            httpx.Response(
                200,
                json={
                    "status": "SUCCESS",
                    "results": [{"url": "https://cdn.test/out.png", "outputType": "image"}],
                },
            ),
        ]
    )
    payload = {
        "prompt": "hi",
        "resolution": "2k",
        "imageUrls": ["https://cdn.test/a.png"],
    }
    with make_client(config, registry, handler) as client:
        result = client.run("test/image", payload, timeout_s=1.0)
    assert result.task_id == "task-1"
    assert result.status == "SUCCESS"
    assert result.outputs == ["https://cdn.test/out.png"]
    assert handler.calls[0].url.path == "/openapi/v2/test/image"
    assert handler.calls[1].url.path == "/openapi/v2/query"
    body = json.loads(handler.calls[0].content)
    assert body["imageUrls"] == ["https://cdn.test/a.png"]


def test_failed_status_raises(config, registry):
    handler = Handler(
        [
            httpx.Response(200, json={"taskId": "task-2"}),
            httpx.Response(200, json={"status": "FAILED", "msg": "bad input"}),
        ]
    )
    with make_client(config, registry, handler) as client:
        with pytest.raises(RHTaskFailed) as exc:
            client.run("test/image", {"prompt": "x", "resolution": "1k"}, timeout_s=1.0)
    assert exc.value.task_id == "task-2"
    assert exc.value.status == "FAILED"


def test_timeout_keeps_task_id(config, registry):
    handler = Handler(
        [
            httpx.Response(200, json={"taskId": "task-3"}),
            *[httpx.Response(200, json={"status": "RUNNING"}) for _ in range(20)],
        ]
    )
    with make_client(config, registry, handler) as client:
        with pytest.raises(RHTaskTimeout) as exc:
            client.run("test/image", {"prompt": "x", "resolution": "1k"}, timeout_s=0.05)
    assert exc.value.task_id == "task-3"


def test_no_retry_on_400(config, registry):
    handler = Handler([httpx.Response(400, json={"code": 400, "msg": "invalid parameter"})])
    with make_client(config, registry, handler) as client:
        with pytest.raises(Exception):
            client.run("test/image", {"prompt": "x", "resolution": "1k"}, timeout_s=1.0)
    assert len(handler.calls) == 1


def test_retry_on_500(config, registry):
    handler = Handler(
        [
            httpx.Response(500, json={"code": 500, "msg": "temporary"}),
            httpx.Response(200, json={"taskId": "task-4"}),
            httpx.Response(200, json={"status": "SUCCESS", "results": [{"url": "https://cdn.test/out.png"}]}),
        ]
    )
    with make_client(config, registry, handler) as client:
        result = client.run("test/image", {"prompt": "x", "resolution": "1k"}, timeout_s=1.0)
    assert result.task_id == "task-4"
    assert len(handler.calls) == 3


def test_insufficient_balance_is_not_retried(config, registry):
    handler = Handler([httpx.Response(200, json={"code": 400, "msg": "余额不足"})])
    with make_client(config, registry, handler) as client:
        with pytest.raises(RHInsufficientBalance):
            client.run("test/image", {"prompt": "x", "resolution": "1k"}, timeout_s=1.0)
    assert len(handler.calls) == 1


def test_schema_rejects_missing_and_unknown(registry):
    with pytest.raises(SchemaError):
        registry.validate("test/image", {"resolution": "1k"})
    with pytest.raises(SchemaError):
        registry.validate("test/image", {"prompt": "x", "resolution": "1k", "nope": 1})


def test_schema_rejects_wrong_enum_and_string_boolean(registry):
    with pytest.raises(SchemaError):
        registry.validate("test/image", {"prompt": "x", "resolution": "4k"})
    with pytest.raises(SchemaError):
        registry.validate("test/image", {"prompt": "x", "resolution": "1k", "watermark": "false"})


def test_schema_accepts_valid_payload(registry):
    payload = {"prompt": "x", "resolution": "1k", "watermark": False}
    assert registry.validate("test/image", payload) == payload


def test_parse_outputs_handles_common_shapes():
    assert parse_outputs({"results": [{"url": "a"}]}) == ["a"]
    assert parse_outputs({"results": [{"outputUrl": "b"}]}) == ["b"]
    assert parse_outputs({"results": [{"text": "c"}]}) == ["c"]
    assert parse_outputs({"data": {"results": [{"url": "d"}]}}) == ["d"]
    assert parse_outputs({"outputUrl": "e"}) == ["e"]


def test_task_key_is_stable():
    a = task_key("e", {"prompt": "x", "b": 2, "a": 1})
    b = task_key("e", {"a": 1, "b": 2, "prompt": "x"})
    assert a == b
