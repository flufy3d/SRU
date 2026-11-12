"""Tests for the B7 ONNX deployment path (export, runtime, provider logic)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from nru.deploy.export_onnx import export_model, inspect_onnx  # noqa: E402
from nru.deploy.onnx_runtime import (  # noqa: E402
    CPU,
    DML,
    OnnxRenderer,
    available_providers,
    resolve_providers,
)
from nru.models.student import StudentModel  # noqa: E402
from nru.motion import NUM_DIMS  # noqa: E402

TINY_CONFIG = {
    "input_dim": 36,
    "z_dim": 8,
    "warp_grid": 8,
    "warp_scale": 0.15,
    "channels": 8,
    "char_table": [32, 32],
    "scene_table": [32, 32],
    "frame_hidden": 32,
    "pixel_hidden": 16,
    "resolution": 64,
    "dyn_basis": 4,
    "dyn_table": 16,
    "dyn_window": [0.3, 0.27, 0.7, 0.7],
}
FACE_BOX = [0.10, 0.20, 0.60, 0.70]


@pytest.fixture(scope="module")
def tiny_model() -> StudentModel:
    torch.manual_seed(7)
    model = StudentModel.from_config(TINY_CONFIG).eval()
    # The real model zero-initialises warp/FiLM heads; for a motion-response
    # test we need non-zero heads, so perturb every parameter slightly.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.05)
    return model


@pytest.fixture(scope="module")
def tiny_onnx(tmp_path_factory, tiny_model) -> Path:
    path = tmp_path_factory.mktemp("onnx") / "tiny.onnx"
    export_model(
        tiny_model,
        path,
        resolution=64,
        opset=17,
        dynamic_batch=True,
        metadata={
            "face_box": FACE_BOX,
            "model_config": json.dumps(TINY_CONFIG),
            "source_checkpoint": "unit-test",
        },
    )
    return path


def test_export_smoke_standard_ops_and_shapes(tiny_onnx: Path) -> None:
    assert tiny_onnx.is_file() and tiny_onnx.stat().st_size > 0
    info = inspect_onnx(tiny_onnx)
    assert info["custom_operators"] == []
    assert set(info["domains"]) <= {"ai.onnx"}
    assert min(info["opset"].values()) >= 17
    assert "GridSample" in info["operators"]
    # No Python / custom training operators leaked into the graph.
    assert not any(op.startswith("Python") or op in ("PyOp",) for op in info["operators"])
    assert info["inputs"][0]["shape"] == ["batch", 2 * NUM_DIMS]
    outputs = {item["name"]: item["shape"] for item in info["outputs"]}
    # GridSample's spatial output dims stay symbolic in ONNX shape inference even
    # though the traced grid is fixed; the runtime asserts the real size below.
    assert outputs["image"][0] == "batch" and outputs["image"][1] == 3 and len(outputs["image"]) == 4
    assert outputs["alpha"][0] == "batch" and outputs["alpha"][1] == 1 and len(outputs["alpha"]) == 4
    proto = onnx.load(str(tiny_onnx))
    meta = {item.key: item.value for item in proto.metadata_props}
    assert meta["resolution"] == "64"
    assert meta["dynamic_batch"] == "True"
    assert json.loads(meta["face_box"]) == FACE_BOX


def test_export_outputs_dynamic_batch(tiny_onnx: Path) -> None:
    session = ort.InferenceSession(str(tiny_onnx), providers=[CPU])
    rng = np.random.default_rng(0)
    for batch in (1, 3, 8):
        x = rng.normal(0.0, 0.3, (batch, 2 * NUM_DIMS)).astype(np.float32)
        image, alpha = session.run(None, {"motion": x})
        assert image.shape == (batch, 3, 64, 64)
        assert alpha.shape == (batch, 1, 64, 64)
        assert image.dtype == np.float32 and alpha.dtype == np.float32
        assert float(image.min()) >= 0.0 and float(image.max()) <= 1.0
        assert float(alpha.min()) >= 0.0 and float(alpha.max()) <= 1.0


def test_cpu_numerical_parity(tiny_model, tiny_onnx: Path) -> None:
    rng = np.random.default_rng(3)
    motion = rng.normal(0.0, 0.3, (3, NUM_DIMS)).astype(np.float32)
    velocity = rng.normal(0.0, 0.1, (3, NUM_DIMS)).astype(np.float32)
    model_input = np.concatenate([motion, velocity], axis=1)
    with torch.inference_mode():
        ref = tiny_model(torch.from_numpy(model_input), resolution=64)
    ref_image = ref["image"].clamp(0, 1).numpy()
    ref_alpha = ref["alpha"].clamp(0, 1).numpy()
    session = ort.InferenceSession(str(tiny_onnx), providers=[CPU])
    image, alpha = session.run(None, {"motion": model_input})
    assert float(np.abs(image - ref_image).max()) < 1e-4
    assert float(np.abs(alpha - ref_alpha).max()) < 1e-4


def test_provider_selection_logic() -> None:
    # auto with only CPU available: CPU is a valid auto result, not a failure.
    result = resolve_providers("auto", available=[CPU])
    assert result["providers"] == [CPU]
    assert result["fallback"] is True and result["reason"]

    # explicit DML request on a CPU-only build falls back, with a reason.
    result = resolve_providers("dml", available=[CPU])
    assert result["providers"] == [CPU]
    assert result["fallback"] is True and "DirectML" in result["reason"]

    # require_dml turns the same situation into an error.
    with pytest.raises(RuntimeError, match="DirectML"):
        resolve_providers("dml", available=[CPU], require_dml=True)

    # DML first, CPU second, plus adapter selection via provider options.
    result = resolve_providers("auto", available=[CPU, DML], dml_device_id=1)
    assert result["providers"][0] == (DML, {"device_id": 1})
    assert result["providers"][1] == CPU
    assert result["fallback"] is False

    # CPU only.
    assert resolve_providers("cpu", available=[CPU, DML])["providers"] == [CPU]

    with pytest.raises(ValueError):
        resolve_providers("metal", available=[CPU])


def test_renderer_api_matches_neural_renderer(tiny_onnx: Path) -> None:
    renderer = OnnxRenderer(tiny_onnx, providers="cpu", resolution=64)
    assert renderer.provider == CPU
    assert renderer.resolution == 64
    assert renderer.face_box == pytest.approx(tuple(FACE_BOX))
    assert renderer.fallback_reason is None

    motion = np.full(NUM_DIMS, 0.1, dtype=np.float32)
    velocity = np.full(NUM_DIMS, 0.2, dtype=np.float32)
    first = renderer.render(motion, velocity)
    assert first["image"].shape == (64, 64, 3)
    assert first["alpha"].shape == (64, 64)
    assert float(first["image"].min()) >= 0.0 and float(first["image"].max()) <= 1.0

    # render() carries the last velocity forward when it is omitted.
    carried = renderer.render(motion)
    explicit = renderer.render(motion, velocity)
    assert np.abs(carried["image"] - explicit["image"]).max() < 1e-6

    batch = renderer.render_batch(np.stack([motion, motion]))
    assert batch["image"].shape == (2, 3, 64, 64)
    assert batch["alpha"].shape == (2, 1, 64, 64)
    # render_batch never carries velocity over: default is zero.
    zeros = renderer.render_batch(np.stack([motion]), np.zeros((1, NUM_DIMS), dtype=np.float32))
    assert np.abs(batch["image"][:1] - zeros["image"]).max() < 1e-6

    sequence = np.stack([motion, motion * 0.5, np.zeros(NUM_DIMS, dtype=np.float32)])
    frames = renderer.render_sequence(sequence, fps=24.0)
    assert frames.shape == (3, 64, 64, 3)
    assert np.isfinite(frames).all()

    with pytest.raises(ValueError, match="fixed at 64"):
        renderer.render(motion, resolution=128)


@pytest.mark.skipif(DML not in available_providers(), reason="DirectML provider not installed")
def test_directml_session_is_active(tiny_onnx: Path) -> None:
    renderer = OnnxRenderer(tiny_onnx, providers="dml")
    if renderer.provider != DML:  # pragma: no cover - environment dependent
        pytest.skip(f"DirectML session unavailable: {renderer.fallback_reason}")
    assert DML in renderer.providers
    assert renderer.provider == DML
    out = renderer.render(np.zeros(NUM_DIMS, dtype=np.float32))
    assert out["image"].shape == (64, 64, 3)
    assert np.isfinite(out["image"]).all()


def test_onnx_viewer_slider_takes_effect(tiny_onnx: Path) -> None:
    pytest.importorskip("pygame")
    from nru.viewer_onnx import OnnxViewer, build_parser

    args = build_parser().parse_args(
        [
            "--model",
            str(tiny_onnx),
            "--provider",
            "cpu",
            "--headless",
            "--width",
            "1000",
            "--height",
            "760",
        ]
    )
    viewer = OnnxViewer(args)
    pg = viewer.pg
    pg.event.clear()
    try:
        neutral = viewer.renderer.render_batch(np.zeros((1, NUM_DIMS), dtype=np.float32))["image"][0]
        dim = 10  # smile
        bar = viewer._slider_rect(dim)
        pg.event.post(pg.event.Event(pg.MOUSEBUTTONDOWN, pos=(bar.right, bar.centery), button=1))
        viewer._frame(1 / 60)
        assert viewer.motion[dim] == pytest.approx(1.0)
        assert viewer.response is not None and viewer.response[0] == dim
        current = viewer.renderer.render_batch(viewer.motion[None])["image"][0]
        assert float(np.abs(current - neutral).max()) > 0.0
    finally:
        pg.quit()


def test_onnx_viewer_does_not_import_torch() -> None:
    """The deployment viewer must stay usable on a torch-free machine."""
    import subprocess
    import sys

    code = (
        "import sys; import nru.viewer_onnx; "
        "print('torch' in sys.modules); raise SystemExit(1 if 'torch' in sys.modules else 0)"
    )
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_bench_smoke_cpu(tiny_onnx: Path) -> None:
    from nru.deploy.bench import build_sequence, run_benchmark

    motion, velocity = build_sequence(12, seed=5)
    assert motion.shape == (12, NUM_DIMS)
    assert velocity.shape == (12, NUM_DIMS)
    report = run_benchmark(tiny_onnx, frames=6, warmup=1, providers="cpu", seed=5)
    row = report["results"][0]
    assert row["provider"] == CPU
    assert row["frames"] == 6
    assert row["wall_median_ms"] > 0.0 and row["fps"] > 0.0
    assert report["sequence"]["frames"] == 6
