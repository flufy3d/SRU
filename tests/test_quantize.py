"""Contract tests for A3 quantization helpers and the exported int8 artefact."""

from __future__ import annotations

import json
import hashlib

import numpy as np
import pytest
import torch

from nru.models import StudentModel
from nru.quantize import (
    _layer_specs,
    calibrate,
    export_int8,
    make_multiplier,
    round_away,
    quantize_symmetric,
)
from nru.reference_int import load_int8, round_away_shift

RESOLUTION = (32, 32)


# ---------------------------------------------------------------------------
# Rounding / multiplier primitives
# ---------------------------------------------------------------------------


def test_round_away_is_half_away_from_zero():
    values = np.array([0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 2.49, -2.49, 0.0])
    expected = np.array([1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 2.0, -2.0, 0.0])
    assert np.array_equal(round_away(values), expected)
    # NumPy's default is half-to-even, so 0.5 -> 0 and 2.5 -> 2.
    assert np.round(0.5) == 0.0
    assert np.round(2.5) == 2.0


def test_round_away_shift():
    values = np.array([3, -3, 1, -1, 5, -5, 0])
    assert np.array_equal(round_away_shift(values, 1), [2, -2, 1, -1, 3, -3, 0])
    assert np.array_equal(round_away_shift(values, 2), [1, -1, 0, 0, 1, -1, 0])
    assert np.array_equal(round_away_shift(values, 0), values)
    shifts = np.array([1, 1, 1, 1, 2, 2, 2])
    assert np.array_equal(round_away_shift(values, shifts), [2, -2, 1, -1, 1, -1, 0])


@pytest.mark.parametrize("scale", [1e-6, 1e-3, 0.05, 0.5, 0.999, 1.0, 7.5])
def test_make_multiplier_is_valid(scale):
    multiplier, shift = make_multiplier(scale)
    assert 0 < multiplier < 1 << 31
    assert 0 <= shift <= 62
    approx = multiplier / float(2**shift)
    assert abs(approx - scale) / scale < 1e-6
    if shift < 62:
        next_value = int(round_away(scale * float(2 ** (shift + 1))))
        assert next_value >= 1 << 31


def test_make_multiplier_rejects_bad_scale():
    with pytest.raises(ValueError):
        make_multiplier(0.0)
    with pytest.raises(ValueError):
        make_multiplier(-1.0)
    with pytest.raises(ValueError):
        make_multiplier(float(1 << 31))


def test_quantize_symmetric_clamps_and_rounds():
    scale = 0.01
    values = np.array([0.0, 0.005, -0.005, 100.0, -100.0])
    assert np.array_equal(quantize_symmetric(values, scale), [0, 1, -1, 127, -127])


# ---------------------------------------------------------------------------
# Exported artefact
# ---------------------------------------------------------------------------


def _random_model(seed: int = 0) -> StudentModel:
    torch.manual_seed(seed)
    model = StudentModel(
        input_dim=36,
        z_dim=8,
        warp_grid=8,
        warp_scale=0.15,
        channels=8,
        char_table=16,
        scene_table=24,
        frame_hidden=16,
        pixel_hidden=16,
        resolution=RESOLUTION,
    )
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "feature_table" in name:
                parameter.normal_(0.0, 1.0)
            elif name.endswith("bias"):
                parameter.normal_(0.0, 0.05)
            else:
                parameter.normal_(0.0, 0.1)
    return model


def _batches(seed=1, batches=4, batch_size=4):
    generator = torch.Generator().manual_seed(seed)
    for _ in range(batches):
        motion = torch.rand(batch_size, 18, generator=generator) * 2 - 1
        motion[:, 3:15] = torch.rand(batch_size, 12, generator=generator)
        velocity = (torch.rand(batch_size, 18, generator=generator) * 2 - 1) * 0.05
        yield motion, velocity


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    root = tmp_path_factory.mktemp("a3_quantize")
    model = _random_model()
    calibration = calibrate(model, _batches(), resolution=RESOLUTION, method="max-abs")
    manifest = export_int8(model, calibration, root / "int8", resolution=RESOLUTION)
    params, config = load_int8(root / "int8" / "int8.npz")
    return model, calibration, manifest, params, config, root / "int8"


def test_artefact_files_and_config(exported):
    _model, _calibration, manifest, _params, config, out_dir = exported
    assert (out_dir / "int8.npz").exists()
    assert (out_dir / "int8.json").exists()
    assert manifest["paths"]["npz"] == str(out_dir / "int8.npz")
    assert manifest["npz_sha256"] == hashlib.sha256((out_dir / "int8.npz").read_bytes()).hexdigest()
    assert manifest["model_config"] == config
    assert config["resolution"] == list(RESOLUTION)
    assert manifest["calibration"]["method"] == "max-abs"
    assert manifest["quantization"]["rounding"] == "round-half-away-from-zero"


def test_weight_scale_bias_and_multiplier(exported):
    model, _calibration, _manifest, params, config, _out_dir = exported
    state = model.state_dict()
    for spec in _layer_specs(config):
        weight = state[spec.weight_key].detach().numpy().astype(np.float64).reshape(spec.out_ch, spec.in_ch)
        bias = state[spec.bias_key].detach().numpy().astype(np.float64).reshape(spec.out_ch)
        weight_q = params[f"{spec.name}.wq"]
        bias_q = params[f"{spec.name}.bq"]
        weight_scale = params[f"{spec.name}.ws"].astype(np.float64)
        in_scale = float(np.asarray(params[f"{spec.name}.in_scale"]).item())
        out_scale = float(np.asarray(params[f"{spec.name}.out_scale"]).item())

        assert weight_q.dtype == np.int8
        assert bias_q.dtype == np.int32
        assert weight_q.shape == (spec.out_ch, spec.in_ch)
        assert bias_q.shape == (spec.out_ch,)
        assert weight_q.min() >= -127 and weight_q.max() <= 127
        assert np.all(weight_scale > 0)
        assert np.all(np.abs(bias_q.astype(np.int64)) < 1 << 31)

        expected_q = np.clip(round_away(weight / weight_scale[:, None]), -127, 127).astype(np.int8)
        assert np.array_equal(weight_q, expected_q), spec.name
        expected_bias = round_away(bias / (in_scale * weight_scale))
        assert np.array_equal(bias_q.astype(np.float64), expected_bias), spec.name

        multipliers = params[f"{spec.name}.M"].astype(np.int64)
        shifts = params[f"{spec.name}.S"].astype(np.int64)
        assert multipliers.dtype == np.int32 or multipliers.dtype == np.int64
        assert shifts.dtype == np.int32 or shifts.dtype == np.int64
        assert np.all(multipliers > 0) and np.all(multipliers < 1 << 31)
        assert np.all(shifts >= 0) and np.all(shifts <= 62)
        approx = multipliers.astype(np.float64) / np.exp2(shifts.astype(np.float64))
        target = in_scale * weight_scale / out_scale
        assert np.all(np.abs(approx - target) / target < 1e-6), spec.name


def test_feature_tables_and_luts(exported):
    _model, _calibration, manifest, params, config, _out_dir = exported
    channels = config["channels"]
    for name, size in (("char", config["char_table"]), ("scene", config["scene_table"])):
        table = params[f"{name}.table.q"]
        scale = float(np.asarray(params[f"{name}.table.scale"]).item())
        assert table.dtype == np.int8
        assert table.shape == (channels, size[0], size[1])
        assert table.min() >= -127 and table.max() <= 127
        assert np.abs(table).max() == 127  # random table hits the symmetric limit
        assert scale > 0

    for key in ("frame.silu0.lut", "frame.silu1.lut", "char.silu0.lut", "char.silu1.lut",
                "scene.silu0.lut", "scene.silu1.lut"):
        lut = params[key]
        assert lut.dtype == np.int8 and lut.size == 256
        assert lut.min() >= -127 and lut.max() <= 127
    for key in ("char.sigmoid.lut", "scene.sigmoid.lut"):
        lut = params[key]
        assert lut.dtype == np.uint8 and lut.size == 256
        assert lut.min() >= 0 and lut.max() <= 255
        assert np.all(np.diff(lut[:255].astype(np.int64)) >= 0)
    for key in ("char.film.gamma_lut", "scene.film.gamma_lut"):
        lut = params[key]
        assert lut.dtype == np.int8 and lut.size == 256
        assert lut.min() >= -128 and lut.max() <= 127
    assert len(manifest["luts"]) == 8
    assert all(entry["entries"] == 256 for entry in manifest["luts"])


def test_manifest_fields_and_totals(exported):
    _model, _calibration, manifest, _params, _config, _out_dir = exported
    layers = manifest["layers"]
    required = {
        "name", "type", "in_ch", "out_ch", "macs_per_pixel", "weight_bits",
        "act_bits", "weight_bytes", "act_bytes_per_pixel",
    }
    assert len(layers) > 10
    for entry in layers:
        assert required <= set(entry), entry["name"]
        assert entry["weight_bits"] in (0, 8)
        assert entry["act_bits"] == 8
    for entry in layers:
        if entry["type"] in ("linear", "conv1x1"):
            if entry["type"] == "conv1x1":
                assert entry["macs_per_pixel"] == entry["in_ch"] * entry["out_ch"]
            else:
                assert entry["macs_per_pixel"] == 0
            assert entry["weight_bytes"] == entry["in_ch"] * entry["out_ch"]
            assert entry["int32_ok"] is True
            assert entry["acc_bits"] == 32
            assert 0 < entry["acc_bound"] < 1 << 31

    summary = manifest["summary"]
    assert summary["macs_per_frame_256"] == (
        summary["renderer_macs_per_pixel"] * 256 * 256 + summary["frame_net_macs_per_frame"]
    )
    assert summary["macs_per_frame_512"] == (
        summary["renderer_macs_per_pixel"] * 512 * 512 + summary["frame_net_macs_per_frame"]
    )
    assert summary["macs_per_second_60fps_256"] == summary["macs_per_frame_256"] * 60
    assert summary["gmacs_per_second_60fps_256"] == pytest.approx(
        summary["macs_per_frame_256"] * 60 / 1e9, rel=1e-3
    )
    assert summary["weight_bytes"] == sum(
        entry["weight_bytes"] for entry in layers if entry["type"] in ("linear", "conv1x1")
    )
    assert summary["feature_table_bytes"] == sum(
        entry["weight_bytes"] for entry in layers if entry["type"] == "feature_table"
    )
    assert summary["lut_bytes"] == 8 * 256
    assert summary["fpga_estimate"]["dsp"] > 0
    assert summary["fpga_estimate"]["alm"] > 0


def test_json_is_serialisable(exported):
    _model, _calibration, manifest, _params, _config, out_dir = exported
    text = (out_dir / "int8.json").read_text(encoding="utf-8")
    payload = json.loads(text)
    assert payload["layers"] == manifest["layers"]
    assert payload["summary"] == manifest["summary"]
