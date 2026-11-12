"""INT8 / pure-integer tests for the per-frame expression layer (``dyn_basis``).

Covers the quantized ``dyn_head``, the per-frame integer basis blend, the
windowed bilinear fetch + taper + aligned add, the cost inventory, and the
opt-in accuracy options (``logit_clip`` / ``act_per_channel``).
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from nru.metrics import psnr
from nru.models import StudentModel
from nru.quantize import (
    calibrate,
    export_int8,
    float_dyn_intermediates,
    per_channel_act_names,
)
from nru.group_decoder import Int8GroupReference, QuantizedGroupTorchModel
from nru.quantized_torch import QuantizedTorchModel
from nru.reference_int import COORD_ONE, Int8Reference, load_int8

RESOLUTION = (40, 40)
K, C, D = 5, 8, 12
WINDOW = (0.25, 0.2, 0.75, 0.8)
DYN_LAYERS = {
    "frame.dyn.q",
    "char.dyn_table.q",
    "char.dyn_local_q12.q",
    "char.dyn_taper.q",
    "char.dyn_feat.q",
    "char.feat_sum.q",
}


def _dyn_model(seed: int = 0) -> StudentModel:
    torch.manual_seed(seed)
    model = StudentModel(
        input_dim=36,
        z_dim=8,
        warp_grid=8,
        warp_scale=0.15,
        channels=C,
        char_table=16,
        scene_table=24,
        frame_hidden=16,
        pixel_hidden=16,
        resolution=RESOLUTION,
        dyn_basis=K,
        dyn_table=D,
        dyn_window=WINDOW,
    )
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "feature_table" in name:
                parameter.normal_(0.0, 1.0)
            elif "dyn_basis" in name:
                # Bases (and channels) of different magnitude exercise the scales.
                parameter.normal_(0.0, 1.0)
                parameter.mul_(torch.linspace(0.2, 2.0, K).view(K, 1, 1, 1))
                parameter.mul_(torch.linspace(0.5, 1.5, C).view(1, C, 1, 1))
            elif name.endswith("bias"):
                parameter.normal_(0.0, 0.05)
            else:
                parameter.normal_(0.0, 0.1)
    return model.eval()


def _batches(seed: int = 1, batches: int = 6, batch_size: int = 4):
    generator = torch.Generator().manual_seed(seed)
    for _ in range(batches):
        motion = torch.rand(batch_size, 18, generator=generator) * 2.0 - 1.0
        motion[:, 3:15] = torch.rand(batch_size, 12, generator=generator)
        velocity = (torch.rand(batch_size, 18, generator=generator) * 2.0 - 1.0) * 0.05
        yield motion, velocity


def _frames(seed: int, count: int):
    generator = torch.Generator().manual_seed(seed)
    motion = torch.rand(count, 18, generator=generator) * 2.0 - 1.0
    motion[:, 3:15] = torch.rand(count, 12, generator=generator)
    velocity = (torch.rand(count, 18, generator=generator) * 2.0 - 1.0) * 0.05
    return motion, velocity


def _export(model, out_dir, *, method="max-abs", resolution=RESOLUTION, **options):
    calibration = calibrate(
        model,
        _batches(),
        resolution=resolution,
        method=method,
        per_channel=per_channel_act_names(options.get("act_per_channel")) or None,
    )
    manifest = export_int8(model, calibration, out_dir, resolution=resolution, **options)
    params, config = load_int8(out_dir / "int8.npz")
    return calibration, manifest, params, config


def _compare(reference, simulation, motion, velocity, resolution):
    ref = reference.forward(motion, velocity, resolution=resolution, collect=True)
    sim = simulation.forward(motion, velocity, resolution=resolution, collect=True)
    assert set(ref["layers"]) == set(sim["layers"])
    for name in sorted(ref["layers"]):
        expected = ref["layers"][name]
        actual = sim["layers"][name].detach().cpu().numpy()
        assert expected.shape == actual.shape, name
        diff = int(np.max(np.abs(expected.astype(np.int64) - actual.astype(np.int64))))
        assert diff == 0, f"{name}: max_abs_diff={diff}"
    assert np.array_equal(
        ref["image_q"].astype(np.int64), sim["image_q"].detach().cpu().numpy().astype(np.int64)
    )
    return ref, sim


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    root = tmp_path_factory.mktemp("a2p_int_dyn")
    model = _dyn_model()
    calibration, manifest, params, config = _export(model, root / "int8")
    return model, calibration, manifest, params, config


# ---------------------------------------------------------------------------
# Float helper used by calibration
# ---------------------------------------------------------------------------


def test_float_dyn_intermediates_match_the_model():
    model = _dyn_model()
    motion, velocity = _frames(3, 3)
    with torch.no_grad():
        out = model(torch.cat([motion, velocity], dim=1), resolution=RESOLUTION)
        parts = float_dyn_intermediates(model, out, RESOLUTION)
        gamma, beta = model.renderer.char_film(out["z"]).chunk(2, dim=1)
        rebuilt = parts["feat_sum"] * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
    assert parts["dyn_table"].shape == (3, C, D, D)
    assert torch.allclose(rebuilt, out["char_feat"], atol=1e-5, rtol=1e-5)
    # The layer is active in this fixture and confined to the window.
    contribution = (parts["dyn_feat"] * parts["taper"]).abs()
    assert float(contribution.max()) > 0.1
    outside = (parts["local"].abs() >= 1.0).any(dim=-1).unsqueeze(1).expand_as(contribution)
    assert float(contribution[outside].max()) == 0.0


# ---------------------------------------------------------------------------
# Exported artefact
# ---------------------------------------------------------------------------


def test_dyn_export_arrays(exported):
    model, calibration, _manifest, params, config = exported
    assert config["dyn_basis"] == K and config["dyn_table"] == D
    assert set(calibration["channel_scales"]) == {"frame.dyn.out", "char.dyn_table"}
    assert len(calibration["channel_scales"]["frame.dyn.out"]) == K
    assert len(calibration["channel_scales"]["char.dyn_table"]) == C
    assert "char.feat_sum" in calibration["scales"]

    basis_q = params["char.dyn.basis.q"]
    assert basis_q.dtype == np.int8 and basis_q.shape == (K, C, D, D)
    assert basis_q.min() >= -127 and basis_q.max() <= 127
    # Per-feature-channel scale: every channel reaches the symmetric limit.
    assert np.all(np.abs(basis_q).max(axis=(0, 2, 3)) == 127)

    # basis_q * s_B[c] reproduces basis * s_dyn[k] (coefficient scale folded in).
    basis = model.renderer.char_dyn_basis.detach().numpy().astype(np.float64)
    s_dyn = params["char.dyn.coef.scale"].astype(np.float64)
    s_basis = params["char.dyn.basis.scale"].astype(np.float64)
    target = basis * s_dyn[:, None, None, None]
    error = np.abs(basis_q * s_basis[None, :, None, None] - target)
    assert np.all(error <= 0.5 * s_basis[None, :, None, None] * (1 + 1e-5) + 1e-12)

    assert params["frame.dyn.wq"].shape == (K, 16) and params["frame.dyn.wq"].dtype == np.int8
    assert params["frame.dyn.out_scale"].shape == (K,)
    for key in ("char.dyn.blend_M", "char.dyn.blend_S", "char.dyn.add_M1", "char.dyn.add_M2", "char.dyn.add_S"):
        assert params[key].shape == (C,), key
    assert np.all(params["char.dyn.blend_M"] > 0) and np.all(params["char.dyn.blend_M"] < 1 << 31)
    ratio = params["char.dyn.blend_M"] / np.exp2(params["char.dyn.blend_S"].astype(np.float64))
    assert np.allclose(ratio, s_basis / params["char.dyn.table.scale"], rtol=1e-5)

    # Window constants: center = x0+x1-1, y0+y1-1; half = x1-x0, y1-y0.
    x0, y0, x1, y1 = WINDOW
    assert list(params["char.dyn.center_q12"]) == [
        int(round((x0 + x1 - 1.0) * COORD_ONE)),
        int(round((y0 + y1 - 1.0) * COORD_ONE)),
    ]
    inverse = params["char.dyn.inv_half_m"] / np.exp2(params["char.dyn.inv_half_s"].astype(np.float64))
    assert np.allclose(inverse, [1.0 / (x1 - x0), 1.0 / (y1 - y0)], rtol=1e-6)


def test_dyn_manifest_cost_inventory(exported):
    _model, _calibration, manifest, params, _config = exported
    layers = {entry["name"]: entry for entry in manifest["layers"]}
    pixels = RESOLUTION[0] * RESOLUTION[1]

    assert layers["frame.dyn"]["type"] == "linear"
    assert layers["frame.dyn"]["in_ch"] == 16 and layers["frame.dyn"]["out_ch"] == K
    assert layers["frame.dyn"]["macs_per_frame"] == 16 * K

    blend = layers["char.dyn_blend"]
    assert blend["macs_per_frame"] == K * C * D * D
    assert blend["macs_per_pixel"] == 0
    assert blend["acc_bound"] == K * 127 * 127 and blend["int32_ok"] is True
    assert blend["act_bytes_per_frame"] == C * D * D
    assert layers["char.dyn_basis"]["weight_bytes"] == K * C * D * D == params["char.dyn.basis.q"].size
    assert layers["char.dyn_sample"]["macs_per_pixel"] == 4 * C + 3
    assert layers["char.dyn_sample"]["macs_per_frame"] == (4 * C + 3) * pixels
    assert layers["char.dyn_add"]["macs_per_pixel"] == 3 * C

    summary = manifest["summary"]
    detail = summary["renderer_macs_per_pixel_detail"]
    assert detail["dyn_sampling"] == 4 * C + 3 and detail["dyn_add"] == 3 * C
    assert summary["renderer_macs_per_pixel"] == sum(detail.values())
    # Per-pixel layer rows add up to the summary.
    assert summary["renderer_macs_per_pixel"] == sum(entry["macs_per_pixel"] for entry in layers.values())
    # (The summary has never counted the two per-frame FiLM generator layers.)
    frame_rows = sum(
        entry["macs_per_frame"]
        for name, entry in layers.items()
        if entry["macs_per_pixel"] == 0 and name not in ("char.film", "scene.film")
    )
    assert summary["frame_net_macs_per_frame"] == frame_rows
    assert summary["dyn"]["blend_macs_per_frame"] == K * C * D * D
    assert summary["dyn"]["head_macs_per_frame"] == 16 * K
    assert summary["dyn"]["basis_bytes"] == K * C * D * D
    assert summary["resolution"] == list(RESOLUTION)
    assert summary["macs_per_frame"] == (
        summary["renderer_macs_per_pixel"] * pixels + summary["frame_net_macs_per_frame"]
    )
    assert summary["macs_per_frame_512"] == (
        summary["renderer_macs_per_pixel"] * 512 * 512 + summary["frame_net_macs_per_frame"]
    )
    assert summary["total_parameter_bytes"] == (
        summary["weight_bytes"] + summary["bias_bytes"] + summary["feature_table_bytes"]
        + summary["lut_bytes"] + summary["dyn"]["basis_bytes"]
    )
    assert "dyn" in manifest["quantization"]
    json.dumps(manifest)


# ---------------------------------------------------------------------------
# Bit-exactness and accuracy
# ---------------------------------------------------------------------------


def test_dyn_reference_matches_torch_simulation(exported):
    model, _calibration, _manifest, params, config = exported
    reference = Int8Reference(params, config, check_overflow=True)
    simulation = QuantizedTorchModel(params, config, device="cpu")
    motion, velocity = _frames(99, 6)
    ref, _sim = _compare(reference, simulation, motion.numpy(), velocity.numpy(), RESOLUTION)
    assert DYN_LAYERS <= set(ref["layers"])

    layers = ref["layers"]
    assert layers["frame.dyn.q"].shape == (6, K)
    assert layers["char.dyn_table.q"].shape == (6, C, D, D)
    assert np.abs(layers["char.dyn_table.q"]).max() <= 127
    assert np.abs(layers["char.dyn_table.q"]).max() > 32  # the table uses its INT8 range

    # Taper: Q12 in [0, 1], exactly zero wherever the local coordinate leaves
    # the window (this is what makes the clamped fetch equal zero padding).
    local = layers["char.dyn_local_q12.q"]
    taper = layers["char.dyn_taper.q"]
    assert taper.min() == 0 and taper.max() == COORD_ONE
    outside = (np.abs(local) >= COORD_ONE).any(axis=-1)
    assert outside.any() and (~outside).any()
    assert np.all(taper[outside] == 0)

    with torch.no_grad():
        out = model(torch.cat([motion, velocity], dim=1), resolution=RESOLUTION)
        parts = float_dyn_intermediates(model, out, RESOLUTION)

    # Integer intermediates track the float ones (dequantized).
    local_f = parts["local"].numpy()
    inside = (np.abs(local_f) < 1.2).all(axis=-1)
    assert np.abs(local / COORD_ONE - local_f)[inside].max() < 0.02
    assert np.abs(taper / COORD_ONE - parts["taper"][:, 0].numpy()).max() < 0.15

    table_scale = params["char.dyn.table.scale"].astype(np.float64)[None, :, None, None]
    table_f = parts["dyn_table"].numpy()
    table_err = np.abs(layers["char.dyn_table.q"] * table_scale - table_f)
    assert table_err.max() < 0.08 * np.abs(table_f).max()

    sum_scale = float(params["char.feat_sum.scale"])
    sum_f = parts["feat_sum"].numpy()
    sum_err = np.abs(layers["char.feat_sum.q"] * sum_scale - sum_f)
    assert float(np.sqrt(np.mean(sum_err**2))) < 0.05 * float(np.abs(sum_f).max())
    # The dyn contribution really is in the integer sum.
    plain_err = np.abs(layers["char.feat.q"] * float(params["char.table.scale"]) - sum_f)
    assert float(np.mean(sum_err**2)) < 0.25 * float(np.mean(plain_err**2))

    int8_psnr = float(np.mean(psnr(ref["image"], out["image"].numpy())))
    assert int8_psnr > 20.0, int8_psnr


def test_dyn_non_square_resolution(exported):
    _model, _calibration, _manifest, params, config = exported
    reference = Int8Reference(params, config, check_overflow=True)
    simulation = QuantizedTorchModel(params, config, device="cpu")
    motion, velocity = _frames(7, 3)
    _compare(reference, simulation, motion.numpy(), velocity.numpy(), (28, 44))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_dyn_cuda_simulation_is_bit_identical(exported):
    _model, _calibration, _manifest, params, config = exported
    reference = Int8Reference(params, config, check_overflow=True)
    simulation = QuantizedTorchModel(params, config, device="cuda")
    motion, velocity = _frames(11, 4)
    _compare(reference, simulation, motion.numpy(), velocity.numpy(), RESOLUTION)


def test_zero_basis_is_a_no_op(tmp_path):
    """An untrained (all-zero) basis must not disturb the character features."""
    model = _dyn_model()
    with torch.no_grad():
        model.renderer.char_dyn_basis.zero_()
    _calibration, _manifest, params, config = _export(model, tmp_path / "int8")
    reference = Int8Reference(params, config, check_overflow=True)
    simulation = QuantizedTorchModel(params, config, device="cpu")
    motion, velocity = _frames(5, 2)
    ref, _sim = _compare(reference, simulation, motion.numpy(), velocity.numpy(), RESOLUTION)
    assert np.all(ref["layers"]["char.dyn_table.q"] == 0)
    assert np.all(ref["layers"]["char.dyn_feat.q"] == 0)
    # feat_sum is the table sample re-expressed in the calibrated sum scale.
    sum_scale = float(params["char.feat_sum.scale"])
    summed = ref["layers"]["char.feat_sum.q"]
    plain = ref["layers"]["char.feat.q"] * float(params["char.table.scale"])
    unclipped = np.abs(summed) < 127
    assert unclipped.mean() > 0.99
    assert np.abs(summed * sum_scale - plain)[unclipped].max() <= 0.5 * sum_scale * (1 + 1e-4)


def test_percentile_calibration_with_dyn(tmp_path):
    model = _dyn_model()
    calibration, _manifest, params, config = _export(model, tmp_path / "int8", method="percentile")
    assert calibration["method"] == "percentile"
    reference = Int8Reference(params, config, check_overflow=True)
    simulation = QuantizedTorchModel(params, config, device="cpu")
    motion, velocity = _frames(13, 2)
    _compare(reference, simulation, motion.numpy(), velocity.numpy(), RESOLUTION)


# ---------------------------------------------------------------------------
# Opt-in accuracy options
# ---------------------------------------------------------------------------


def test_logit_clip_caps_sigmoid_input_scale(tmp_path):
    model = _dyn_model()
    with torch.no_grad():
        # Force a wide logit range, as in the real heavy-tailed checkpoints.
        model.renderer.char_decoder[4].weight.mul_(400.0)
    _c0, _m0, plain, _cfg0 = _export(model, tmp_path / "plain")
    _c1, manifest, clipped, config = _export(model, tmp_path / "clip", logit_clip=8.0)
    assert float(plain["char.conv4.out_scale"]) > 8.0 / 127.0
    assert float(clipped["char.conv4.out_scale"]) == pytest.approx(8.0 / 127.0, rel=1e-6)
    assert manifest["quantization"]["logit_clip"] == 8.0
    # Everything upstream of conv4's requantize is untouched.
    for key in ("char.conv4.wq", "char.conv4.bq", "char.conv2.wq", "char.silu1.lut", "char.dyn.basis.q"):
        assert np.array_equal(plain[key], clipped[key]), key
    assert not np.array_equal(plain["char.sigmoid.lut"], clipped["char.sigmoid.lut"])

    reference = Int8Reference(clipped, config, check_overflow=True)
    simulation = QuantizedTorchModel(clipped, config, device="cpu")
    motion, velocity = _frames(21, 3)
    ref, _sim = _compare(reference, simulation, motion.numpy(), velocity.numpy(), RESOLUTION)
    with torch.no_grad():
        target = model(torch.cat([motion, velocity], dim=1), resolution=RESOLUTION)["image"].numpy()
    base = Int8Reference(plain, config).forward(motion.numpy(), velocity.numpy(), resolution=RESOLUTION)
    assert float(np.mean(psnr(ref["image"], target))) > float(np.mean(psnr(base["image"], target)))


@pytest.mark.parametrize("branches", [["char"], ["char", "scene"]])
def test_per_channel_activation_scales(tmp_path, branches):
    model = _dyn_model()
    with torch.no_grad():
        # Channels of very different magnitude: the case per-tensor scales lose.
        model.renderer.char_decoder[0].weight.mul_(torch.logspace(-1, 1, 16).view(16, 1, 1, 1))
        model.renderer.char_decoder[0].bias.mul_(torch.logspace(-1, 1, 16))
    _c0, _m0, plain, _cfg0 = _export(model, tmp_path / "plain")
    calibration, manifest, params, config = _export(
        model, tmp_path / "pc", act_per_channel=branches
    )
    wanted = set(per_channel_act_names(branches))
    assert wanted <= set(calibration["channel_scales"])
    assert manifest["quantization"]["activation_per_channel"] == sorted(wanted)

    assert params["char.silu0.lut"].shape == (16, 256)
    assert params["char.silu1.lut"].shape == (16, 256)
    assert params["char.sigmoid.lut"].shape == (4, 256)
    assert params["char.sigmoid.lut"].dtype == np.uint8
    assert params["char.film.act_scale"].shape == (C,)
    assert params["char.conv0.in_scale"].shape == (C,) and params["char.conv0.out_scale"].shape == (16,)
    if "scene" in branches:
        assert params["scene.silu0.lut"].shape == (16, 256)
        assert params["scene.sigmoid.lut"].shape == (3, 256)
    else:
        assert params["scene.silu0.lut"].shape == (256,)
        for key in ("scene.conv0.wq", "scene.conv0.M", "scene.silu0.lut", "scene.sigmoid.lut"):
            assert np.array_equal(plain[key], params[key]), key
    # FrameNet is never per-channel.
    for key in ("frame.trunk0.wq", "frame.silu0.lut", "frame.z.M"):
        assert np.array_equal(plain[key], params[key]), key
    luts = {entry["name"]: entry for entry in manifest["luts"]}
    assert luts["char.silu0"]["channels"] == 16 and luts["char.silu0"]["entries"] == 256
    assert manifest["summary"]["lut_bytes"] == sum(
        params[key].size for key in params if key.endswith(".lut") and not key.endswith("gamma_lut")
    )

    reference = Int8Reference(params, config, check_overflow=True)
    simulation = QuantizedTorchModel(params, config, device="cpu")
    motion, velocity = _frames(31, 4)
    ref, _sim = _compare(reference, simulation, motion.numpy(), velocity.numpy(), RESOLUTION)
    with torch.no_grad():
        target = model(torch.cat([motion, velocity], dim=1), resolution=RESOLUTION)["image"].numpy()
    base = Int8Reference(plain, config).forward(motion.numpy(), velocity.numpy(), resolution=RESOLUTION)
    per_channel_psnr = float(np.mean(psnr(ref["image"], target)))
    per_tensor_psnr = float(np.mean(psnr(base["image"], target)))
    assert per_channel_psnr > per_tensor_psnr, (per_channel_psnr, per_tensor_psnr)


def test_per_channel_works_without_dyn(tmp_path):
    torch.manual_seed(0)
    model = StudentModel(
        z_dim=8, warp_grid=8, channels=8, char_table=16, scene_table=24, frame_hidden=16,
        pixel_hidden=16, resolution=(32, 32),
    )
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            parameter.normal_(0.0, 1.0 if "feature_table" in name else 0.1)
    model.eval()
    calibration = calibrate(
        model, _batches(), resolution=(32, 32), method="percentile",
        per_channel=per_channel_act_names(["char"]),
    )
    # Without the opt-in flag the extra statistics are ignored.
    export_int8(model, calibration, tmp_path / "plain", resolution=(32, 32))
    plain, _ = load_int8(tmp_path / "plain" / "int8.npz")
    assert plain["char.silu0.lut"].shape == (256,)
    assert "char.dyn.basis.q" not in plain
    export_int8(model, calibration, tmp_path / "pc", resolution=(32, 32), act_per_channel=["char"])
    params, config = load_int8(tmp_path / "pc" / "int8.npz")
    motion, velocity = _frames(41, 2)
    _compare(
        Int8Reference(params, config, check_overflow=True),
        QuantizedTorchModel(params, config, device="cpu"),
        motion.numpy(), velocity.numpy(), (32, 32),
    )
    with pytest.raises(KeyError):
        export_int8(model, calibration, tmp_path / "bad", resolution=(32, 32), act_per_channel=["scene"])


# ---------------------------------------------------------------------------
# Stage-2 A3 options: per-channel tables, dynamic dyn scale, INT16 warp heads
# ---------------------------------------------------------------------------


def test_dynamic_dyn_and_per_channel_tables_bitwise(tmp_path):
    model = _dyn_model()
    calibration, manifest, params, config = _export(
        model,
        tmp_path / "adv",
        act_per_channel=["char", "scene", "feat"],
        table_per_channel=["char", "scene"],
        dyn_table_dynamic=True,
    )
    assert "char.dyn.dynamic" in params and int(params["char.dyn.dynamic"]) == 1
    assert "char.dyn.table.scale" not in params
    assert params["char.table.scale"].shape == (C,)
    assert params["char.feat_sum.scale"].shape == (C,)
    assert params["char.dyn.add_norm_shift"].shape == ()
    layers = {entry["name"]: entry for entry in manifest["layers"]}
    assert layers["char.dyn_blend"]["out_scale"] == "per-frame/per-channel"
    assert manifest["quantization"]["dyn_table_dynamic"] is True

    reference = Int8Reference(params, config, check_overflow=True)
    simulation = QuantizedTorchModel(params, config, device="cpu")
    motion, velocity = _frames(77, 4)
    ref, _sim = _compare(reference, simulation, motion.numpy(), velocity.numpy(), RESOLUTION)
    # The per-frame scale is derived from the accumulator max, so every frame
    # uses the full signed range and the max differs between frames.
    maxima = ref["layers"]["char.dyn_table.max.q"]
    assert maxima.shape == (4, C)
    assert np.all(maxima >= 0)
    assert np.abs(ref["layers"]["char.dyn_table.q"]).max() <= 127


def test_warp_heads_int16_bitwise(tmp_path):
    model = _dyn_model()
    _cal, manifest, params, config = _export(model, tmp_path / "w16", warp_heads_int16=True)
    assert int(params["frame.char_warp.qmax"]) == 32767
    assert int(params["frame.scene_warp.qmax"]) == 32767
    layers = {entry["name"]: entry for entry in manifest["layers"]}
    assert layers["frame.char_warp"]["act_bits"] == 16
    assert layers["frame.char_warp"]["acc_bound"] < 1 << 31
    assert manifest["quantization"]["warp_heads_int16"] is True

    reference = Int8Reference(params, config, check_overflow=True)
    simulation = QuantizedTorchModel(params, config, device="cpu")
    motion, velocity = _frames(78, 4)
    ref, _sim = _compare(reference, simulation, motion.numpy(), velocity.numpy(), RESOLUTION)
    warp = ref["layers"]["frame.char_warp.q"]
    assert np.abs(warp).max() <= 32767
    assert np.abs(warp).max() > 127  # the wider grid is actually used


def test_per_channel_film_bitwise(tmp_path):
    model = _dyn_model()
    calibration, manifest, params, config = _export(
        model, tmp_path / "film_pc", act_per_channel=["char", "scene", "film"]
    )
    assert params["char.film.gamma_lut"].shape == (C, 256)
    assert params["scene.film.gamma_lut"].shape == (C, 256)
    assert params["char.film.beta_m"].shape == (C,)
    assert params["char.film.gain_scale"].shape == (C,)
    assert manifest["quantization"]["activation_per_channel"] == sorted(
        per_channel_act_names(["char", "scene", "film"])
    )
    reference = Int8Reference(params, config, check_overflow=True)
    simulation = QuantizedTorchModel(params, config, device="cpu")
    motion, velocity = _frames(79, 4)
    _compare(reference, simulation, motion.numpy(), velocity.numpy(), RESOLUTION)


def test_frame_per_channel_bitwise(tmp_path):
    """FrameNet per-channel scales: vector input scale + C x 256 SiLU LUTs."""
    model = _dyn_model()
    calibration = calibrate(
        model,
        _batches(),
        resolution=RESOLUTION,
        method="max-abs",
        per_channel=per_channel_act_names(["frame"]),
    )
    manifest = export_int8(
        model,
        calibration,
        tmp_path / "frame_pc",
        resolution=RESOLUTION,
        act_per_channel=["frame"],
    )
    params, config = load_int8(tmp_path / "frame_pc" / "int8.npz")
    assert params["frame.input_scale"].shape == (36,)
    assert params["frame.silu0.lut"].shape == (16, 256)
    assert params["frame.silu1.lut"].shape == (16, 256)
    assert params["frame.trunk0.in_scale"].shape == (36,)
    assert params["frame.trunk2.in_scale"].shape == (16,)
    assert manifest["quantization"]["activation_per_channel"] == sorted(
        per_channel_act_names(["frame"])
    )
    # The vector input scale is really used (a constant scale would be a scalar).
    assert np.all(np.asarray(params["frame.input_scale"]) > 0)

    reference = Int8Reference(params, config, check_overflow=True)
    simulation = QuantizedTorchModel(params, config, device="cpu")
    motion, velocity = _frames(83, 4)
    _compare(reference, simulation, motion.numpy(), velocity.numpy(), RESOLUTION)
    # FrameNet-only per-channel scales must not disturb the decoder path.
    plain_cal = calibrate(model, _batches(), resolution=RESOLUTION, method="max-abs")
    export_int8(model, plain_cal, tmp_path / "plain", resolution=RESOLUTION)
    plain, _ = load_int8(tmp_path / "plain" / "int8.npz")
    for key in ("char.conv0.wq", "char.silu0.lut", "char.conv4.bq"):
        assert np.array_equal(plain[key], params[key]), key


def test_decoder_block_bitwise(tmp_path):
    """Group/tile block-floating-point decoder (pure INT8) is bit-exact."""
    model = _dyn_model()
    calibration = calibrate(
        model,
        _batches(),
        resolution=RESOLUTION,
        method="max-abs",
        per_channel=per_channel_act_names(["char", "scene", "feat", "film"]),
    )
    export_int8(
        model,
        calibration,
        tmp_path / "block",
        resolution=RESOLUTION,
        act_per_channel=["char", "scene", "feat", "film"],
        table_per_channel=["char", "scene"],
        dyn_table_dynamic=True,
        decoder_block=True,
        block_groups=4,
        block_tile=4,
        block_exponents=8,
    )
    params, config = load_int8(tmp_path / "block" / "int8.npz")
    assert "decoder_block_json" in params
    assert params["char.silu0.lut"].ndim == 3
    assert params["char.sigmoid.lut"].ndim == 3
    assert params["char.film.act.block.table"].shape == (4, 8)
    assert "char.conv0.M" not in params
    reference = Int8GroupReference(params, config, check_overflow=True)
    simulation = QuantizedGroupTorchModel(tmp_path / "block" / "int8.npz", device="cpu")
    motion, velocity = _frames(84, 3)
    _compare(reference, simulation, motion.numpy(), velocity.numpy(), RESOLUTION)


def test_renderer_int16_bitwise(tmp_path):
    """Full 16-bit renderer + FrameNet activations (INT8 weights)."""
    model = _dyn_model()
    calibration, manifest, params, config = _export(
        model,
        tmp_path / "r16",
        act_per_channel=["char", "scene", "feat", "film"],
        table_per_channel=["char", "scene"],
        dyn_table_dynamic=True,
        renderer_int16=True,
    )
    assert manifest["quantization"]["renderer_int16"] is True
    assert manifest["quantization"]["frame_int16"] is True
    assert params["char.table.q"].dtype == np.int16
    assert params["scene.table.q"].dtype == np.int16
    assert params["frame.silu0.lut"].shape == (65536,)
    assert params["frame.silu1.lut"].shape == (65536,)
    assert params["char.silu0.lut"].shape == (65536,)
    assert params["char.sigmoid.lut"].shape == (65536,)
    assert int(params["frame.input_qmax"]) == 32767
    assert int(params["char.dyn.blend_qmax"]) == 32767
    assert int(params["char.feat_sum.qmax"]) == 32767
    assert int(params["char.film.act_qmax"]) == 32767
    assert params["char.feat_sum.scale"].shape == (C,)
    layers = {entry["name"]: entry for entry in manifest["layers"]}
    assert layers["char.conv0"]["act_bits"] == 16
    assert layers["frame.trunk0"]["act_bits"] == 16
    assert layers["char.table_sample"]["act_bits"] == 16
    assert layers["char.table"]["weight_bits"] == 16
    # Every matmul accumulator must still fit INT32.
    for entry in layers.values():
        if entry.get("acc_bits") == 32:
            assert entry["acc_bound"] < 1 << 31, entry["name"]

    reference = Int8Reference(params, config, check_overflow=True)
    simulation = QuantizedTorchModel(params, config, device="cpu")
    motion, velocity = _frames(81, 4)
    ref, _sim = _compare(reference, simulation, motion.numpy(), velocity.numpy(), RESOLUTION)
    assert np.abs(ref["layers"]["frame.char_warp.q"]).max() > 127  # wider grid
    assert np.abs(ref["layers"]["char.feat_sum.q"]).max() > 127
