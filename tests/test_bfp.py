"""Shared-exponent INT8 program (``nru.bfp``): bit-exactness and fidelity.

* the NumPy reference and the independent PyTorch simulation agree on every
  intermediate tensor (``max_abs_diff == 0``), for both per-frame precisions,
  with and without the per-frame expression layer;
* every MAC accumulator fits INT32 (``check_overflow``);
* the exponent rule picks the smallest shift that fits the mantissa;
* the integer output tracks the float model, and the QAT fake forward tracks
  the integer program it is trained against;
* a QAT checkpoint exports on its frozen scales and stays bit-exact.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from nru.bfp import (
    BfpReference,
    bfp_thresholds,
    collect_stats,
    default_cfg,
    derive_scales,
    export_bfp,
)
from nru.bfp_qat import BfpQat, run_bfp_qat
from nru.bfp_torch import BfpTorchModel
from nru.evaluate import load_checkpoint_model
from nru.models import StudentModel
from nru.reference_int import load_int8, round_away

RESOLUTION = (40, 40)
K, C, D = 5, 8, 12


def _model(seed: int = 0, dyn: bool = True) -> StudentModel:
    torch.manual_seed(seed)
    model = StudentModel(
        input_dim=36, z_dim=8, warp_grid=8, warp_scale=0.15, channels=C,
        char_table=16, scene_table=24, frame_hidden=16, pixel_hidden=16,
        resolution=RESOLUTION, dyn_basis=K if dyn else 0, dyn_table=D,
        dyn_window=(0.25, 0.2, 0.75, 0.8),
    )
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "feature_table" in name:
                parameter.normal_(0.0, 1.0)
                parameter.mul_(torch.linspace(0.5, 2.0, C).view(C, 1, 1))
            elif "dyn_basis" in name:
                parameter.normal_(0.0, 1.0)
                parameter.mul_(torch.linspace(0.2, 2.0, K).view(K, 1, 1, 1))
            elif name.endswith("bias"):
                parameter.normal_(0.0, 0.05)
            elif "warp_head" in name or "trunk" in name:
                # Large displacements: the per-frame path has to matter.
                parameter.normal_(0.0, 0.6)
            elif "decoder" in name:
                # Strong decoder: the image really depends on the features.
                parameter.normal_(0.0, 0.4)
            else:
                parameter.normal_(0.0, 0.1)
    return model.eval()


def _inputs(seed: int, count: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    motion = torch.rand(count, 18, generator=generator) * 2.0 - 1.0
    motion[:, 3:15] = torch.rand(count, 12, generator=generator)
    velocity = (torch.rand(count, 18, generator=generator) * 2.0 - 1.0) * 0.05
    return torch.cat([motion, velocity], dim=1)


def _export(model, out_dir, **cfg):
    stats = collect_stats(model, _inputs(1, 256), _inputs(2, 12), resolution=RESOLUTION)
    cfg = default_cfg(g_in=4, g_hid=8, **cfg)
    manifest = export_bfp(model, stats, out_dir, cfg=cfg, resolution=RESOLUTION)
    params, config = load_int8(out_dir / "int8.npz")
    return stats, cfg, manifest, params, config


def _bitwise(params, config, x):
    reference = BfpReference(params, config, check_overflow=True)
    simulation = BfpTorchModel(params, config)
    mo, ve = x[:, :18], x[:, 18:]
    ref = reference.forward(mo.numpy(), ve.numpy(), resolution=RESOLUTION, collect=True)
    sim = simulation.forward(mo, ve, resolution=RESOLUTION, collect=True)
    assert set(ref["layers"]) == set(sim["layers"])
    for name in sorted(ref["layers"]):
        expected = ref["layers"][name].astype(np.int64)
        actual = sim["layers"][name].cpu().numpy().astype(np.int64)
        assert expected.shape == actual.shape, name
        assert int(np.abs(expected - actual).max(initial=0)) == 0, name
    assert np.array_equal(ref["image_q"], sim["image_q"].cpu().numpy())
    return ref, sim


@pytest.mark.parametrize("frame_bits", [16, 8])
@pytest.mark.parametrize("dyn", [True, False])
def test_bfp_reference_matches_torch_bitwise(tmp_path, frame_bits, dyn):
    model = _model(dyn=dyn)
    _stats, _cfg, _manifest, params, config = _export(model, tmp_path, frame_bits=frame_bits)
    ref, _sim = _bitwise(params, config, _inputs(7, 3))
    expected = {"frame.in.q", "char.in.q", "char.in.j", "char.h0.q", "char.h1.j", "scene.logit", "image.q"}
    assert expected <= set(ref["layers"])
    assert ("dyn.table.q" in ref["layers"]) == dyn


def test_bfp_values_are_8_bit(tmp_path):
    """Every per-pixel multiplier operand is an 8-bit mantissa, weights INT8."""
    model = _model()
    _stats, cfg, _manifest, params, config = _export(model, tmp_path, frame_bits=8)
    ref = BfpReference(params, config, check_overflow=True)
    x = _inputs(9, 2)
    layers = ref.forward(x[:, :18].numpy(), x[:, 18:].numpy(), resolution=RESOLUTION, collect=True)["layers"]
    for name in ("char", "scene"):
        q = layers[f"{name}.in.q"]
        assert q.min() >= -127 and q.max() <= 127
        assert layers[f"{name}.in.j"].max() <= cfg["jmax_in"]
        assert np.abs(layers[f"{name}.c0.wq"]).max() <= 127
        for tag in ("h0", "h1"):
            q = layers[f"{name}.{tag}.q"]
            assert q.min() >= 0 and q.max() <= 255
            assert layers[f"{name}.{tag}.j"].max() <= cfg["jmax_hid"]
    # frame_bits=8: FrameNet activations are single bytes too.
    assert np.abs(layers["frame.in.q"]).max() <= 127
    for tag in ("h0", "h1"):
        assert layers[f"frame.{tag}.q"].min() >= 0 and layers[f"frame.{tag}.q"].max() <= 255
    assert np.abs(layers["frame.z.q"]).max() <= 127
    for key, value in params.items():
        if key.endswith(".wq") or key.endswith("table.q") or key == "dyn.basis.q":
            assert value.dtype == np.int8, key


@pytest.mark.parametrize("qmax", [127, 255])
def test_bfp_exponent_is_the_smallest_shift_that_fits(qmax):
    jmax = 10
    thr = bfp_thresholds(qmax, jmax)
    mags = np.unique(np.concatenate([np.arange(0, 3000), thr - 1, thr, thr + 1,
                                     np.random.default_rng(0).integers(0, qmax << jmax, 4000)]))
    mags = mags[mags >= 0]
    j = (mags[:, None] > thr[None, :]).sum(axis=1)
    fits = round_away(mags / np.exp2(j)) <= qmax
    assert fits[j < jmax].all()
    tighter = j > 0
    assert (round_away(mags[tighter] / np.exp2(j[tighter] - 1)) > qmax).all()


def test_bfp_tracks_float_model(tmp_path):
    model = _model()
    x = _inputs(11, 6)
    with torch.no_grad():
        float_image = model(x, resolution=RESOLUTION)["image"].clamp(0, 1).numpy()
    psnr = {}
    for frame_bits in (16, 8):
        _s, _c, _m, params, config = _export(model, tmp_path / str(frame_bits), frame_bits=frame_bits)
        sim = BfpTorchModel(params, config)
        image = sim.forward(x[:, :18], x[:, 18:], resolution=RESOLUTION)["image"].numpy()
        psnr[frame_bits] = -10.0 * np.log10(np.mean((image - float_image) ** 2))
    # Random high-frequency tables under large warps are a hard case (the real
    # student sits at 54 dB); measured 39.1 / 32.1 dB.  The single-byte
    # FrameNet must be clearly worse: its warp LSB is a visible displacement.
    assert psnr[16] > 37.0, psnr
    assert psnr[8] > 30.0, psnr
    assert psnr[16] > psnr[8] + 3.0, psnr


@pytest.mark.parametrize("frame_bits", [16, 8])
def test_bfp_qat_fake_forward_tracks_integer_program(tmp_path, frame_bits):
    model = _model()
    stats, cfg, _m, params, config = _export(model, tmp_path, frame_bits=frame_bits)
    scales = derive_scales(model.state_dict(), stats, cfg, model.to_config())
    qat = BfpQat(model, scales, cfg).eval()
    x = _inputs(13, 4)
    with torch.no_grad():
        fake = qat(x, resolution=RESOLUTION)["image"].numpy()
    integer = BfpTorchModel(params, config).forward(x[:, :18], x[:, 18:], resolution=RESOLUTION)["image"].numpy()
    psnr = -10.0 * np.log10(np.mean((fake - integer) ** 2))
    assert psnr > 50.0, psnr          # measured 54.6 dB; the float gap is 32-39 dB


def test_bfp_qat_checkpoint_exports_on_frozen_scales(tmp_path):
    model = _model()
    teacher = _model()
    stats, cfg, _m, _p, _c = _export(model, tmp_path / "ptq", frame_bits=16)
    scales = derive_scales(teacher.state_dict(), stats, cfg, teacher.to_config())
    val = {"x": _inputs(21, 4), "img": torch.rand(4, 3, *RESOLUTION)}
    log = run_bfp_qat(
        model, teacher, scales, cfg, _inputs(20, 64), out_dir=tmp_path / "qat", val=val,
        scope=("decoder", "tables"), steps=4, batch_size=2, lr=1e-3, val_every=2, log_every=2,
        resolution=RESOLUTION, device="cpu",
    )
    assert len(log["val"]) >= 2
    trained, _config, payload = load_checkpoint_model(tmp_path / "qat" / "qat_last.pth")
    moved = sum(
        float((a - b).abs().max())
        for (_n, a), (_m2, b) in zip(trained.state_dict().items(), teacher.state_dict().items())
    )
    assert moved > 0.0
    frozen = payload["bfp"]["scales"]
    for key, value in scales.items():
        assert np.allclose(np.asarray(frozen[key]), value), key
    export_bfp(trained, None, tmp_path / "int8", cfg=payload["bfp"]["cfg"], scales=frozen, resolution=RESOLUTION)
    params, config = load_int8(tmp_path / "int8" / "int8.npz")
    _bitwise(params, config, _inputs(22, 2))
    # FrameNet was outside the training scope: its integers are unchanged.
    ptq, _ = load_int8(tmp_path / "ptq" / "int8.npz")
    assert np.array_equal(ptq["f.t2.wq"], params["f.t2.wq"])
    assert not np.array_equal(ptq["char.c2.wq"], params["char.c2.wq"]) or not np.array_equal(
        ptq["char.table.q"], params["char.table.q"]
    )


def test_bfp_manifest_reports_cost_and_bits(tmp_path):
    model = _model()
    _s, cfg, manifest, params, _config = _export(model, tmp_path, frame_bits=16)
    summary = manifest["summary"]
    ph, c = 16, C
    assert summary["renderer_macs_per_pixel_detail"]["film"] == 0
    assert summary["renderer_macs_per_pixel_detail"]["char_mlp"] == c * ph + ph * ph + ph * 4
    assert summary["bits"]["weights"] == 8 and summary["bits"]["feature_tables"] == 8
    assert summary["bits"]["pixel_activation_mantissa"] == 8
    assert summary["bits"]["frame_activations"] == 16
    assert summary["frame_path_share"] < 0.5
    assert manifest["bfp"]["g_in"] == cfg["g_in"]
