"""Bit-exactness tests for the A3 INT8 reference and PyTorch simulation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from nru.evaluate import load_checkpoint_model
from nru.metrics import psnr
from nru.models import StudentModel
from nru.quantize import calibrate, export_int8
from nru.quantized_torch import QuantizedTorchModel
from nru.reference_int import Int8Reference, load_int8

RESOLUTION = (32, 32)


def _random_checkpoint(path, seed: int = 0):
    """Small StudentModel with every branch active (warp/FiLM are not zero)."""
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
    payload = {
        "version": 1,
        "model_config": model.to_config(),
        "model": model.state_dict(),
    }
    torch.save(payload, path)
    return model


def _calibration_batches(seed: int = 1, batches: int = 6, batch_size: int = 4):
    generator = torch.Generator().manual_seed(seed)
    for _ in range(batches):
        motion = torch.rand(batch_size, 18, generator=generator) * 2.0 - 1.0
        motion[:, 3:15] = torch.rand(batch_size, 12, generator=generator)
        velocity = (torch.rand(batch_size, 18, generator=generator) * 2.0 - 1.0) * 0.05
        yield motion, velocity


def _quantize_model(model, out_dir, resolution=RESOLUTION):
    calibration = calibrate(
        model,
        _calibration_batches(),
        resolution=resolution,
        method="max-abs",
    )
    manifest = export_int8(
        model,
        calibration,
        out_dir,
        resolution=resolution,
        checkpoint=None,
    )
    params, config = load_int8(out_dir / "int8.npz")
    return params, config, manifest


@pytest.fixture(scope="module")
def quantized(tmp_path_factory):
    root = tmp_path_factory.mktemp("a3_reference")
    checkpoint = root / "random.pth"
    model = _random_checkpoint(checkpoint)
    params, config, manifest = _quantize_model(model, root / "int8")
    return model, params, config, manifest, root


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
    assert np.array_equal(
        ref["alpha_q"].astype(np.int64), sim["alpha_q"].detach().cpu().numpy().astype(np.int64)
    )
    return ref, sim


def test_reference_matches_torch_simulation(quantized):
    model, params, config, manifest, _root = quantized
    reference = Int8Reference(params, config, check_overflow=True)
    simulation = QuantizedTorchModel(params, config, device="cpu")

    generator = torch.Generator().manual_seed(99)
    frames = 8
    motion = torch.rand(frames, 18, generator=generator) * 2.0 - 1.0
    motion[:, 3:15] = torch.rand(frames, 12, generator=generator)
    velocity = (torch.rand(frames, 18, generator=generator) * 2.0 - 1.0) * 0.05

    ref, _sim = _compare(
        reference,
        simulation,
        motion.numpy(),
        velocity.numpy(),
        RESOLUTION,
    )

    # Quantization must stay in the same ballpark as the float model.
    with torch.no_grad():
        float_out = model(torch.cat([motion, velocity], dim=1), resolution=RESOLUTION)
    int8_psnr = float(np.mean(psnr(ref["image"], float_out["image"].numpy())))
    assert int8_psnr > 20.0, int8_psnr
    assert ref["image"].std() > 1e-3


def test_int8_renderer_matches_simulation(quantized):
    from nru.runtime import Int8Renderer

    _model, params, config, _manifest, root = quantized
    renderer = Int8Renderer(root / "int8", device="cpu")
    simulation = QuantizedTorchModel(params, config, device="cpu")

    generator = torch.Generator().manual_seed(5)
    motion = torch.rand(4, 18, generator=generator) * 2.0 - 1.0
    motion[:, 3:15] = torch.rand(4, 12, generator=generator)
    velocity = (torch.rand(4, 18, generator=generator) * 2.0 - 1.0) * 0.05
    expected = simulation.forward(motion, velocity, resolution=RESOLUTION)
    actual = renderer.render_batch(motion.numpy(), velocity.numpy())

    assert torch.equal(actual["image"], expected["image"].clamp(0, 1))
    assert torch.equal(actual["alpha"], expected["alpha"].clamp(0, 1))


def test_non_square_resolution(quantized):
    _model, params, config, _manifest, _root = quantized
    reference = Int8Reference(params, config, check_overflow=True)
    simulation = QuantizedTorchModel(params, config, device="cpu")
    generator = torch.Generator().manual_seed(7)
    motion = torch.rand(3, 18, generator=generator) * 2.0 - 1.0
    velocity = (torch.rand(3, 18, generator=generator) * 2.0 - 1.0) * 0.05
    _compare(reference, simulation, motion.numpy(), velocity.numpy(), (28, 36))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_simulation_is_bit_identical(quantized):
    _model, params, config, _manifest, _root = quantized
    reference = Int8Reference(params, config, check_overflow=True)
    simulation = QuantizedTorchModel(params, config, device="cuda")
    generator = torch.Generator().manual_seed(11)
    motion = torch.rand(4, 18, generator=generator) * 2.0 - 1.0
    velocity = (torch.rand(4, 18, generator=generator) * 2.0 - 1.0) * 0.05
    _compare(reference, simulation, motion.numpy(), velocity.numpy(), RESOLUTION)
