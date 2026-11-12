"""QAT contract: the fake-quant forward exports to the integer program it trains.

The stage-2 QAT rewrite freezes every scale and fake-quantizes the same
program ``nru.quantize`` exports.  These tests pin the two properties that the
old implementation violated: the frozen checkpoint exports bit-exactly, and
the fake forward is close to the exported integer model (same PSNR ballpark).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from nru.metrics import psnr
from nru.models import StudentModel
from nru.quantize import calibrate, per_channel_act_names
from nru.qat import (
    _qat_metadata,
    export_qat_checkpoint,
    freeze_qat,
    prepare_qat,
)
from nru.quantized_torch import QuantizedTorchModel
from nru.reference_int import Int8Reference, load_int8

RESOLUTION = (40, 40)
K, C, D = 5, 8, 12
WINDOW = (0.25, 0.2, 0.75, 0.8)


def _model(seed: int = 0) -> StudentModel:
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
                parameter.normal_(0.0, 1.0)
            elif name.endswith("bias"):
                parameter.normal_(0.0, 0.05)
            else:
                parameter.normal_(0.0, 0.1)
    return model.eval()


def _batches(seed: int = 3, batches: int = 6, batch_size: int = 4):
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


def _prepared(tmp_path):
    model = _model()
    calibration = calibrate(
        model,
        _batches(),
        resolution=RESOLUTION,
        method="percentile",
        percentile=99.9,
        per_channel=per_channel_act_names(["char", "scene", "feat"]),
        sample_mode="random",
    )
    qat = prepare_qat(
        model,
        calibration,
        act_per_channel=["char", "scene", "feat"],
        table_per_channel=["char", "scene"],
        dyn_table_dynamic=True,
        warp_heads_int16=True,
    )
    return model, calibration, qat


def test_fake_forward_is_finite_and_gradients_flow(tmp_path):
    model, _cal, qat = _prepared(tmp_path)
    qat.train()
    motion, velocity = _frames(41, 2)
    out = qat(torch.cat([motion, velocity], dim=1), resolution=RESOLUTION)
    assert torch.isfinite(out["image"]).all()
    loss = (out["image"] ** 2).mean()
    loss.backward()
    grads = [p.grad for p in qat.parameters() if p.requires_grad]
    assert any(g is not None and torch.isfinite(g).all() for g in grads)


def test_frozen_checkpoint_exports_bit_exact_and_close(tmp_path):
    model, _cal, qat = _prepared(tmp_path)
    qat.eval()
    motion, velocity = _frames(42, 3)
    with torch.no_grad():
        fake = qat(torch.cat([motion, velocity], dim=1), resolution=RESOLUTION)

    freeze_qat(qat)
    # Every trained weight is on its frozen grid: re-quantizing is a no-op.
    for name, scale in qat.weight_scale.items():
        module = qat._layer_modules[qat._specs[name].weight_key[: -len(".weight")]]
        n = module.weight.dim()
        ws = torch.as_tensor(scale, dtype=module.weight.dtype).reshape((-1,) + (1,) * (n - 1))
        s_in = qat.in_scale[name]
        if np.ndim(s_in) > 0:
            s_in_t = torch.as_tensor(s_in, dtype=module.weight.dtype).reshape(
                (1, -1) + (1,) * (n - 2)
            )
            grid = (module.weight * s_in_t / ws).round()
            rebuilt = grid * ws / s_in_t
        else:
            grid = (module.weight / ws).round()
            rebuilt = grid * ws
        assert torch.allclose(module.weight, rebuilt, atol=1e-6), name

    checkpoint = tmp_path / "qat.pth"
    torch.save(
        {
            "version": 2,
            "kind": "nru-qat-frozen",
            "model_config": qat.model.to_config(),
            "model": qat.model.state_dict(),
            "qat": _qat_metadata(qat, steps=0),
        },
        checkpoint,
    )
    export_qat_checkpoint(checkpoint, tmp_path / "int8", resolution=RESOLUTION)
    params, config = load_int8(tmp_path / "int8" / "int8.npz")
    reference = Int8Reference(params, config, check_overflow=True)
    simulation = QuantizedTorchModel(params, config, device="cpu")
    ref = reference.forward(motion.numpy(), velocity.numpy(), resolution=RESOLUTION, collect=True)
    sim = simulation.forward(motion, velocity, resolution=RESOLUTION, collect=True)
    for name in sorted(ref["layers"]):
        diff = int(
            np.max(
                np.abs(
                    ref["layers"][name].astype(np.int64)
                    - sim["layers"][name].cpu().numpy().astype(np.int64)
                )
            )
        )
        assert diff == 0, name
    assert np.array_equal(
        ref["image_q"].astype(np.int64), sim["image_q"].cpu().numpy().astype(np.int64)
    )

    # The fake forward is the same program up to float/Q12 sampling details.
    fake_psnr = float(np.mean(psnr(fake["image"].numpy(), ref["image"])))
    assert fake_psnr > 35.0, fake_psnr
