"""Cross-module smoke: D's rasterizer buffers feed C's conditional shader."""

import numpy as np
import torch

from nru.runtime_mesh import Rasterizer
from nru.shader.model import NeuralShader, ShaderModelConfig


def _quad():
    # Camera space: +X right, +Y up, +Z forward. Quad at z=3, facing the camera.
    vertices = torch.tensor(
        [[-1.0, -1.0, 3.0], [1.0, -1.0, 3.0], [1.0, 1.0, 3.0], [-1.0, 1.0, 3.0]],
        dtype=torch.float32,
    )
    faces = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.long)
    uvs = torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=torch.float32)
    parts = torch.tensor([2, 2], dtype=torch.uint8)
    return vertices, faces, uvs, parts


def test_rasterizer_buffers_feed_shader():
    res = 64
    raster = Rasterizer(
        res,
        fx=100.0,
        fy=100.0,
        cx=res / 2.0,
        cy=res / 2.0,
        near=0.1,
        far=10.0,
        aa=1,
        device="cpu",
    )
    vertices, faces, uvs, parts = _quad()
    out = raster.forward(vertices, faces, uvs, parts)
    for key in ("depth", "normal", "uv", "part", "alpha", "visibility"):
        assert key in out
        assert out[key].shape[-2:] == (res, res)
    assert out["alpha"].max() > 0.5
    assert out["part"].dtype == torch.uint8

    cfg = ShaderModelConfig(
        resolution=res,
        base_channels=8,
        context_channels=8,
        decoder_channels=8,
        residual_channels=4,
        cond_dim=16,
        cond_hidden=16,
        adapter_latent=8,
        texture_channels=8,
        texture_size=16,
        near=0.1,
        far=10.0,
    )
    model = NeuralShader(cfg).eval()
    base = {
        "depth": out["depth"].unsqueeze(0),
        "normal": out["normal"].unsqueeze(0),
        "uv": out["uv"].unsqueeze(0),
        "part": out["part"].unsqueeze(0).long(),
        "alpha": out["alpha"].unsqueeze(0),
        "visibility": out["visibility"].unsqueeze(0),
        "landmark": torch.zeros(1, cfg.landmark_dim, 3),
    }
    k = cfg.residual_layers
    residual = {
        "depth": torch.zeros(1, k, 1, res, res),
        "alpha": torch.zeros(1, k, 1, res, res),
        "normal": torch.zeros(1, k, 3, res, res),
        "uv": torch.zeros(1, k, 2, res, res),
        "part": torch.zeros(1, k, 1, res, res, dtype=torch.long),
        "feature": torch.zeros(1, k, 4, res, res),
    }
    with torch.no_grad():
        out2 = model(
            base,
            residual,
            torch.zeros(1, cfg.style_dim),
            torch.zeros(1, cfg.motion_dim),
        )
    assert out2["rgb"].shape == (1, 3, res, res)
    assert out2["alpha"].shape == (1, 1, res, res)
    assert out2["part_alpha"].shape == (1, 32, res, res)
    for key in ("rgb", "alpha", "part_alpha"):
        value = out2[key]
        assert torch.isfinite(value).all()
        assert float(value.min()) >= 0.0
        assert float(value.max()) <= 1.0
