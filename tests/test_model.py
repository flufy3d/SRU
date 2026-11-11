"""Model contract tests (model-v0.md)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from nru.models.student import (
    FrameNet,
    StudentModel,
    WarpedFeatureRenderer,
    count_parameters,
    grid_sample_deterministic,
    macs_per_pixel,
)


def test_frame_net_shapes_and_zero_warps():
    net = FrameNet(input_dim=36, z_dim=16, warp_grid=16, hidden=64)
    out = net(torch.zeros(3, 36))
    assert out["z"].shape == (3, 16)
    assert out["char_warp"].shape == (3, 2, 16, 16)
    assert out["scene_warp"].shape == (3, 2, 16, 16)
    # warp output layers are zero-initialised => identity sampling at step 0
    assert torch.count_nonzero(out["char_warp"]) == 0
    assert torch.count_nonzero(out["scene_warp"]) == 0


def test_grid_sample_forward_matches_torch():
    torch.manual_seed(0)
    table = torch.randn(1, 4, 9, 11, dtype=torch.float64)
    grid = torch.rand(2, 7, 5, 2, dtype=torch.float64) * 1.8 - 0.9
    ours = grid_sample_deterministic(table, grid)
    ref = F.grid_sample(
        table.expand(2, -1, -1, -1),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    assert torch.equal(ours, ref)


def test_grid_sample_gradcheck():
    torch.manual_seed(0)
    table = torch.randn(1, 3, 7, 9, dtype=torch.float64, requires_grad=True)
    grid = (torch.rand(2, 5, 6, 2, dtype=torch.float64) * 1.6 - 0.8).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda t, g: grid_sample_deterministic(t, g), (table, grid), eps=1e-6, atol=1e-5
    )


def test_renderer_output_shapes_and_ranges(tiny_model_config):
    torch.manual_seed(0)
    renderer = WarpedFeatureRenderer(
        channels=tiny_model_config["channels"],
        char_table=tiny_model_config["char_table"],
        scene_table=tiny_model_config["scene_table"],
        warp_grid=tiny_model_config["warp_grid"],
        z_dim=tiny_model_config["z_dim"],
        pixel_hidden=tiny_model_config["pixel_hidden"],
        resolution=32,
    )
    batch = 2
    z = torch.randn(batch, 16)
    char_warp = torch.zeros(batch, 2, 8, 8)
    scene_warp = torch.zeros(batch, 2, 8, 8)
    out = renderer(z, char_warp, scene_warp, resolution=32)
    for key in ("image", "char_rgb", "scene_rgb"):
        assert out[key].shape == (batch, 3, 32, 32)
    assert out["alpha"].shape == (batch, 1, 32, 32)
    for key in ("image", "char_rgb", "scene_rgb", "alpha"):
        assert float(out[key].min()) >= 0.0
        assert float(out[key].max()) <= 1.0
    # FiLM gamma/beta are zero-initialised, so z has no effect at step 0.
    out2 = renderer(z + 1.0, char_warp, scene_warp, resolution=32)
    assert torch.allclose(out["image"], out2["image"], atol=1e-7)


def test_renderer_film_changes_after_nonzero_init():
    torch.manual_seed(0)
    renderer = WarpedFeatureRenderer(
        channels=8, char_table=16, scene_table=16, warp_grid=8, z_dim=16, pixel_hidden=16, resolution=32
    )
    with torch.no_grad():
        renderer.char_film.weight.normal_()
        renderer.scene_film.weight.normal_()
        renderer.char_film.bias.normal_()
        renderer.scene_film.bias.normal_()
    z = torch.zeros(1, 16)
    out0 = renderer(z, torch.zeros(1, 2, 8, 8), torch.zeros(1, 2, 8, 8), resolution=32)
    z[0, 0] = 1.0
    out1 = renderer(z, torch.zeros(1, 2, 8, 8), torch.zeros(1, 2, 8, 8), resolution=32)
    assert not torch.allclose(out0["image"], out1["image"])


def test_student_shape_256_and_512():
    model = StudentModel(resolution=256)
    model.eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 36))
    assert out["image"].shape == (1, 3, 256, 256)
    assert out["alpha"].shape == (1, 1, 256, 256)

    # 256-trained tables can render directly at 512 (fully convolutional /
    # per-pixel decoder, model-v0.md section 3).
    with torch.no_grad():
        out512 = model(torch.zeros(1, 36), resolution=512)
    assert out512["image"].shape == (1, 3, 512, 512)

    model512 = StudentModel(
        char_table=128, scene_table=256, resolution=512
    )
    with torch.no_grad():
        out512b = model512(torch.zeros(1, 36))
    assert out512b["image"].shape == (1, 3, 512, 512)
    assert 1.2e6 < model512.count_parameters() < 1.6e6


def test_parameter_and_macs_accounting():
    model = StudentModel()
    detail = model.count_parameters(detail=True)
    assert detail["total"] == count_parameters(model)
    assert detail["total"] > 300_000
    assert detail["feature_tables"] == 16 * 64 * 64 + 16 * 128 * 128
    macs = model.macs_per_pixel(detail=True)
    assert macs["char_mlp"] == 16 * 32 + 32 * 32 + 32 * 4
    assert macs["scene_mlp"] == 16 * 32 + 32 * 32 + 32 * 3
    assert macs["total"] == macs_per_pixel(model)
    assert macs["total"] > 3000


def test_parts_save_load(tmp_path):
    torch.manual_seed(0)
    model = StudentModel(resolution=64)
    model.eval()
    x = torch.randn(2, 36)
    with torch.no_grad():
        before = model(x)["image"]
    model.save_parts(tmp_path, prefix="a_")
    assert (tmp_path / "a_frame_net.pth").exists()
    assert (tmp_path / "a_renderer.pth").exists()

    other = StudentModel(resolution=64)
    other.load_parts(tmp_path, prefix="a_")
    other.eval()
    with torch.no_grad():
        after = other(x)["image"]
    assert torch.equal(before, after)


def test_from_config_roundtrip():
    cfg = {
        "char_table": [32, 32],
        "scene_table": [48, 48],
        "channels": 8,
        "frame_hidden": 24,
        "pixel_hidden": 16,
        "warp_grid": 8,
        "resolution": 64,
    }
    model = StudentModel.from_config(cfg)
    out = model.to_config()
    assert out["char_table"] == [32, 32]
    assert out["scene_table"] == [48, 48]
    assert out["channels"] == 8
    assert out["resolution"] == [64, 64]
