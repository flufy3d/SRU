"""Contract tests for the conditional neural shader (Base Family v2, phase 1)."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import yaml

from nru.shader import (
    BaseFamilyShaderDataset,
    NeuralShader,
    ShaderLoss,
    ShaderLossWeights,
    ShaderModelConfig,
    VGGPerceptual,
    alpha_bce,
    collate_shader_batch,
    control7_to_motion,
    make_dummy_sample,
    masked_rgb_loss,
    normalise_base_rgb,
    part_alpha_bce,
    temporal_consistency,
)
from nru.shader.onnx import export_onnx
from nru.train_shader import main, run_training

TINY_CFG = {
    "resolution": 32,
    "style_dim": 16,
    "motion_dim": 18,
    "landmark_dim": 8,
    "base_channels": 8,
    "context_channels": 12,
    "context_scale": 8,
    "decoder_channels": 8,
    "residual_channels": 4,
    "residual_scale": 4,
    "residual_feature_dim": 2,
    "cond_dim": 16,
    "cond_hidden": 16,
    "adapter_latent": 8,
    "texture_channels": 4,
    "texture_size": 8,
}

REPO_ROOT = Path(__file__).resolve().parents[1]
MINGYUE_ROOT = REPO_ROOT / "data" / "b8" / "mingyue"
MINGYUE_CONFIG = REPO_ROOT / "configs" / "neural_shader_mingyue.yaml"
HITEM3D_CONFIG = REPO_ROOT / "configs" / "neural_shader_mingyue_hitem3d.yaml"


def _residual_paths() -> list[Path]:
    if not MINGYUE_ROOT.is_dir():
        return []
    return sorted((MINGYUE_ROOT / "clips").glob("*/residual.npz"))


def _residual_zip_stable(path: Path) -> bool:
    """True only for a currently valid, not-being-rewritten zip."""
    try:
        before = path.stat()
        with zipfile.ZipFile(path) as archive:
            archive.namelist()  # reads/validates the central directory
        time.sleep(0.1)
        after = path.stat()
        return (
            before.st_size == after.st_size
            and before.st_mtime_ns == after.st_mtime_ns
        )
    except (zipfile.BadZipFile, OSError, EOFError):
        return False


def _mingyue_ready() -> bool:
    paths = _residual_paths()
    return len(paths) >= 4 and all(_residual_zip_stable(path) for path in paths)


def _clone_dataset_without_residual(destination: Path) -> Path:
    """Hardlink/copy the mingyue dataset while omitting every residual.npz."""
    source = MINGYUE_ROOT
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("dataset.json", "split.json", "style_code.npy"):
        source_path = source / name
        if source_path.is_file():
            shutil.copy2(source_path, destination / name)
    for clip in sorted((source / "clips").iterdir()):
        if not clip.is_dir():
            continue
        out_clip = destination / "clips" / clip.name
        out_clip.mkdir(parents=True, exist_ok=True)
        for path in clip.rglob("*"):
            relative = path.relative_to(clip)
            target = out_clip / relative
            if path.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if path.name == "residual.npz":
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(path, target)
            except OSError:
                shutil.copy2(path, target)
    return destination


def tiny_config(**overrides) -> ShaderModelConfig:
    cfg = dict(TINY_CFG)
    cfg.update(overrides)
    return ShaderModelConfig.from_config(cfg)


def _sample(index: int, cfg: ShaderModelConfig) -> dict:
    h, w = cfg.full_resolution
    return make_dummy_sample(
        index,
        resolution=(h, w),
        seed=7,
        frames_per_clip=4,
        num_clips=2,
        style_dim=cfg.style_dim,
        motion_dim=cfg.motion_dim,
        landmark_dim=cfg.landmark_dim,
        residual_layers=cfg.residual_layers,
        residual_feature_dim=cfg.residual_feature_dim,
    )


def _batch(cfg: ShaderModelConfig, batch: int = 2) -> dict:
    return collate_shader_batch([_sample(i, cfg) for i in range(batch)])


def _forward(model: NeuralShader, batch: dict, **kwargs) -> dict:
    return model(
        batch["base"],
        batch["residual"],
        batch["style_code"],
        batch["motion"],
        **kwargs,
    )


# ---------------------------------------------------------------------------
# I/O and ranges
# ---------------------------------------------------------------------------


def test_io_shapes_and_ranges():
    cfg = tiny_config()
    model = NeuralShader(cfg).eval()
    batch = _batch(cfg)
    with torch.no_grad():
        out = _forward(model, batch)

    h, w = cfg.full_resolution
    assert out["rgb"].shape == (2, 3, h, w)
    assert out["alpha"].shape == (2, 1, h, w)
    assert out["part_alpha"].shape == (2, 32, h, w)
    for key in ("rgb", "alpha", "part_alpha"):
        assert torch.isfinite(out[key]).all()
        assert float(out[key].min()) >= 0.0
        assert float(out[key].max()) <= 1.0
    assert "layer_rgb" not in out


def test_optional_layer_outputs():
    cfg = tiny_config()
    model = NeuralShader(cfg).eval()
    batch = _batch(cfg)
    with torch.no_grad():
        out = _forward(model, batch, return_layers=True)
    h, w = cfg.full_resolution
    assert out["layer_rgb"].shape == (2, cfg.residual_layers, 3, h, w)
    assert out["layer_alpha"].shape == (2, cfg.residual_layers, 1, h, w)
    assert torch.isfinite(out["layer_rgb"]).all()
    assert float(out["layer_alpha"].min()) >= 0.0
    assert float(out["layer_alpha"].max()) <= 1.0


def test_part_alpha_quarter_resolution():
    cfg = tiny_config(part_alpha_scale=0.25)
    model = NeuralShader(cfg).eval()
    batch = _batch(cfg)
    with torch.no_grad():
        out = _forward(model, batch)
    h, w = cfg.full_resolution
    assert out["rgb"].shape == (2, 3, h, w)
    assert out["part_alpha"].shape == (2, 32, h // 4, w // 4)


def test_fixed_resolution_and_motion_contract():
    cfg = tiny_config(strict_resolution=True)
    model = NeuralShader(cfg).eval()
    batch = _batch(cfg)
    bad = {key: value.clone() for key, value in batch["base"].items()}
    bad["depth"] = torch.zeros(2, 1, 16, 16)
    with pytest.raises(ValueError, match="fixed resolution"):
        model(bad, batch["residual"], batch["style_code"], batch["motion"])

    with pytest.raises(ValueError, match="motion"):
        model(
            batch["base"],
            batch["residual"],
            batch["style_code"],
            torch.zeros(2, 17),
        )


def test_control7_padding():
    ctrl = torch.tensor([[0.1, -0.2, 0.3, 0.4, 0.5, 0.6, 0.7]])
    motion = control7_to_motion(ctrl, 18)
    assert motion.shape == (1, 18)
    assert torch.allclose(motion[:, :7], ctrl)
    assert torch.count_nonzero(motion[:, 7:]) == 0
    with pytest.raises(ValueError):
        control7_to_motion(torch.zeros(1, 6))


def test_base_rgb_normalisation_and_absent_fallback():
    uint8 = torch.tensor(
        [[[0, 255]], [[128, 255]], [[255, 0]]], dtype=torch.uint8
    )
    normalised = normalise_base_rgb(uint8)
    assert normalised.dtype == torch.float32
    assert tuple(normalised.shape) == (3, 1, 2)
    assert float(normalised.min()) >= 0.0 and float(normalised.max()) <= 1.0
    assert torch.allclose(normalised[0, 0], torch.tensor([0.0, 1.0]))
    assert torch.allclose(normalised[2, 0], torch.tensor([1.0, 0.0]))

    float_rgb = torch.tensor(
        [[[1.5, -0.5]], [[0.25, 0.5]], [[0.75, 1.0]]], dtype=torch.float16
    )
    clipped = normalise_base_rgb(float_rgb)
    assert float(clipped.min()) >= 0.0 and float(clipped.max()) <= 1.0

    cfg = tiny_config()
    model = NeuralShader(cfg).eval()
    batch = _batch(cfg)
    with torch.no_grad():
        out = _forward(model, batch)
    assert out["rgb"].shape == (2, 3, cfg.height, cfg.width)

    rgb_model = NeuralShader(tiny_config(base_rgb=True)).eval()
    with pytest.raises(ValueError, match="base_rgb"):
        _forward(rgb_model, batch)


def test_base_rgb_model_and_onnx(tmp_path: Path):
    cfg = tiny_config(base_rgb=True)
    model = NeuralShader(cfg).eval()
    batch = _batch(cfg)
    rgb = torch.rand(2, 3, cfg.height, cfg.width)
    batch["base"]["rgb"] = rgb
    batch["next"]["base"]["rgb"] = rgb
    with torch.no_grad():
        out = _forward(model, batch)
    assert out["rgb"].shape == (2, 3, cfg.height, cfg.width)
    assert out["part_alpha"].shape == (2, 32, cfg.height, cfg.width)

    output = tmp_path / "shader_rgb.onnx"
    export_onnx(model, output, batch_size=1, opset=17, check=True)
    assert output.exists() and output.stat().st_size > 0


def test_hitem3d_config_load():
    config = yaml.safe_load(HITEM3D_CONFIG.read_text(encoding="utf-8"))
    assert config["run_name"] == "neural_shader_mingyue_hitem3d"
    assert config["data"]["root"] == "data/b8/mingyue_hitem3d"
    assert config["data"]["style_code"] == "data/b8/mingyue_hitem3d/style_code.npy"
    assert config["model"]["base_rgb"] is True
    assert config["model"]["landmark_dim"] == 26
    assert config["data"]["resolution"] == 512
    assert config["data"]["batch_size"] == 2
    assert config["train"]["max_steps"] == 500

    model_cfg = {key: value for key, value in config["model"].items() if key != "init_from"}
    model = NeuralShader(ShaderModelConfig.from_config(model_cfg))
    assert model.config.base_rgb is True
    assert model.base_stem.weight.shape[1] == 27
    assert model.estimate_macs((512, 512)) <= 1.0e9


def test_hitem3d_check_data_missing_root(capsys):
    code = main(["--config", str(HITEM3D_CONFIG), "--check-data"])
    output = capsys.readouterr().out
    assert code == 2
    assert "MISSING dataset root" in output
    assert "DATA CHECK: FAILED" in output


@pytest.mark.skipif(
    not MINGYUE_ROOT.is_dir(),
    reason="data/b8/mingyue dataset is not assembled",
)
def test_check_data_requires_base_rgb_when_configured(tmp_path: Path, capsys):
    """A base_rgb=true config must fail on a dataset whose control.npz lacks rgb."""
    config = yaml.safe_load(MINGYUE_CONFIG.read_text(encoding="utf-8"))
    config["model"]["base_rgb"] = True
    config_path = tmp_path / "hitem3d_missing_rgb.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    code = main(["--config", str(config_path), "--check-data"])
    output = capsys.readouterr().out
    if code == 0 and "base_rgb: present" in output:
        pytest.skip("mingyue control.npz now contains rgb; missing-rgb case no longer applies")
    assert code == 2
    assert "base_rgb=MISSING" in output
    assert "model.base_rgb=true" in output
    assert "DATA CHECK: FAILED" in output


# ---------------------------------------------------------------------------
# Architecture constraints
# ---------------------------------------------------------------------------


def test_no_batchnorm_attention_and_only_1x1_3x3():
    model = NeuralShader(tiny_config())
    forbidden = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.MultiheadAttention)
    for name, module in model.named_modules():
        assert not isinstance(module, forbidden), f"forbidden module {name}: {type(module)}"
        if isinstance(module, nn.Conv2d):
            assert module.kernel_size in ((1, 1), (3, 3)), f"{name}: {module.kernel_size}"
            assert module.groups == 1, f"{name}: grouped conv is not part of the contract"


def test_parameter_and_mac_budget_at_512():
    model = NeuralShader(ShaderModelConfig())
    detail = model.count_parameters(detail=True)
    assert detail["backbone"] <= 2_000_000
    assert detail["adapter"] <= 500_000
    assert detail["total"] <= 2_500_000
    macs = model.estimate_macs((512, 512), detail=True)
    assert 0.0 < macs["total"] <= 1.0e9
    assert model.estimate_macs((512, 512), part_alpha_scale=0.25) < macs["total"]
    # Fixed 32x16 part embedding and K=4 LDI are part of the contract.
    assert model.part_embedding.weight.shape == (32, 16)
    assert model.config.residual_layers == 4


# ---------------------------------------------------------------------------
# Conditioning and gradients
# ---------------------------------------------------------------------------


def test_style_and_motion_conditioning_change_output():
    cfg = tiny_config()
    model = NeuralShader(cfg).eval()
    batch = _batch(cfg)
    with torch.no_grad():
        base = _forward(model, batch)
        style2 = batch["style_code"].clone()
        style2[:, :6] = -style2[:, :6] + 0.1
        styled = _forward(model, {**batch, "style_code": style2})
        motion2 = batch["motion"].clone()
        motion2[:, :7] = motion2[:, :7] * 0.0 + 0.5
        motioned = _forward(model, {**batch, "motion": motion2})
    assert (styled["rgb"] - base["rgb"]).abs().max() > 1e-5
    assert (motioned["rgb"] - base["rgb"]).abs().max() > 1e-6


def test_part_and_residual_inputs_change_output():
    cfg = tiny_config()
    model = NeuralShader(cfg).eval()
    batch = _batch(cfg)
    with torch.no_grad():
        base = _forward(model, batch)
        base2 = {key: value.clone() for key, value in batch["base"].items()}
        base2["part"] = torch.where(
            batch["base"]["part"] > 0,
            torch.full_like(batch["base"]["part"], 6),
            batch["base"]["part"],
        )
        reclaimed = _forward(model, {**batch, "base": base2})
        residual2 = {key: value.clone() for key, value in batch["residual"].items()}
        residual2["alpha"] = torch.zeros_like(residual2["alpha"])
        deresidual = _forward(model, {**batch, "residual": residual2})
    assert (reclaimed["rgb"] - base["rgb"]).abs().max() > 1e-6
    assert (deresidual["rgb"] - base["rgb"]).abs().max() > 1e-6


def test_gradients_finite_and_reach_modules():
    cfg = tiny_config()
    model = NeuralShader(cfg).train()
    batch = _batch(cfg)
    out = _forward(model, batch)
    loss = out["rgb"].mean() + out["alpha"].mean() + out["part_alpha"].mean()
    loss.backward()

    params = list(model.named_parameters())
    finite = 0
    for name, parameter in params:
        if parameter.grad is None:
            continue
        assert torch.isfinite(parameter.grad).all(), f"non-finite grad: {name}"
        finite += 1
    assert finite >= int(0.85 * len(params))
    for name in (
        "base_stem.weight",
        "decoder1.weight",
        "part_head.weight",
        "adapter.texture",
        "cond_encoder.style_mlp.0.weight",
    ):
        grad = dict(params)[name].grad
        assert grad is not None and float(grad.abs().sum()) > 0.0, f"no gradient: {name}"


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------


def test_masked_loss_and_bce_behaviour():
    pred = torch.zeros(1, 3, 8, 8)
    target = torch.ones(1, 3, 8, 8)
    weight = torch.zeros(1, 1, 8, 8)
    mse, l1 = masked_rgb_loss(pred, target, weight)
    assert float(mse) == 0.0 and float(l1) == 0.0

    alpha = torch.full((1, 1, 8, 8), 0.25)
    mask = torch.zeros_like(alpha)
    assert float(alpha_bce(alpha, mask)) > 0.0

    part_alpha = torch.zeros(1, 32, 8, 8)
    part_masks = torch.zeros(1, 32, 8, 8)
    part_masks[:, 0] = 1.0
    part_alpha[:, 0] = 1.0
    assert float(part_alpha_bce(part_alpha, part_masks)) < 1e-3


def test_temporal_consistency_and_loss_terms():
    cfg = tiny_config()
    model = NeuralShader(cfg).eval()
    batch = _batch(cfg)
    with torch.no_grad():
        out = _forward(model, batch)
        out_next = _forward(model, batch["next"])
        same = temporal_consistency(out, out)
        diff = temporal_consistency(out, out_next)
    assert float(same) == 0.0
    assert float(diff) >= 0.0

    weights = ShaderLossWeights(
        mse=1.0,
        l1=0.5,
        alpha_bce=0.2,
        part_bce=0.2,
        perceptual=0.0,
        temporal=0.02,
    )
    criterion = ShaderLoss(weights)
    loss, parts = criterion(out, batch["target"], out_next=out_next)
    assert torch.isfinite(loss)
    for key in ("mse", "l1", "alpha_bce", "part_bce", "perceptual", "temporal", "loss"):
        assert key in parts
        assert math.isfinite(float(parts[key]))
    assert float(parts["perceptual"]) == 0.0


def test_vgg_perceptual_random_weights_smoke():
    vgg = VGGPerceptual(weights="none", size=32)
    pred = torch.rand(1, 3, 32, 32, requires_grad=True)
    target = torch.rand(1, 3, 32, 32)
    loss = vgg(pred, target)
    assert torch.isfinite(loss) and float(loss) >= 0.0
    loss.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()


# ---------------------------------------------------------------------------
# ONNX
# ---------------------------------------------------------------------------


def test_onnx_export_and_parity(tmp_path: Path):
    cfg = tiny_config(resolution=32)
    model = NeuralShader(cfg).eval()
    output = tmp_path / "shader.onnx"
    export_onnx(model, output, batch_size=1, opset=17, check=True)
    assert output.exists() and output.stat().st_size > 0

    # Runtime LOD option: part_alpha at 1/4 resolution must also export/parity.
    quarter = NeuralShader(tiny_config(resolution=32, part_alpha_scale=0.25)).eval()
    quarter_path = tmp_path / "shader_part_quarter.onnx"
    export_onnx(quarter, quarter_path, batch_size=1, opset=17, check=True)
    assert quarter_path.exists() and quarter_path.stat().st_size > 0


def test_base_family_dataset_wrapper(monkeypatch):
    class FakeBaseFamily:
        index = [(0, 0), (0, 1), (1, 0)]
        has_control = True
        has_residual = True
        has_part_masks = True

        def __init__(self, *args, **kwargs):
            pass

        def __len__(self):
            return 3

        def __getitem__(self, index):
            mask = torch.ones(1, 8, 8)
            part_masks = torch.zeros(32, 8, 8)
            part_masks[2] = 1.0
            return {
                "image": torch.rand(3, 8, 8),
                "mask": mask,
                "control7": torch.full((7,), float(index)),
                "base": {"depth": torch.zeros(1, 8, 8)},
                "residual": {"depth": torch.zeros(4, 1, 8, 8)},
                "part_masks": part_masks,
            }

    monkeypatch.setattr("nru.data.base_family_dataset.BaseFamilyDataset", FakeBaseFamily)
    dataset = BaseFamilyShaderDataset("unused", resolution=8, style_dim=16)
    item = dataset[0]
    assert item["target"]["rgb"].shape == (3, 8, 8)
    assert item["target"]["part"].shape == (1, 8, 8)
    assert int(item["target"]["part"].max()) == 2
    assert item["base"]["rgb"].shape == (3, 8, 8)
    assert torch.count_nonzero(item["base"]["rgb"]) == 0
    assert dataset.has_base_rgb is False
    assert item["motion"].shape == (18,)
    assert torch.allclose(item["motion"][:7], torch.zeros(7))
    assert torch.allclose(item["next"]["control7"], torch.ones(7))
    # The third sample starts another clip, so its temporal pair is itself.
    assert torch.allclose(dataset[2]["next"]["control7"], torch.full((7,), 2.0))
    with pytest.raises(FileNotFoundError, match="base_rgb"):
        BaseFamilyShaderDataset(
            "unused", resolution=8, style_dim=16, require_base_rgb=True
        )


# ---------------------------------------------------------------------------
# End-to-end smoke training
# ---------------------------------------------------------------------------


def test_smoke_training_decreases_loss(tmp_path: Path):
    config = {
        "run_name": "pytest_shader_smoke",
        "seed": 5,
        "device": "cpu",
        "determinism": False,
        "data": {
            "kind": "dummy",
            "resolution": 32,
            "batch_size": 4,
            "num_workers": 0,
            "num_clips": 2,
            "frames_per_clip": 16,
            "limit": 16,
            "val_limit": 8,
        },
        "model": dict(TINY_CFG),
        "loss": {
            "mse": 1.0,
            "l1": 0.5,
            "alpha_bce": 0.2,
            "part_bce": 0.2,
            "perceptual": 0.0,
            "temporal": 0.01,
            "perceptual_size": 32,
        },
        "train": {
            "max_steps": 30,
            "lr": 2e-3,
            "warmup_steps": 5,
            "log_every": 5,
            "eval_every": 15,
            "save_every": 15,
            "grad_clip": 1.0,
            "check_finite_grads": True,
        },
        "eval": {"batch_size": 4, "num_workers": 0, "max_batches": 2},
    }
    metrics = run_training(config, run_dir=tmp_path / "run", progress=False)
    smoke = metrics["smoke"]
    assert smoke["decreased"] is True
    assert smoke["nonfinite_grads"] == 0
    assert smoke["last_window_loss"] < smoke["first_window_loss"]
    assert (tmp_path / "run" / "metrics.json").exists()
    assert (tmp_path / "run" / "last.pth").exists()
    assert (tmp_path / "run" / "best.pth").exists()
    assert metrics["parameters"]["total"] > 0


@pytest.mark.skipif(
    not MINGYUE_ROOT.is_dir(),
    reason="data/b8/mingyue dataset is not assembled",
)
def test_check_data_missing_residual_exit_code(capsys):
    """A dataset copy without residual.npz must exit 2 with a clear list."""
    (REPO_ROOT / "tmp").mkdir(exist_ok=True)
    temp_root = Path(
        tempfile.mkdtemp(prefix="shader_missing_residual_", dir=REPO_ROOT / "tmp")
    )
    try:
        _clone_dataset_without_residual(temp_root)
        config = yaml.safe_load(MINGYUE_CONFIG.read_text(encoding="utf-8"))
        config["data"]["root"] = str(temp_root)
        config["data"]["style_code"] = str(temp_root / "style_code.npy")
        config_path = temp_root / "config.yaml"
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

        code = main(["--config", str(config_path), "--check-data"])
        output = capsys.readouterr().out
        assert code == 2, f"--check-data must exit 2 on missing LDI, got {code}"
        assert "MISSING residual LDI" in output
        assert "residual.npz" in output
        assert "DATA CHECK: FAILED" in output
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


@pytest.mark.skipif(
    not _mingyue_ready(),
    reason="real mingyue residual.npz is missing or currently being rewritten",
)
def test_check_data_complete_data_exit_code():
    """The module CLI must exit 0 only for the complete, trainable dataset."""
    if not _mingyue_ready():
        pytest.skip("real mingyue residual.npz is missing or currently being rewritten")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "nru.train_shader",
            "--config",
            str(MINGYUE_CONFIG),
            "--check-data",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode != 0:
        # A file can be replaced between the stability probe and the CLI run.
        # Only treat an invalid/rewritten zip as transient; schema errors with
        # a stable dataset still fail below.
        if (
            result.returncode == 2
            and "unreadable residual zip" in result.stdout
            and not _mingyue_ready()
        ):
            pytest.skip("residual.npz was rewritten during --check-data")
        assert result.returncode == 0, (
            f"--check-data exit {result.returncode} != 0\n"
            f"stdout tail:\n{result.stdout[-1600:]}\n"
            f"stderr tail:\n{result.stderr[-1200:]}"
        )
    assert "DATA CHECK: PASS" in result.stdout


@pytest.mark.skipif(
    not _mingyue_ready(),
    reason="real mingyue residual.npz is missing or currently being rewritten",
)
def test_mingyue_real_data_smoke(tmp_path: Path):
    """1-2 steps on the real mingyue dataset once residual.npz exists."""
    if not _mingyue_ready():
        pytest.skip("residual.npz changed or disappeared before the smoke")
    config = yaml.safe_load(MINGYUE_CONFIG.read_text(encoding="utf-8"))
    config["run_name"] = "pytest_mingyue_real"
    config["data"]["batch_size"] = 1
    config["data"]["limit"] = 2
    config["data"]["num_workers"] = 0
    config["train"].update(
        max_steps=2,
        warmup_steps=1,
        log_every=1,
        eval_every=2,
        save_every=2,
        grad_clip=1.0,
        check_finite_grads=True,
    )
    config["loss"]["perceptual"] = 0.0
    config["loss"]["temporal"] = 0.0
    config["eval"]["max_batches"] = 1
    try:
        metrics = run_training(config, run_dir=tmp_path / "mingyue", progress=False)
    except (zipfile.BadZipFile, EOFError) as exc:
        # Only guard a concurrent rewrite; schema/shape errors still fail.
        pytest.skip(f"residual.npz was rewritten during the smoke: {exc}")
    except ValueError as exc:
        if "unreadable residual zip" in str(exc):
            pytest.skip(f"residual.npz was rewritten during the smoke: {exc}")
        raise
    assert metrics["global_step"] == 2
    assert metrics["smoke"]["nonfinite_grads"] == 0
    assert metrics["parameters"]["total"] > 0

