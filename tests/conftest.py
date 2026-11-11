"""Shared pytest configuration for the NRU test suite."""

from __future__ import annotations

import os

# Must be set before the first CUDA/cuBLAS call (see model-v0.md section 8).
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import pytest
import torch


@pytest.fixture(scope="session")
def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture()
def tiny_model_config() -> dict:
    return {
        "input_dim": 36,
        "z_dim": 16,
        "warp_grid": 8,
        "warp_scale": 0.15,
        "channels": 8,
        "char_table": [16, 16],
        "scene_table": [24, 24],
        "frame_hidden": 16,
        "pixel_hidden": 16,
        "resolution": 32,
    }
