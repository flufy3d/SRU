"""Conditional neural shader (Base Family v2), phase 1.

Public surface used by training, tests and the runtime export:

* :class:`~nru.shader.model.NeuralShader` — the shared shader + adapter;
* :class:`~nru.shader.model.ShaderModelConfig` — validated YAML config;
* losses in :mod:`nru.shader.losses`;
* synthetic/real data adapters in :mod:`nru.shader.data`;
* ONNX export in :mod:`nru.shader.onnx`.
"""

from .data import (
    BaseFamilyShaderDataset,
    DummyShaderDataset,
    NpzShaderDataset,
    collate_shader_batch,
    control7_to_motion,
    make_dummy_sample,
    normalise_base_rgb,
    stack_residual_layers,
)
from .losses import (
    ShaderLoss,
    ShaderLossWeights,
    VGGPerceptual,
    alpha_bce,
    build_part_weight_table,
    masked_rgb_loss,
    part_alpha_bce,
    temporal_consistency,
)
from .model import (
    SHADER_VERSION,
    AppearanceAdapter,
    ConditionEncoder,
    NeuralShader,
    ShaderModelConfig,
    count_parameters,
    estimate_macs,
)

__all__ = [
    "AppearanceAdapter",
    "BaseFamilyShaderDataset",
    "ConditionEncoder",
    "DummyShaderDataset",
    "NeuralShader",
    "NpzShaderDataset",
    "SHADER_VERSION",
    "ShaderLoss",
    "ShaderLossWeights",
    "ShaderModelConfig",
    "VGGPerceptual",
    "alpha_bce",
    "build_part_weight_table",
    "collate_shader_batch",
    "control7_to_motion",
    "count_parameters",
    "estimate_macs",
    "make_dummy_sample",
    "masked_rgb_loss",
    "normalise_base_rgb",
    "part_alpha_bce",
    "stack_residual_layers",
    "temporal_consistency",
]
