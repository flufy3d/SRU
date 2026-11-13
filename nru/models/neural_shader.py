"""Conditional neural shader for Base Family v2.

Implementation lives in :mod:`nru.shader.model` so the shader package owns its
blocks/losses/data; this module is the stable ``nru.models`` import path used
by checkpoints, deployment scripts and the main agent.

    from nru.models.neural_shader import NeuralShader, ShaderModelConfig
"""

from __future__ import annotations

from ..shader.model import (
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
    "ConditionEncoder",
    "NeuralShader",
    "SHADER_VERSION",
    "ShaderModelConfig",
    "count_parameters",
    "estimate_macs",
]
