"""Layout tests for the INT8 comparison grid."""

from __future__ import annotations

import numpy as np

from nru.evaluate_int import _compare_grid


def _image(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random((3, 8, 8), dtype=np.float32)


def test_compare_grid_single_float_is_unchanged():
    grid = _compare_grid(_image(0), _image(1), _image(2), "clip f0")
    assert grid.size == (8 * 4, 8 + 18)


def test_compare_grid_accepts_multiple_floats():
    grid = _compare_grid(
        _image(0),
        [_image(1), _image(2)],
        _image(3),
        "clip f0",
        float_labels=["baseline", "candidate"],
    )
    # target | float A | float B | int8 | |int8-A| | |int8-B|
    assert grid.size == (8 * 6, 8 + 18)
