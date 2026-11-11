"""Loss contract tests (model-v0.md section 4)."""

from __future__ import annotations

import pytest
import torch

from nru.losses import LossWeights, reconstruction_loss


def test_loss_weights_and_skip_bce_without_mask():
    torch.manual_seed(0)
    pred = torch.rand(2, 3, 8, 8)
    target = torch.rand(2, 3, 8, 8)
    alpha = torch.rand(2, 1, 8, 8)
    mask = torch.rand(2, 1, 8, 8)

    loss, parts = reconstruction_loss(
        pred,
        target,
        alpha=alpha,
        mask=mask,
        has_mask=torch.tensor([False, False]),
    )
    expected = 1.0 * torch.nn.functional.mse_loss(pred, target) + 0.5 * torch.nn.functional.l1_loss(
        pred, target
    )
    assert torch.allclose(loss, expected, atol=1e-6)
    assert parts["bce"] == 0.0


def test_bce_only_on_samples_with_masks():
    pred = torch.rand(3, 3, 8, 8)
    target = torch.rand(3, 3, 8, 8)
    alpha = torch.rand(3, 1, 8, 8)
    mask = torch.rand(3, 1, 8, 8)
    loss, parts = reconstruction_loss(
        pred, target, alpha=alpha, mask=mask, has_mask=torch.tensor([True, False, True])
    )
    assert parts["bce"] > 0.0
    base = 1.0 * torch.nn.functional.mse_loss(pred, target) + 0.5 * torch.nn.functional.l1_loss(
        pred, target
    )
    assert loss > base


def test_bce_weight_effect():
    pred = torch.zeros(1, 3, 4, 4)
    target = torch.zeros(1, 3, 4, 4)
    alpha = torch.zeros(1, 1, 4, 4) + 0.25
    mask = torch.ones(1, 1, 4, 4)
    loss0, _ = reconstruction_loss(
        pred, target, alpha=alpha, mask=mask, weights=LossWeights(bce=0.0)
    )
    loss1, parts = reconstruction_loss(
        pred, target, alpha=alpha, mask=mask, weights=LossWeights(bce=1.0)
    )
    assert parts["bce"] > 0.0
    assert loss1 > loss0


def test_composite_term_optional():
    pred = torch.rand(1, 3, 8, 8)
    target = torch.rand(1, 3, 8, 8)
    alpha = torch.rand(1, 1, 8, 8)
    mask = torch.rand(1, 1, 8, 8)
    char = torch.rand(1, 3, 8, 8)
    _, off = reconstruction_loss(pred, target, alpha=alpha, mask=mask, char_rgb=char)
    _, on = reconstruction_loss(
        pred,
        target,
        alpha=alpha,
        mask=mask,
        char_rgb=char,
        weights=LossWeights(composite=0.05),
    )
    assert off["composite"] == 0.0
    assert on["composite"] > 0.0


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        reconstruction_loss(torch.zeros(1, 3, 4, 4), torch.zeros(1, 3, 5, 5))
