"""Unit tests for the NaN-aware loss/metric math in src/train/loss.py.

These are the scientifically load-bearing functions: loss and metrics must
ignore invalid (NaN) target cells (land/masked ocean) and must hard-fail if the
model emits NaN/Inf where the target is valid. Pure-tensor, no GPU, no data.
"""
import math

import pytest
import torch

from src.train.loss import (
    mae_ignore_nan,
    mse_ignore_nan,
    rel_mse_ignore_nan,
    next_step_loss,
    next_step_metrics,
)


class FakeBatch:
    """Duck-typed stand-in for aurora.Batch (only needs the var dicts)."""

    def __init__(self, surf_vars=None, atmos_vars=None):
        self.surf_vars = surf_vars or {}
        self.atmos_vars = atmos_vars or {}


# ---------------------------------------------------------------- mse_ignore_nan
def test_mse_ignore_nan_matches_manual_mean():
    pred = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])  # (B=1, H=2, W=2)
    tgt = torch.tensor([[[1.0, 2.0], [3.0, 5.0]]])
    # only (1,1) differs by 1 -> sq error 1 over 4 cells
    out = mse_ignore_nan(pred, tgt, dim=(-2, -1))
    assert out.shape == (1,)
    assert out.item() == pytest.approx(0.25)


def test_mse_ignore_nan_skips_nan_targets():
    pred = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    tgt = torch.tensor([[[1.0, 2.0], [math.nan, 5.0]]])  # one cell masked out
    # valid cells: 3 of 4; only (1,1) contributes sq error 1 -> 1/3
    out = mse_ignore_nan(pred, tgt, dim=(-2, -1))
    assert out.item() == pytest.approx(1.0 / 3.0)


def test_mse_ignore_nan_raises_on_pred_nan_at_valid_target():
    pred = torch.tensor([[[1.0, math.nan], [3.0, 4.0]]])
    tgt = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])  # (0,1) is valid but pred is NaN
    with pytest.raises(ValueError):
        mse_ignore_nan(pred, tgt, dim=(-2, -1))


# ---------------------------------------------------------------- mae_ignore_nan
def test_mae_ignore_nan_matches_manual_mean():
    pred = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    tgt = torch.tensor([[[1.0, 4.0], [3.0, 1.0]]])  # abs errs: 0,2,0,3 -> 5/4
    out = mae_ignore_nan(pred, tgt, dim=(-2, -1))
    assert out.item() == pytest.approx(5.0 / 4.0)


def test_mae_ignore_nan_skips_nan_targets():
    pred = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    tgt = torch.tensor([[[1.0, math.nan], [3.0, 1.0]]])  # abs errs over 3 valid: 0,0,3 -> 1
    out = mae_ignore_nan(pred, tgt, dim=(-2, -1))
    assert out.item() == pytest.approx(1.0)


def test_mae_ignore_nan_raises_on_pred_nan_at_valid_target():
    pred = torch.tensor([[[1.0, math.nan], [3.0, 4.0]]])
    tgt = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])  # (0,1) is valid but pred is NaN
    with pytest.raises(ValueError):
        mae_ignore_nan(pred, tgt, dim=(-2, -1))


# ------------------------------------------------------------ rel_mse_ignore_nan
def test_rel_mse_ignore_nan_basic():
    pred = torch.full((1, 2, 2), 2.0)
    tgt = torch.full((1, 2, 2), 1.0)
    # mse = 1, mean_sq_tgt = 1 -> relative mse = 1
    out = rel_mse_ignore_nan(pred, tgt, dim=(-2, -1))
    assert out.item() == pytest.approx(1.0)


def test_rel_mse_ignore_nan_raises_on_pred_nan_at_valid_target():
    pred = torch.tensor([[[1.0, math.nan], [3.0, 4.0]]])
    tgt = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])  # (0,1) is valid but pred is NaN
    with pytest.raises(ValueError):
        rel_mse_ignore_nan(pred, tgt, dim=(-2, -1))


def test_rel_mse_ignore_nan_raises_when_no_valid_entries():
    pred = torch.zeros((1, 2, 2))
    tgt = torch.full((1, 2, 2), math.nan)
    with pytest.raises(ValueError):
        rel_mse_ignore_nan(pred, tgt, dim=(-2, -1))


# ------------------------------------------------------------------ batch-level
def _surf(val, shape=(1, 1, 2, 2)):
    return torch.full(shape, float(val))


def test_next_step_loss_respects_exclude_vars():
    pred = FakeBatch(surf_vars={"a": _surf(2.0), "b": _surf(9.0)})
    tgt = FakeBatch(surf_vars={"a": _surf(1.0), "b": _surf(1.0)})

    full = next_step_loss(pred, tgt)
    only_a = next_step_loss(pred, tgt, exclude_vars=["b"])

    # excluding 'b' must drop its contribution, so the loss strictly decreases
    assert only_a < full
    # and equals the standalone 'a' loss
    expected_a = mse_ignore_nan(pred.surf_vars["a"], tgt.surf_vars["a"], dim=(-2, -1)).mean()
    assert only_a.item() == pytest.approx(expected_a.item())


def test_next_step_metrics_keys_and_exclusion():
    pred = FakeBatch(
        surf_vars={"a": _surf(2.0), "b": _surf(2.0)},
        atmos_vars={"x": torch.full((1, 1, 3, 2, 2), 2.0)},
    )
    tgt = FakeBatch(
        surf_vars={"a": _surf(1.0), "b": _surf(1.0)},
        atmos_vars={"x": torch.full((1, 1, 3, 2, 2), 1.0)},
    )
    metrics = next_step_metrics(pred, tgt, exclude_vars=["b"])

    assert {"surf_mae_a", "surf_rel_rmse_a", "atmos_mae_x", "atmos_rel_rmse_x"} <= set(metrics)
    # excluded var must not appear
    assert "surf_mae_b" not in metrics
    # MAE of constant-offset-by-1 prediction is 1
    assert metrics["surf_mae_a"] == pytest.approx(1.0)
