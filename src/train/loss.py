import torch
from src.models.oasis import Batch



def mae_ignore_nan(pred: torch.Tensor, tgt: torch.Tensor, dim=None):
    # Mask based on tgt only
    mask = torch.isfinite(tgt)

    # Validation: pred must be finite wherever tgt is valid
    if torch.any(~torch.isfinite(pred[mask])):
        raise ValueError("pred contains NaNs or Infs where tgt is valid.")

    denom = mask.sum(dim=dim).clamp_min(1)

    # compute |pred - tgt| but ignore masked-out regions
    diff = torch.abs(pred - tgt).masked_fill(~mask, 0.0)

    return diff.sum(dim=dim) / denom

def mse_ignore_nan(pred: torch.Tensor, tgt: torch.Tensor, dim=None):
    # mask valid target values
    mask = torch.isfinite(tgt)
    
    if torch.any(~torch.isfinite(pred[mask])):
        #number of pred is NaN or Inf
        raise ValueError("pred contains NaNs or Infs where tgt is valid.")
    # avoid NaNs from pred (optional but safer)
    
    pred_masked = pred.masked_fill(~mask, 0.0)
    tgt_masked = tgt.masked_fill(~mask, 0.0)

    diff2 = (pred_masked - tgt_masked).pow(2)
    
    # diff2 = (pred - tgt) ** 2
    # diff2 = diff2.masked_fill(~mask, 0.0)
    denom = mask.sum(dim=dim)
    assert denom[0].item() > 0
    # denom = mask.sum(dim=dim).clamp_min(1)
    return diff2.sum(dim=dim) / denom

def _crop_to_pred(t: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Align the target's trailing spatial dims to the prediction.

    The model's Batch.crop drops the last latitude row when H % patch == 1
    (e.g. 2041 -> 2040 at patch 40), so the prediction is one lat row shorter
    than the raw target. Crop the target the same way (keep the first H rows =
    drop the southernmost row the model cannot produce) so masks/tensors align.
    """
    if t.shape[-2:] == p.shape[-2:]:
        return t
    return t[..., : p.shape[-2], : p.shape[-1]]


def next_step_loss(pred: Batch, tgt: Batch, exclude_vars=None) -> torch.Tensor:
    """
    pred/tgt follow Aurora's output format:
      - surf: (B, 1, H, W)
      - atmos: (B, 1, C, H, W)

    Args:
        exclude_vars: list of variable names to exclude from loss calculation
    """
    if exclude_vars is None:
        exclude_vars = []

    # Start at zero. (Works for 2D-only / 3D-only batches where one of the dicts is empty.)
    loss = 0.0

    # Surface variables
    for name, p in pred.surf_vars.items():
        if name in exclude_vars:
            continue
        t = _crop_to_pred(tgt.surf_vars[name], p)
        # average over spatial dims (H,W)
        l = mse_ignore_nan(p, t, dim=(-2, -1)).mean()
        loss = loss + l

    # Atmospheric variables (avg over levels AND space)
    for name, p in pred.atmos_vars.items():
        if name in exclude_vars:
            continue
        t = _crop_to_pred(tgt.atmos_vars[name], p)
        l = mse_ignore_nan(p, t, dim=(-3, -2, -1)).mean()
        loss = loss + l

    return loss

# relative mse loss as a metric
def rel_mse_ignore_nan(pred: torch.Tensor, tgt: torch.Tensor, dim=None):
    # Mask only based on target
    mask = torch.isfinite(tgt)

    # If pred has NaNs inside valid positions → this is an error
    if torch.any(~torch.isfinite(pred[mask])):
        raise ValueError("pred contains NaNs or Infs where tgt is valid.")

    # Denominator = count of valid entries
    denom = mask.sum(dim=dim)
    if torch.any(denom == 0):
        raise ValueError("No valid (finite) target entries found.")

    # MSE ignoring invalid target positions
    diff2 = (pred - tgt).pow(2).masked_fill(~mask, 0.0)
    mse = diff2.sum(dim=dim) / denom

    # Mean squared target (ignoring invalid)
    tgt2 = tgt.pow(2).masked_fill(~mask, 0.0)
    mean_sq_tgt = tgt2.sum(dim=dim) / denom

    # Avoid divide by zero
    return mse / mean_sq_tgt.clamp_min(1e-6)

def next_step_metrics(pred: Batch, tgt: Batch, exclude_vars=None) -> dict:
    """
    Calculate metrics for prediction vs target.
    
    Args:
        exclude_vars: list of variable names to exclude from metrics calculation
    """
    if exclude_vars is None:
        exclude_vars = []
    
    metrics = {}
    # Surface variables
    for name, p in pred.surf_vars.items():
        if name in exclude_vars:
            continue
        t = _crop_to_pred(tgt.surf_vars[name], p)
        # MAE calculation remains the same
        mae = mae_ignore_nan(p, t, dim=(-2, -1)).mean()
        # Relative RMSE: first calculate relative MSE, then take sqrt
        r_mse = torch.sqrt(rel_mse_ignore_nan(p, t, dim=(-2, -1)).mean())
        metrics[f'surf_mae_{name}'] = mae.item()
        metrics[f'surf_rel_rmse_{name}'] = r_mse.item()

    # Atmospheric variables (avg over levels AND space)
    for name, p in pred.atmos_vars.items():
        if name in exclude_vars:
            continue
        t = _crop_to_pred(tgt.atmos_vars[name], p)
        # MAE calculation remains the same
        mae = mae_ignore_nan(p, t, dim=(-3, -2, -1)).mean()
        # Relative RMSE: first calculate relative MSE, then take sqrt
        r_mse = torch.sqrt(rel_mse_ignore_nan(p, t, dim=(-3, -2, -1)).mean())
        metrics[f'atmos_mae_{name}'] = mae.item()
        metrics[f'atmos_rel_rmse_{name}'] = r_mse.item()

    return metrics