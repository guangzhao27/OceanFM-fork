import torch
from src.models.oasis import Batch
from src.data.vertical_packing import get_variable_family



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

def mse_ignore_nan(pred: torch.Tensor, tgt: torch.Tensor, dim=None, valid_mask: torch.Tensor | None = None):
    # mask valid target values
    mask = torch.isfinite(tgt)
    if valid_mask is not None:
        if valid_mask.shape != tgt.shape:
            raise ValueError(
                f"valid_mask shape {tuple(valid_mask.shape)} must match target shape {tuple(tgt.shape)}"
            )
        mask = mask & valid_mask
    
    if torch.any(~torch.isfinite(pred[mask])):
        #number of pred is NaN or Inf
        raise ValueError("pred contains NaNs or Infs where tgt is valid.")
    # avoid NaNs from pred (optional but safer)
    
    pred_masked = pred.masked_fill(~mask, 0.0)
    tgt_masked = tgt.masked_fill(~mask, 0.0)

    diff2 = (pred_masked - tgt_masked).pow(2)
    
    # diff2 = (pred - tgt) ** 2
    # diff2 = diff2.masked_fill(~mask, 0.0)
    denom = mask.sum(dim=dim).clamp_min(1)
    return diff2.sum(dim=dim) / denom

def _surface_domain(var_name: str) -> str:
    if var_name in {"tos", "zos"}:
        return "ocean"
    if var_name in {"mrsos"}:
        return "land"
    if var_name in {"tas", "pr"}:
        return "atmosphere"
    return "surface"


def _resolve_weight(loss_weights, section: str, var_name: str) -> float:
    if not loss_weights:
        return 1.0
    sec = loss_weights.get(section, {}) if isinstance(loss_weights, dict) else {}
    if isinstance(sec, dict) and var_name in sec:
        return float(sec[var_name])
    return 1.0


def next_step_loss(
    pred: Batch,
    tgt: Batch,
    exclude_vars=None,
    loss_weights: dict | None = None,
    return_breakdown: bool = False,
):
    """
    pred/tgt follow Aurora's output format:
      - surf: (B, 1, H, W)
      - atmos: (B, 1, C, H, W)
    
    Args:
        exclude_vars: list of variable names to exclude from loss calculation
    """
    if exclude_vars is None:
        exclude_vars = []
    
    total_weighted = None
    active_weight_sum = 0.0
    breakdown: dict[str, float] = {}
    domain_weighted_sum: dict[str, torch.Tensor] = {}
    domain_weight_sum: dict[str, float] = {}

    # Surface variables: score only variables present in target dict.
    for name, t in tgt.surf_vars.items():
        if name in exclude_vars:
            continue
        if name not in pred.surf_vars:
            continue
        p = pred.surf_vars[name]
        valid_mask = None
        tgt_surf_masks = getattr(tgt, "surf_masks", None)
        if tgt_surf_masks is not None and name in tgt_surf_masks:
            valid_mask = tgt_surf_masks[name]
        # average over spatial dims (H,W)
        l = mse_ignore_nan(p, t, dim=(-2, -1), valid_mask=valid_mask).mean()
        w = _resolve_weight(loss_weights, "surface", name)
        if w <= 0:
            continue
        lw = l * w
        total_weighted = lw if total_weighted is None else (total_weighted + lw)
        active_weight_sum += w
        breakdown[f"loss/{name}"] = float(l.detach().item())
        domain = _surface_domain(name)
        domain_weighted_sum[domain] = lw if domain not in domain_weighted_sum else (domain_weighted_sum[domain] + lw)
        domain_weight_sum[domain] = domain_weight_sum.get(domain, 0.0) + w
        domain_weighted_sum["surface"] = lw if "surface" not in domain_weighted_sum else (domain_weighted_sum["surface"] + lw)
        domain_weight_sum["surface"] = domain_weight_sum.get("surface", 0.0) + w

    # Atmospheric variables (avg over levels AND space): target-driven keys only.
    for name, t in tgt.atmos_vars.items():
        if name in exclude_vars:
            continue
        if name not in pred.atmos_vars:
            continue
        p = pred.atmos_vars[name]
        valid_mask = None
        tgt_masks = getattr(tgt, "atmos_masks", None)
        if tgt_masks is not None and name in tgt_masks:
            valid_mask = tgt_masks[name]
        l = mse_ignore_nan(p, t, dim=(-3, -2, -1), valid_mask=valid_mask).mean()
        w = _resolve_weight(loss_weights, "atmos", name)
        if w <= 0:
            continue
        lw = l * w
        total_weighted = lw if total_weighted is None else (total_weighted + lw)
        active_weight_sum += w
        breakdown[f"loss/{name}"] = float(l.detach().item())
        domain = get_variable_family(name)
        domain_weighted_sum[domain] = lw if domain not in domain_weighted_sum else (domain_weighted_sum[domain] + lw)
        domain_weight_sum[domain] = domain_weight_sum.get(domain, 0.0) + w

    if total_weighted is None:
        ref = None
        if pred.surf_vars:
            ref = next(iter(pred.surf_vars.values()))
        elif pred.atmos_vars:
            ref = next(iter(pred.atmos_vars.values()))
        if ref is None:
            total = torch.tensor(0.0)
        else:
            total = torch.tensor(0.0, device=ref.device)
    else:
        total = total_weighted / max(active_weight_sum, 1e-12)

    for domain, dsum in domain_weighted_sum.items():
        denom = max(domain_weight_sum.get(domain, 0.0), 1e-12)
        breakdown[f"loss/{domain}"] = float((dsum / denom).detach().item())
    breakdown["loss/total"] = float(total.detach().item())

    if return_breakdown:
        return total, breakdown
    return total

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
    for name, t in tgt.surf_vars.items():
        if name in exclude_vars:
            continue
        if name not in pred.surf_vars:
            continue
        p = pred.surf_vars[name]
        # MAE calculation remains the same
        mae = mae_ignore_nan(p, t, dim=(-2, -1)).mean()
        # Relative RMSE: first calculate relative MSE, then take sqrt
        r_mse = torch.sqrt(rel_mse_ignore_nan(p, t, dim=(-2, -1)).mean())
        metrics[f'surf_mae_{name}'] = mae.item()
        metrics[f'surf_rel_rmse_{name}'] = r_mse.item()

    # Atmospheric variables (avg over levels AND space)
    for name, t in tgt.atmos_vars.items():
        if name in exclude_vars:
            continue
        if name not in pred.atmos_vars:
            continue
        p = pred.atmos_vars[name]
        # MAE calculation remains the same
        mae = mae_ignore_nan(p, t, dim=(-3, -2, -1)).mean()
        # Relative RMSE: first calculate relative MSE, then take sqrt
        r_mse = torch.sqrt(rel_mse_ignore_nan(p, t, dim=(-3, -2, -1)).mean())
        metrics[f'atmos_mae_{name}'] = mae.item()
        metrics[f'atmos_rel_rmse_{name}'] = r_mse.item()

    return metrics