import math
import os

import torch
from src.models.oasis import Batch



def mae_ignore_nan(pred: torch.Tensor, tgt: torch.Tensor, dim=None):
    # Mask based on tgt only
    mask = torch.isfinite(tgt)

    # Validation: pred must be finite wherever tgt is valid
    if torch.any(~torch.isfinite(pred[mask])):
        raise ValueError("pred contains NaNs or Infs where tgt is valid.")

    denom = mask.sum(dim=dim).clamp_min(1)

    # Mask BOTH operands before subtracting: masking the difference afterwards
    # leaves NaN inside the autograd graph (0 * NaN = NaN in the backward pass).
    diff = torch.abs(pred.masked_fill(~mask, 0.0) - tgt.masked_fill(~mask, 0.0))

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


def layer_thickness(levels, device, dtype) -> torch.Tensor:
    """Layer thickness dz (m) for a set of depth levels, from level midpoints.

    The model only represents the levels it is given, so a slab spans from the
    midpoint above to the midpoint below. Top edge is the surface; the bottom
    edge extrapolates the last half-spacing.
    """
    d = torch.as_tensor(list(levels), device=device, dtype=dtype)
    if d.numel() < 2:
        return torch.ones_like(d)
    mid = (d[1:] + d[:-1]) / 2
    edges = torch.cat([
        torch.zeros(1, device=device, dtype=dtype),
        mid,
        (d[-1] + (d[-1] - d[-2]) / 2).reshape(1),
    ])
    return (edges[1:] - edges[:-1]).clamp_min(0)


def cos_lat_weight(lat, n_lat, device, dtype) -> torch.Tensor:
    """cos(latitude) cell-area weight, sliced to the prediction's lat extent.

    On a regular lat-lon grid a cell's area is proportional to cos(lat); without
    this the loss over-weights the tiny polar cells. Standard practice in
    weather/climate ML.
    """
    w = torch.cos(torch.deg2rad(lat.to(device=device, dtype=dtype))).clamp_min(0.0)
    return w[:n_lat] if w.numel() != n_lat else w


def alpha_depth_weight(levels, sigma_l, alpha: float, device, dtype) -> torch.Tensor:
    """Per-level loss weight ``w_l = [dz_l * sigma_l**2] ** alpha``, mean-normalised.

    `sigma_l` is the per-depth std the TARGET was normalised by. The ``sigma_l**2``
    factor converts the z-space error back to physical units, so at ``alpha=1`` the
    loss is the ocean-volume integral of the squared PHYSICAL error — the quantity
    any depth-integrated diagnostic (AMOC, heat content) is built from.

    Endpoints:
      alpha = 1  volume-integrated physical error. Identical to pooled-sigma
                 normalisation plus plain ``dz`` weighting — per-depth normalisation
                 simply hands the network a better-conditioned representation of the
                 same objective (deep thetao spans z +-1 instead of +-0.06).
      alpha = 0  every level weighted equally, i.e. per-level relative skill. Not a
                 physical quantity, but it stops the objective from being dominated
                 by wherever ``dz * sigma^2`` happens to peak (~156 m).

    Any constant scale inside the bracket cancels in the mean-normalisation, so no
    reference sigma has to be agreed on.
    """
    dz = layer_thickness(levels, device, dtype)
    s = torch.as_tensor(sigma_l, device=device, dtype=dtype).reshape(-1)
    if s.numel() != dz.numel():
        raise ValueError(
            f"sigma_l has {s.numel()} levels but the batch has {dz.numel()}"
        )
    w = (dz * s.pow(2)).clamp_min(1e-30).pow(alpha)
    return w / w.mean().clamp_min(1e-30)


def weighted_mse_ignore_nan(pred, tgt, weight, dim):
    """MSE over `dim` weighted by `weight`, ignoring non-finite target points.

    Returns sum(w * mask * err^2) / sum(w * mask), so `weight` sets each cell's
    share of the loss (e.g. cos(lat) * dz => an ocean-volume average).

    The reduction is left in the input dtype on purpose: casting to fp32 here
    would allocate ~0.9 GB temporaries per 3D variable and buys nothing. bf16
    accumulation was measured over 2e7 elements and torch's blocked reduction
    keeps the sum within 0.5% and the num/den RATIO within 0.01%.

    NB the target is masked BEFORE the subtraction, not after. Computing
    ``(pred - tgt)`` while ``tgt`` still holds NaN and masking the result is
    correct in the forward pass but poisons the BACKWARD one: ``masked_fill``
    contributes a zero gradient at the masked positions, the upstream derivative
    there is ``2*(pred - tgt) = NaN``, and ``0 * NaN = NaN``. The gradient then
    turns every parameter into NaN on the first optimiser step, while the loss
    value printed at that step looks perfectly healthy.
    """
    mask = torch.isfinite(tgt)
    if torch.any(~torch.isfinite(pred[mask])):
        raise ValueError("pred contains NaNs or Infs where tgt is valid.")
    w = mask.to(pred.dtype) * weight
    diff = pred.masked_fill(~mask, 0.0) - tgt.masked_fill(~mask, 0.0)
    num = (w * diff.pow(2)).sum(dim=dim)
    den = w.sum(dim=dim)
    return num / den.clamp_min(1e-12)


def next_step_loss(pred: Batch, tgt: Batch, exclude_vars=None,
                   var_weights=None, volume_weighting: bool = False,
                   depth_weights=None) -> torch.Tensor:
    """
    pred/tgt follow Aurora's output format:
      - surf: (B, 1, H, W)
      - atmos: (B, 1, C, H, W)

    Args:
        exclude_vars: variable names to leave out of the loss entirely.
        var_weights: optional {name: float} multiplying each variable's term.
            Without it every variable is summed with weight 1, which lets the
            variables with the largest normalised error dominate regardless of
            how much anyone cares about them.
        volume_weighting: weight each cell by cos(lat) (2D) or cos(lat)*dz (3D)
            instead of counting every grid point equally.

            This matters for any depth-integrated diagnostic (AMOC above all).
            Layer thickness spans ~1.6 m at the surface to ~870 m at depth, so
            an unweighted mean gives the top 100 m ~51% of the loss while it is
            only ~2.5% of the ocean volume, and gives everything below 1000 m
            (NADW/AABW — the water AMOC is made of) ~20% while it is ~74% of the
            volume. cos(lat)*dz makes the average an ocean-volume average.

            NB: bare `dz` is the correct volume weight only under POOLED
            normalisation (`single_depth_stat: true`). Under per-depth
            normalisation pass `depth_weights` instead — see below.
        depth_weights: optional {var: sequence of length L} giving the per-level
            weight for each 3D variable, overriding the bare `dz` term. Build it
            with `alpha_depth_weight`, which restores the `sigma_l**2` factor that
            per-depth normalisation strips out and exposes the alpha knob
            (1 = volume-integrated physical error, 0 = equal per level).
            Requires `volume_weighting` (which supplies the cos(lat) term).
    """
    if exclude_vars is None:
        exclude_vars = []
    var_weights = var_weights or {}
    dbg = bool(os.environ.get("OFM_LOSS_DEBUG"))
    terms = {} if dbg else None

    # Geometry for the weights comes straight off the prediction's metadata, so
    # it is always consistent with whatever crop/level subset the model used.
    lat = pred.metadata.lat
    levels = pred.metadata.atmos_levels

    # Start at zero. (Works for 2D-only / 3D-only batches where one of the dicts is empty.)
    loss = 0.0

    # Surface variables
    for name, p in pred.surf_vars.items():
        if name in exclude_vars:
            continue
        t = _crop_to_pred(tgt.surf_vars[name], p)
        if volume_weighting:
            w = cos_lat_weight(lat, p.shape[-2], p.device, p.dtype).view(1, 1, -1, 1)
            l = weighted_mse_ignore_nan(p, t, w, dim=(-2, -1)).mean()
        else:
            # average over spatial dims (H,W)
            l = mse_ignore_nan(p, t, dim=(-2, -1)).mean()
        if dbg:
            terms[name] = float(l)
        loss = loss + float(var_weights.get(name, 1.0)) * l

    # Atmospheric variables (avg over levels AND space)
    for name, p in pred.atmos_vars.items():
        if name in exclude_vars:
            continue
        t = _crop_to_pred(tgt.atmos_vars[name], p)
        if volume_weighting:
            if depth_weights is not None and name in depth_weights:
                dw = torch.as_tensor(depth_weights[name],
                                     device=p.device, dtype=p.dtype).reshape(-1)
                if dw.numel() != p.shape[-3]:
                    raise ValueError(
                        f"depth_weights['{name}'] has {dw.numel()} levels but the "
                        f"prediction has {p.shape[-3]}"
                    )
                dz = dw.view(1, 1, -1, 1, 1)
            else:
                dz = layer_thickness(levels, p.device, p.dtype).view(1, 1, -1, 1, 1)
            cw = cos_lat_weight(lat, p.shape[-2], p.device, p.dtype).view(1, 1, 1, -1, 1)
            l = weighted_mse_ignore_nan(p, t, dz * cw, dim=(-3, -2, -1)).mean()
        else:
            l = mse_ignore_nan(p, t, dim=(-3, -2, -1)).mean()
        if dbg:
            terms[name] = float(l)
        loss = loss + float(var_weights.get(name, 1.0)) * l

    if dbg:
        import sys
        bad = {k: v for k, v in terms.items() if not math.isfinite(v)}
        print("[loss-debug] " + "  ".join(f"{k}={v:.4g}" for k, v in terms.items())
              + (f"   NON-FINITE: {list(bad)}" if bad else ""), file=sys.stderr, flush=True)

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

    # MSE ignoring invalid target positions. Mask both operands BEFORE the
    # subtraction — masking afterwards leaves NaN in the autograd graph.
    diff2 = (pred.masked_fill(~mask, 0.0) - tgt.masked_fill(~mask, 0.0)).pow(2)
    mse = diff2.sum(dim=dim) / denom

    # Mean squared target (ignoring invalid)
    tgt2 = tgt.masked_fill(~mask, 0.0).pow(2)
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