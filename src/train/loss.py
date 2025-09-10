import torch
from aurora import Batch

def mae_ignore_nan(pred: torch.Tensor, tgt: torch.Tensor, dim=None):
    mask = torch.isfinite(tgt)
    denom = mask.sum(dim=dim).clamp_min(1)
    return (torch.abs(pred - tgt) * mask).sum(dim=dim) / denom

def next_step_loss(pred: Batch, tgt: Batch,) -> torch.Tensor:
    """
    pred/tgt follow Aurora's output format:
      - surf: (B, 1, H, W)
      - atmos: (B, 1, C, H, W)
    """
    loss = pred.surf_vars[next(iter(pred.surf_vars))].new_tensor(0.0)
    loss = 0.0

    # Surface variables
    for name, p in pred.surf_vars.items():
        t = tgt.surf_vars[name]
        # average over spatial dims (H,W)
        l = mae_ignore_nan(p, t, dim=(-2, -1)).mean()  
        loss = loss + l

    # Atmospheric variables (avg over levels AND space)
    for name, p in pred.atmos_vars.items():
        t = tgt.atmos_vars[name]
        l = mae_ignore_nan(p, t, dim=(-3, -2, -1)).mean()
        loss = loss + l

    return loss