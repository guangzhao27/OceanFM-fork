import torch
from aurora import Batch



def mae_ignore_nan(pred: torch.Tensor, tgt: torch.Tensor, dim=None):
    mask = torch.isfinite(tgt)
    denom = mask.sum(dim=dim).clamp_min(1)
    return (torch.abs(pred - tgt) * mask).sum(dim=dim) / denom

def mse_ignore_nan(pred: torch.Tensor, tgt: torch.Tensor, dim=None):
    mask = torch.isfinite(tgt)
    denom = mask.sum(dim=dim).clamp_min(1)
    return ((pred - tgt)**2 * mask).sum(dim=dim) / denom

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
        l = mse_ignore_nan(p, t, dim=(-2, -1)).mean()  
        loss = loss + l

    # Atmospheric variables (avg over levels AND space)
    for name, p in pred.atmos_vars.items():
        t = tgt.atmos_vars[name]
        l = mse_ignore_nan(p, t, dim=(-3, -2, -1)).mean()
        loss = loss + l

    return loss

# relative mse loss as a metric
def rel_mse_ignore_nan(pred: torch.Tensor, tgt: torch.Tensor, dim=None):
    mask = torch.isfinite(tgt)
    # Calculate mean squared error
    mse = ((pred - tgt)**2 * mask).sum(dim=dim) / mask.sum(dim=dim).clamp_min(1)
    # Calculate mean squared value of target
    mean_sq_tgt = (tgt**2 * mask).sum(dim=dim) / mask.sum(dim=dim).clamp_min(1)
    # Relative MSE is MSE divided by mean squared target value
    return mse / mean_sq_tgt.clamp_min(1e-6)

def next_step_metrics(pred: Batch, tgt: Batch,) -> dict:
    metrics = {}

    # Surface variables
    for name, p in pred.surf_vars.items():
        t = tgt.surf_vars[name]
        # MAE calculation remains the same
        mae = mae_ignore_nan(p, t, dim=(-2, -1)).mean()
        # Relative RMSE: first calculate relative MSE, then take sqrt
        r_mse = torch.sqrt(rel_mse_ignore_nan(p, t, dim=(-2, -1)).mean())
        metrics[f'surf_mae_{name}'] = mae.item()
        metrics[f'surf_rel_rmse_{name}'] = r_mse.item()

    # Atmospheric variables (avg over levels AND space)
    for name, p in pred.atmos_vars.items():
        t = tgt.atmos_vars[name]
        # MAE calculation remains the same
        mae = mae_ignore_nan(p, t, dim=(-3, -2, -1)).mean()
        # Relative RMSE: first calculate relative MSE, then take sqrt
        r_mse = torch.sqrt(rel_mse_ignore_nan(p, t, dim=(-3, -2, -1)).mean())
        metrics[f'atmos_mae_{name}'] = mae.item()
        metrics[f'atmos_rel_rmse_{name}'] = r_mse.item()

    return metrics