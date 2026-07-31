from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from .config import FineTuningTaskConfig


def inverse_surface_normalisation(x: torch.Tensor, mean: float, std: float) -> torch.Tensor:
    mean_tensor = torch.as_tensor(mean, dtype=x.dtype, device=x.device)
    std_tensor = torch.as_tensor(std, dtype=x.dtype, device=x.device)
    return x * std_tensor + mean_tensor


def latitude_weights(latitudes: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    radians = torch.deg2rad(latitudes.to(device=device, dtype=dtype))
    weights = torch.cos(radians).clamp_min(0.0)
    return (weights / weights.mean().clamp_min(1e-6)).view(1, 1, 1, -1, 1)


def weighted_masked_mean(x: torch.Tensor, mask: torch.Tensor, latitudes: torch.Tensor) -> torch.Tensor:
    weights = latitude_weights(latitudes, x.device, x.dtype)
    weighted_mask = mask.to(dtype=x.dtype) * weights
    denom = weighted_mask.sum(dim=(-2, -1)).clamp_min(1e-6)
    return (x * weighted_mask).sum(dim=(-2, -1)) / denom


def _weighted_masked_loss_map(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, latitudes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    weights = latitude_weights(latitudes, pred.device, pred.dtype)
    weighted_mask = weights * mask.to(dtype=pred.dtype)
    diff = pred - target
    return diff, weighted_mask


def masked_weighted_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, latitudes: torch.Tensor) -> torch.Tensor:
    diff, weighted_mask = _weighted_masked_loss_map(pred, target, mask, latitudes)
    denom = weighted_mask.sum().clamp_min(1e-6)
    return (diff.square() * weighted_mask).sum() / denom


def masked_weighted_huber(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, latitudes: torch.Tensor, delta: float) -> torch.Tensor:
    diff, weighted_mask = _weighted_masked_loss_map(pred, target, mask, latitudes)
    huber = F.huber_loss(pred, target, reduction="none", delta=delta)
    denom = weighted_mask.sum().clamp_min(1e-6)
    return (huber * weighted_mask).sum() / denom


def _log1p_physical(x: torch.Tensor) -> torch.Tensor:
    return torch.log1p(x.clamp_min(0.0))


def compute_finetune_loss(
    prediction: torch.Tensor,
    batch: dict[str, Any],
    task_cfg: FineTuningTaskConfig,
    loss_cfg: Any,
    target_stats: dict[str, float],
    normalise_targets: bool,
) -> torch.Tensor:
    _ = task_cfg
    target = batch["targets"].to(prediction.device)
    target_mask = batch["target_mask"].to(prediction.device)
    latitudes = batch["target_latitudes"].to(prediction.device)

    loss_type = str(getattr(loss_cfg, "type", "masked_huber"))
    if loss_type == "masked_mse":
        loss = masked_weighted_mse(prediction, target, target_mask, latitudes)
    elif loss_type == "masked_huber":
        loss = masked_weighted_huber(
            prediction,
            target,
            target_mask,
            latitudes,
            delta=float(getattr(loss_cfg, "huber_delta", 1.0)),
        )
    elif loss_type == "log1p_masked_mse":
        pred_phys = prediction
        target_phys = target
        if normalise_targets:
            pred_phys = inverse_surface_normalisation(prediction, target_stats["mean"], target_stats["std"])
            target_phys = inverse_surface_normalisation(target, target_stats["mean"], target_stats["std"])
        loss = masked_weighted_mse(_log1p_physical(pred_phys), _log1p_physical(target_phys), target_mask, latitudes)
    else:
        raise ValueError(f"Unsupported fine-tuning loss type: {loss_type}")

    if task_cfg.name == "nino34_sst":
        index_weight = float(getattr(loss_cfg, "nino34_index_weight", 0.0))
        if index_weight > 0.0:
            pred_index = weighted_masked_mean(prediction, target_mask, latitudes)
            target_index = weighted_masked_mean(target, target_mask, latitudes)
            loss = loss + index_weight * F.mse_loss(pred_index, target_index)
    return loss


def _masked_bias(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, latitudes: torch.Tensor) -> torch.Tensor:
    return weighted_masked_mean(pred - target, mask, latitudes).mean(dim=0).squeeze(-1)


def _masked_rmse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, latitudes: torch.Tensor) -> torch.Tensor:
    squared = (pred - target).square()
    return torch.sqrt(weighted_masked_mean(squared, mask, latitudes).mean(dim=0)).squeeze(-1)


def _masked_acc(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, latitudes: torch.Tensor) -> torch.Tensor:
    pred_anom = pred - weighted_masked_mean(pred, mask, latitudes).unsqueeze(-1).unsqueeze(-1)
    target_anom = target - weighted_masked_mean(target, mask, latitudes).unsqueeze(-1).unsqueeze(-1)
    weights = latitude_weights(latitudes, pred.device, pred.dtype)
    weighted_mask = mask.to(dtype=pred.dtype) * weights
    numerator = (pred_anom * target_anom * weighted_mask).sum(dim=(0, 2, 3, 4))
    pred_norm = torch.sqrt((pred_anom.square() * weighted_mask).sum(dim=(0, 2, 3, 4)).clamp_min(1e-6))
    target_norm = torch.sqrt((target_anom.square() * weighted_mask).sum(dim=(0, 2, 3, 4)).clamp_min(1e-6))
    return numerator / (pred_norm * target_norm).clamp_min(1e-6)


def compute_finetune_metrics(
    prediction: torch.Tensor,
    batch: dict[str, Any],
    task_cfg: FineTuningTaskConfig,
    target_stats: dict[str, float],
    normalise_targets: bool,
    split: str,
) -> dict[str, float]:
    target = batch["targets"].to(prediction.device)
    target_mask = batch["target_mask"].to(prediction.device)
    latitudes = batch["target_latitudes"].to(prediction.device)
    pred_phys = prediction
    target_phys = target
    if normalise_targets:
        pred_phys = inverse_surface_normalisation(prediction, target_stats["mean"], target_stats["std"])
        target_phys = inverse_surface_normalisation(target, target_stats["mean"], target_stats["std"])

    rmse = _masked_rmse(prediction, target, target_mask, latitudes)
    acc = _masked_acc(prediction, target, target_mask, latitudes)
    bias = _masked_bias(prediction, target, target_mask, latitudes)
    metrics: dict[str, float] = {}
    rmse_values = []
    acc_values = []
    bias_values = []
    for lead_idx in range(task_cfg.horizon):
        lead_key = f"lead_{lead_idx + 1:02d}"
        metrics[f"{split}/{task_cfg.name}/rmse_{lead_key}"] = float(rmse[lead_idx].item())
        metrics[f"{split}/{task_cfg.name}/acc_{lead_key}"] = float(acc[lead_idx].item())
        metrics[f"{split}/{task_cfg.name}/bias_{lead_key}"] = float(bias[lead_idx].item())
        rmse_values.append(float(rmse[lead_idx].item()))
        acc_values.append(float(acc[lead_idx].item()))
        bias_values.append(float(bias[lead_idx].item()))

    if task_cfg.name == "nino34_sst":
        pred_index = weighted_masked_mean(pred_phys, target_mask, latitudes).squeeze(-1)
        target_index = weighted_masked_mean(target_phys, target_mask, latitudes).squeeze(-1)
        index_rmse = torch.sqrt(((pred_index - target_index) ** 2).mean(dim=0))
        for lead_idx in range(task_cfg.horizon):
            lead_key = f"lead_{lead_idx + 1:02d}"
            metrics[f"{split}/{task_cfg.name}/index_rmse_{lead_key}"] = float(index_rmse[lead_idx].item())
            if pred_index.shape[0] > 1:
                corr = torch.corrcoef(torch.stack([pred_index[:, lead_idx], target_index[:, lead_idx]], dim=0))[0, 1]
                metrics[f"{split}/{task_cfg.name}/index_correlation_{lead_key}"] = float(corr.item())
            else:
                metrics[f"{split}/{task_cfg.name}/index_correlation_{lead_key}"] = float("nan")
    else:
        mean_error = weighted_masked_mean(pred_phys - target_phys, target_mask, latitudes).mean(dim=0).squeeze(-1)
        metric_name = "regional_mean_pressure_error" if task_cfg.target_variable == "psl" else "mean_precipitation_error"
        for lead_idx in range(task_cfg.horizon):
            lead_key = f"lead_{lead_idx + 1:02d}"
            metrics[f"{split}/{task_cfg.name}/{metric_name}_{lead_key}"] = float(mean_error[lead_idx].item())
        if task_cfg.target_variable == "psl":
            rmse_phys = _masked_rmse(pred_phys, target_phys, target_mask, latitudes)
            for lead_idx in range(task_cfg.horizon):
                lead_key = f"lead_{lead_idx + 1:02d}"
                metrics[f"{split}/{task_cfg.name}/rmse_physical_{lead_key}"] = float(rmse_phys[lead_idx].item())

    metrics[f"{split}/{task_cfg.name}/rmse_avg"] = float(sum(rmse_values) / len(rmse_values))
    metrics[f"{split}/{task_cfg.name}/acc_avg"] = float(sum(acc_values) / len(acc_values))
    metrics[f"{split}/{task_cfg.name}/bias_avg"] = float(sum(bias_values) / len(bias_values))
    return metrics