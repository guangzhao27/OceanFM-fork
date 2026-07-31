from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import wandb

from .config import FineTuningTaskConfig
from .losses import compute_finetune_loss, compute_finetune_metrics


def _checkpoint_metadata(cfg: Any, task_cfg: FineTuningTaskConfig) -> dict[str, Any]:
    return {
        "task_name": task_cfg.name,
        "target_variable": task_cfg.target_variable,
        "target_region": {
            "latitude_min": task_cfg.target_region.latitude_min,
            "latitude_max": task_cfg.target_region.latitude_max,
            "longitude_min": task_cfg.target_region.longitude_min,
            "longitude_max": task_cfg.target_region.longitude_max,
        },
        "backbone_stage": str(cfg.aurora_model.stage),
        "pretrained_checkpoint": getattr(cfg.finetuning, "pretrained_checkpoint", None),
        "normalization_source": str(cfg.finetuning.normalization_source),
    }


def load_finetune_checkpoint(model, checkpoint_path: str | None, expected_metadata: dict[str, Any], device: str) -> int:
    if not checkpoint_path:
        return 0
    path = Path(checkpoint_path)
    payload = torch.load(path, map_location=device, weights_only=False)
    metadata = payload.get("metadata", {})
    for key in ("task_name", "target_variable"):
        if metadata.get(key) != expected_metadata.get(key):
            raise ValueError(
                f"Checkpoint metadata mismatch for {key}: expected {expected_metadata.get(key)!r}, "
                f"got {metadata.get(key)!r}."
            )
    model.load_state_dict(payload["model_state"])
    return int(payload.get("epoch", 0))


def save_finetune_checkpoint(
    model,
    checkpoint_dir: Path,
    epoch: int,
    metadata: dict[str, Any],
    optimizer,
    is_best: bool,
) -> Path:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "metadata": metadata,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
    }
    latest_path = checkpoint_dir / "latest.pt"
    torch.save(payload, latest_path)
    if is_best:
        best_path = checkpoint_dir / "best.pt"
        torch.save(payload, best_path)
        return best_path
    return latest_path


def run_epoch(model, loader, optimizer, device: str, task_cfg: FineTuningTaskConfig, loss_cfg: Any, target_stats: dict[str, float], normalise_targets: bool, train: bool, split: str) -> tuple[float, dict[str, float]]:
    if train:
        model.train()
    else:
        model.eval()
    total_loss = 0.0
    batch_count = 0
    aggregate_metrics: dict[str, float] = {}

    for batch in loader:
        inputs = batch["inputs"].to(device)
        batch["inputs"] = inputs
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            output = model(batch)
            loss = compute_finetune_loss(output.predictions, batch, task_cfg, loss_cfg, target_stats, normalise_targets)
            if train:
                loss.backward()
                optimizer.step()

        metrics = compute_finetune_metrics(
            output.predictions.detach(),
            batch,
            task_cfg,
            target_stats,
            normalise_targets,
            split=split,
        )
        total_loss += float(loss.item())
        batch_count += 1
        for key, value in metrics.items():
            aggregate_metrics[key] = aggregate_metrics.get(key, 0.0) + float(value)

    average_loss = total_loss / max(batch_count, 1)
    averaged_metrics = {key: value / max(batch_count, 1) for key, value in aggregate_metrics.items()}
    return average_loss, averaged_metrics


def train_finetuning_model(model, loaders, cfg: Any, task_cfg: FineTuningTaskConfig, target_stats: dict[str, float], normalise_targets: bool):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=float(cfg.training.lr))

    checkpoint_dir = Path(cfg.finetuning.checkpoint_root) / task_cfg.name
    metadata = _checkpoint_metadata(cfg, task_cfg)
    start_epoch = load_finetune_checkpoint(model, getattr(cfg.finetuning, "resume_checkpoint_path", None), metadata, device)

    wandb_run = None
    if bool(getattr(cfg.wandb, "enabled", False)):
        wandb_run = wandb.init(project=str(cfg.wandb.project), name=str(cfg.wandb.run_name), config={"task": task_cfg.name})

    best_val_loss = float("inf")
    for epoch in range(start_epoch, int(cfg.training.epochs)):
        train_loss, train_metrics = run_epoch(
            model,
            loaders["train"],
            optimizer,
            device,
            task_cfg,
            cfg.finetuning.loss,
            target_stats,
            normalise_targets,
            train=True,
            split="train",
        )
        val_loss, val_metrics = run_epoch(
            model,
            loaders["val"],
            optimizer,
            device,
            task_cfg,
            cfg.finetuning.loss,
            target_stats,
            normalise_targets,
            train=False,
            split="val",
        )
        if wandb_run is not None:
            wandb_run.log({"train/loss": train_loss, "val/loss": val_loss, **train_metrics, **val_metrics}, step=epoch)
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
        save_finetune_checkpoint(model, checkpoint_dir, epoch + 1, metadata, optimizer, is_best=is_best)

    test_loss, test_metrics = run_epoch(
        model,
        loaders["test"],
        optimizer,
        device,
        task_cfg,
        cfg.finetuning.loss,
        target_stats,
        normalise_targets,
        train=False,
        split="test",
    )
    if wandb_run is not None:
        wandb_run.log({"test/loss": test_loss, **test_metrics})
        wandb_run.finish()
    return {"test_loss": test_loss, **test_metrics}