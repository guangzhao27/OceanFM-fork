"""
Train a uas/vas linear head on frozen OceanFM/Aurora backbone embeddings.

The pretrained checkpoint is expected to be an OceanFM model trained on thetao/so.
This script feeds thetao/so history at t-1 and t-2 through that frozen model,
captures the tensor immediately after the Swin backbone, and trains only a new
linear patch head to predict uas and vas at time t.
"""

from __future__ import annotations

import contextlib
import os
import sys
import time
import wandb
from pathlib import Path
from typing import Iterable, Optional, Sequence

import hydra
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.data.loaders import finetune_dataloaders
from src.models.oasis_wrappers import build_oasis_model  # noqa: E402
from src.models.oasis.decoder import LinearPatchReconstruction  # noqa: E402
from src.models.oasis import Batch, Metadata  # noqa: E402
from src.models.oasis.util import unpatchify  # noqa: E402
from src.train.loss import next_step_loss, next_step_metrics  # noqa: E402



WIND_VARS = ("uas", "vas")
OCEAN_INPUT_VARS = ("thetao", "so")


class MLPPatchReconstruction(nn.Module):
    """Two-layer patch head for a single variable."""

    def __init__(self, embed_dim: int, patch_dim: int, hidden_mult: int = 2) -> None:
        super().__init__()
        hidden_dim = int(embed_dim * hidden_mult)
        self.net = nn.Sequential(
            #nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, patch_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def is_rank_zero() -> bool:
    return True


def _extract_model_state(state) -> dict[str, torch.Tensor]:
    if isinstance(state, dict):
        for key in ("model", "state_dict", "module"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    if not isinstance(state, dict):
        raise TypeError(f"Checkpoint did not contain a state dict. Got {type(state)!r}.")
    return state


def _clean_state_dict_keys(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    cleaned = {}
    for key, value in state.items():
        key = key.removeprefix("module.")
        key = key.removeprefix("aurora.")
        key = key.removeprefix("model.")
        cleaned[key] = value
    return cleaned


def _load_zero_stage2_state_dict(checkpoint_dir: str) -> dict[str, torch.Tensor]:
    checkpoint_path = Path(checkpoint_dir)

    try:
        from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
    except Exception as exc:
        raise ImportError(
            "DeepSpeed is required to load a ZeRO checkpoint directory directly. "
            "Run this script in the training environment, or convert the checkpoint first with "
            "`zero_to_fp32.py <checkpoint_dir> <output_file.pt>`."
        ) from exc

    # DeepSpeed's helper expects the parent checkpoint directory plus a tag.
    # If the user passes the tag directory itself (the directory containing
    # mp_rank_00_model_states.pt and zero_pp_rank_*_optim_states.pt), infer
    # parent/tag from that path. If they pass a parent directory with `latest`,
    # let DeepSpeed resolve it.
    has_rank_files = any(checkpoint_path.glob("mp_rank_*_model_states*"))
    has_zero_optim_files = any(checkpoint_path.glob("zero_pp_rank_*_optim_states*"))
    if has_rank_files or has_zero_optim_files:
        parent = checkpoint_path.parent
        tag = checkpoint_path.name
        print(f"Loading ZeRO checkpoint tag `{tag}` from {parent}")
        return get_fp32_state_dict_from_zero_checkpoint(str(parent), tag=tag)

    print(f"Loading ZeRO checkpoint from {checkpoint_path}")
    return get_fp32_state_dict_from_zero_checkpoint(str(checkpoint_path))


def load_pretrained_weights(model: nn.Module, checkpoint_path: Optional[str]) -> None:
    if not checkpoint_path:
        return

    checkpoint_path = str(checkpoint_path)
    if os.path.isdir(checkpoint_path):
        state = _load_zero_stage2_state_dict(checkpoint_path)
    else:
        state = torch.load(checkpoint_path, map_location="cpu")

    cleaned = _clean_state_dict_keys(_extract_model_state(state))

    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    print(
        f"Loaded pretrained weights from {checkpoint_path} | "
        f"missing={len(missing)} unexpected={len(unexpected)}"
    )
    if missing:
        print("Missing checkpoint keys:")
        for key in missing:
            print(f"  {key}")
    if unexpected:
        print("Unexpected checkpoint keys:")
        for key in unexpected:
            print(f"  {key}")


def thetao_so_batch(batch: Batch) -> Batch:
    return Batch(
        surf_vars={},
        static_vars=batch.static_vars,
        atmos_vars={name: batch.atmos_vars[name] for name in OCEAN_INPUT_VARS},
        metadata=batch.metadata,
    )


def wind_target_batch(target: Batch, height: int, width: int) -> Batch:
    return Batch(
        surf_vars={
            name: target.surf_vars[name][..., :height, :width]
            for name in WIND_VARS
        },
        static_vars=target.static_vars,
        atmos_vars={},
        metadata=target.metadata,
    )


class FrozenBackboneWindHead(nn.Module):
    def __init__(
        self,
        oceanfm: nn.Module,
        patch_size: int,
        latent_levels: int,
        embed_dim: int,
        output_vars: Sequence[str] = WIND_VARS,
    ) -> None:
        super().__init__()
        self.oceanfm = oceanfm
        self.patch_size = int(patch_size)
        self.latent_levels = int(latent_levels)
        self.output_vars = tuple(output_vars)
        self.wind_heads = nn.ParameterDict(
            {
                name: MLPPatchReconstruction(embed_dim, self.patch_size**2, hidden_mult=2)
                for name in self.output_vars
            }
        )
        self._embedding: Optional[torch.Tensor] = None

        for param in self.oceanfm.parameters():
            param.requires_grad_(False)
        self.oceanfm.eval()

        if not hasattr(self.oceanfm, "backbone"):
            raise AttributeError("OceanFM/Aurora model has no `backbone` attribute to hook.")
        self.oceanfm.backbone.register_forward_hook(self._save_backbone_embedding)

    def _save_backbone_embedding(self, _module, _inputs, output) -> None:
        self._embedding = output.detach()

    def train(self, mode: bool = True):
        super().train(mode)
        self.oceanfm.eval()
        return self

    def forward(self, batch: Batch) -> Batch:
        self._embedding = None
        ocean_batch = thetao_so_batch(batch)

        with torch.no_grad():
            _ = self.oceanfm(ocean_batch)

        if self._embedding is None:
            raise RuntimeError("Backbone hook did not capture an embedding.")

        x = self._embedding.float()
        lat = batch.metadata.lat
        lon = batch.metadata.lon
        height = (lat.shape[0] // self.patch_size) * self.patch_size
        width = (lon.shape[-1] // self.patch_size) * self.patch_size
        patch_h = height // self.patch_size
        patch_w = width // self.patch_size

        batch_size, tokens, dim = x.shape
        expected_tokens = self.latent_levels * patch_h * patch_w
        if tokens != expected_tokens:
            raise ValueError(
                f"Captured embedding has {tokens} tokens, expected {expected_tokens} "
                f"for latent_levels={self.latent_levels}, patch grid={patch_h}x{patch_w}."
            )

        x = x.view(batch_size, self.latent_levels, patch_h, patch_w, dim)
        x = x.permute(0, 2, 3, 1, 4).reshape(batch_size, patch_h * patch_w, self.latent_levels, dim)

        wind_patches = torch.stack(
            [self.wind_heads[name](x[..., :1, :]) for name in self.output_vars],
            dim=-1,
        )
        wind_patches = wind_patches.reshape(*wind_patches.shape[:3], -1)
        wind_preds = unpatchify(
            wind_patches,
            len(self.output_vars),
            height,
            width,
            self.patch_size,
        ).squeeze(2)

        return Batch(
            surf_vars={
                name: wind_preds[:, idx : idx + 1]
                for idx, name in enumerate(self.output_vars)
            },
            static_vars=batch.static_vars,
            atmos_vars={},
            metadata=Metadata(
                lat=lat[:height],
                lon=lon[:width],
                time=batch.metadata.time,
                atmos_levels=batch.metadata.atmos_levels,
                rollout_step=batch.metadata.rollout_step,
            ),
        )


def trainable_parameters(model: FrozenBackboneWindHead) -> Iterable[nn.Parameter]:
    return model.wind_heads.parameters()


def run_epoch(
    loader,
    model: FrozenBackboneWindHead,
    optimizer: Optional[torch.optim.Optimizer],
    device: str,
    use_bf16: bool,
    clip_grad: float = 1.0,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_metrics: dict[str, float] = {}
    batches = 0
    start = time.time()
    autocast = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16 and device.startswith("cuda") and torch.cuda.is_available()
        else contextlib.nullcontext()
    )

    for batch_in, batch_tgt in loader:
        batch_in = batch_in.to(device)
        batch_tgt = batch_tgt.to(device)

        with torch.set_grad_enabled(training):
            with autocast:
                pred = model(batch_in)
                tgt = wind_target_batch(
                    batch_tgt,
                    height=next(iter(pred.surf_vars.values())).shape[-2],
                    width=next(iter(pred.surf_vars.values())).shape[-1],
                )
                loss = next_step_loss(pred, tgt)

        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_parameters(model), clip_grad)
            optimizer.step()

        with torch.no_grad():
            metrics = next_step_metrics(pred, tgt)
        total_loss += float(loss.item())
        for key, value in metrics.items():
            total_metrics[key] = total_metrics.get(key, 0.0) + float(value)
        batches += 1

    results = {key: value / max(batches, 1) for key, value in total_metrics.items()}
    results["loss"] = total_loss / max(batches, 1)
    results["time"] = time.time() - start
    return results






@hydra.main(version_base=None, config_path="../../configs", config_name="deepspeed_config")
def main(cfg: DictConfig) -> None:
    if is_rank_zero():
        print(OmegaConf.to_yaml(cfg))

    data_cfg = OmegaConf.create(OmegaConf.to_container(cfg.xarray, resolve=True))
    data_cfg.var_2d_names = ["uas", "vas"]
    data_cfg.var_3d_names = ["thetao", "so"]
    data_cfg.history = 2
    data_cfg.horizon = 0 
    
    # data_cfg.var_2d_names = list(dict.fromkeys(list(data_cfg.var_2d_names) + list(WIND_VARS)))
    # data_cfg.var_3d_names = list(OCEAN_INPUT_VARS)
    # data_cfg.history = 2
    # data_cfg.horizon = 1

    ocean_cfg = OmegaConf.create(OmegaConf.to_container(data_cfg, resolve=True))
    ocean_cfg.var_2d_names = []

    model_cfg = cfg.model_stages[cfg.aurora_model.stage]
    train_cfg = cfg.training
    device = "cuda" if torch.cuda.is_available() else "cpu"
    wandb_run = wandb.init(
        project=cfg.wandb.project,
        name=cfg.wandb.run_name,
        config=OmegaConf.to_container(cfg, resolve=True),
    )
    data_paths = list(data_cfg.data_paths)

    if not data_paths:
        raise ValueError("xarray.data_paths is empty.")

    print(f"Using {len(data_paths)} OMIP Zarr stores")
    for path in data_paths:
        print(f"  {path}")

    loaders = finetune_dataloaders(
        file_paths=data_paths,
        xcfg=data_cfg,
        use_deepspeed=True,
        external_stats_path=str(data_cfg.external_stats_path),
        ocean_mask_2d_path=str(data_cfg.ocean_mask_2d_path),
        ocean_mask_3d_path=str(data_cfg.ocean_mask_3d_path),
        batch_size=int(train_cfg.batch_size),
        num_workers=int(getattr(train_cfg, "num_workers", 0)),
        sampling_rate=float(getattr(train_cfg, "sampling_rate", 1.0)),
    )
        
    train_n = len(loaders["train"].dataset)
    val_n = len(loaders["val"].dataset)
    test_n = len(loaders["test"].dataset)
    total_n = train_n + val_n + test_n

    print(f"Train samples: {train_n}")
    print(f"Val samples:   {val_n}")
    print(f"Test samples:  {test_n}")
    print(f"Total samples: {total_n}")

    oceanfm = build_oasis_model(
        ocean_cfg,
        model_cfg,
        use_small_model=bool(train_cfg.get("use_small_model", False)),
    )
    load_pretrained_weights(oceanfm, getattr(train_cfg, "pretrained_checkpoint_path", None))

    model = FrozenBackboneWindHead(
        oceanfm=oceanfm,
        patch_size=int(model_cfg.patch_size),
        latent_levels=int(model_cfg.latent_levels),
        embed_dim=int(model_cfg.embed_dim) * 2,
    ).to(device)

    optimizer = torch.optim.AdamW(
        trainable_parameters(model),
        lr=float(train_cfg.lr),
        betas=(0.9, 0.95),
        weight_decay=float(getattr(train_cfg, "weight_decay", 0.05)),
    )

    checkpoint_dir = Path(getattr(train_cfg, "save_checkpoint_path", "./checkpoints")) / str(cfg.wandb.run_name)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")

    for epoch in range(int(train_cfg.epochs)):
        train_metrics = run_epoch(
            loaders["train"],
            model,
            optimizer,
            device=device,
            use_bf16=bool(train_cfg.use_bf16),
            clip_grad=float(train_cfg.clip_grad),
        )
        val_metrics = run_epoch(
            loaders["val"],
            model,
            optimizer=None,
            device=device,
            use_bf16=bool(train_cfg.use_bf16),
        )
        wandb.log({
            "epoch": epoch,
            "train/loss": train_metrics["loss"],
            "val/loss": val_metrics["loss"],
            **{f"train/{k}": v for k, v in train_metrics.items() if k != "loss"},
            **{f"val/{k}": v for k, v in val_metrics.items() if k != "loss"},
        })
        print(
            f"epoch {epoch} | train loss {train_metrics['loss']:.6f} | "
            f"val loss {val_metrics['loss']:.6f}"
        )

        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            torch.save(
                {
                    "epoch": epoch,
                    "best_val": best_val,
                    "wind_heads": model.wind_heads.state_dict(),
                    "cfg": OmegaConf.to_container(cfg, resolve=True),
                },
                checkpoint_dir / "best_wind_head.pt",
            )
    best_ckpt_path = checkpoint_dir / "best_wind_head.pt"
    best_state = torch.load(best_ckpt_path, map_location=device)
    model.wind_heads.load_state_dict(best_state["wind_heads"])
    print(
        f"Loaded best wind-head checkpoint from epoch {best_state['epoch']} "
        f"with val loss {best_state['best_val']:.6f}"
    )

    test_metrics = run_epoch(
        loaders["test"],
        model,
        optimizer=None,
        device=device,
        use_bf16=bool(train_cfg.use_bf16),
    )
    print(f"test metrics: {test_metrics}")

    wandb.log({
        **{f"test/{k}": v for k, v in test_metrics.items()}
    })
    wandb.finish()

    print(f"best wind-head checkpoint: {checkpoint_dir / 'best_wind_head.pt'}")


if __name__ == "__main__":
    main()
