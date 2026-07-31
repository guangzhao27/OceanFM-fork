"""
Training entry point for ERA5+GLORYS merged yearly zarr files.

Mirrors scripts/ds_glorys_train.py but uses Era5GlorysZarrDataset
(one zarr per year, ERA5 + GLORYS variables) via build_era5_glorys_dataloaders.

Usage (DeepSpeed):
    deepspeed scripts/ds_era5_glorys_train.py \\
        --config-name era5_glorys_config \\
        aurora_model.stage=S \\
        training.batch_size=4 \\
        training.epochs=20 \\
        wandb.run_name=era5_glorys_run_01

Via SLURM:
    sbatch scripts/NERSC/run_era5_glorys_train.sh S 5e-4 20 aurora-era5-glorys null run_01
"""

import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
print("Adding repo root to sys.path:", repo_root)
sys.path.append(str(repo_root))

import deepspeed
from omegaconf import OmegaConf, DictConfig
import hydra

from src.models.aurora_wrappers import build_aurora_model
from src.data.loaders import build_era5_glorys_dataloaders
from src.train.aurora_train import train_with_validation, validate
import wandb
import torch
import torch.distributed as dist
import os


def is_rank_zero() -> bool:
    if not dist.is_initialized():
        return True
    return dist.get_rank() == 0


@hydra.main(version_base=None, config_path="../configs", config_name="era5_glorys_config")
def main(cfg: DictConfig) -> None:
    if is_rank_zero():
        print(OmegaConf.to_yaml(cfg))

    print(f"Current working directory: {os.getcwd()}")

    xcfg      = cfg.xarray
    model_cfg = cfg.model_stages[cfg.aurora_model.stage]
    train_cfg = cfg.training

    deepspeed.init_distributed()

    local_rank = int(
        os.environ.get(
            "LOCAL_RANK",
            torch.distributed.get_rank() % torch.cuda.device_count(),
        )
    )
    print(f"Rank {dist.get_rank()} using GPU {local_rank}")

    # ------------------------------------------------------------------
    # Build ERA5+GLORYS data loaders
    # ------------------------------------------------------------------
    loaders = build_era5_glorys_dataloaders(
        zarr_dir=str(xcfg.zarr_dir),
        zarr_pattern=str(xcfg.zarr_pattern),
        train_years=list(xcfg.train_years),
        val_years=list(xcfg.val_years),
        test_years=list(xcfg.test_years),
        xcfg=xcfg,
        use_deepspeed=bool(train_cfg.deepspeed.enabled),
        batch_size=int(train_cfg.batch_size),
        num_workers=int(getattr(train_cfg, "num_workers", 0)),
        sampling_rate=float(getattr(train_cfg, "sampling_rate", 1.0)),
    )
    train_loader = loaders["train"]
    val_loader   = loaders["val"]
    test_loader  = loaders["test"]

    if is_rank_zero():
        print(f"train loader size: {len(train_loader.dataset)}")
        print(f"val   loader size: {len(val_loader.dataset)}")
        print(f"test  loader size: {len(test_loader.dataset)}")
        print("Loaders built.")

    # ------------------------------------------------------------------
    # Build Aurora model
    # ------------------------------------------------------------------
    use_small = bool(train_cfg.get("use_small_model", False))
    model     = build_aurora_model(xcfg, model_cfg, use_small_model=use_small)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model built — total parameters: {total_params / 1e9:.2f} B")

    # ------------------------------------------------------------------
    # Weights & Biases
    # ------------------------------------------------------------------
    wandb_enabled = bool(getattr(cfg, "wandb", {}).get("enabled", True))
    wandb_run = None
    if wandb_enabled and is_rank_zero():
        wandb_project = str(getattr(cfg, "wandb", {}).get("project", "aurora-era5-glorys"))
        wandb_name    = cfg.wandb.run_name
        wandb_run = wandb.init(project=wandb_project, name=wandb_name)
        print(f"WandB run started — log dir: {wandb_run.dir}")

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------
    model, best_val, ckpt_dir, ds_engine = train_with_validation(
        train_loader=train_loader,
        val_loader=val_loader,
        model=model,
        epochs=train_cfg.epochs,
        max_steps=getattr(train_cfg, "max_steps", None),
        val_every=train_cfg.val_every,
        log_every=int(train_cfg.get("log_every", 10)),
        lr=float(train_cfg.lr),
        clip_grad=float(train_cfg.clip_grad),
        wandb_run=wandb_run,
        use_bf16=bool(train_cfg.use_bf16),
        ds_train_cfg=train_cfg.deepspeed,
        run_name=cfg.wandb.run_name,
        resume_checkpoint_path=getattr(train_cfg, "resume_checkpoint_path", None),
        validate_only=bool(getattr(train_cfg, "validate_only", False)),
        exclude_vars=xcfg.get("exclude_vars_from_loss", None),
        lr_scheduler_cfg=train_cfg.get('lr_scheduler', None),
    )
    print(f"Training done — best val loss: {best_val}")
    if ckpt_dir and is_rank_zero():
        print(f"Best checkpoint saved at: {ckpt_dir}")

    # ------------------------------------------------------------------
    # Test evaluation
    # ------------------------------------------------------------------
    if is_rank_zero():
        print("Loading best checkpoint for test evaluation …")
    ds_engine.load_checkpoint(ckpt_dir, tag="best_model")
    if dist.is_initialized():
        dist.barrier()

    test_metrics = validate(
        loader=test_loader,
        model=model,
        device="cuda",
        wandb_run=wandb_run,
        use_bf16=True,
        final_test=True,
        save_predictions=bool(getattr(train_cfg, "validate_only", False)),
        ds_engine=ds_engine,
    )
    print(f"Test metrics: {test_metrics}")

    if wandb_enabled and is_rank_zero():
        wandb.finish()

    if is_rank_zero():
        return model, test_metrics


if __name__ == "__main__":
    # Filter DeepSpeed-injected --local_rank arguments that Hydra doesn't recognise
    filtered = []
    i = 0
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg.startswith("--local_rank"):
            i += 1
            if "=" not in arg and i < len(sys.argv) and not sys.argv[i].startswith("--"):
                i += 1
        else:
            filtered.append(arg)
            i += 1
    sys.argv = filtered
    main()
