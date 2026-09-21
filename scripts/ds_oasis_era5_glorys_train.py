"""
Training entry point for OASIS on the ERA5+GLORYS merged yearly zarr files.

This is the OASIS counterpart of scripts/ds_era5_glorys_train.py (which trains
Aurora). It reuses the exact same ERA5+GLORYS data pipeline
(build_era5_glorys_dataloaders + Era5GlorysZarrDataset, CPU z-score) but swaps in
the in-repo OASIS model and adds:

  * a DeepSpeed WarmupCosineLR schedule (calibrated over `cosine_horizon_epochs`,
    run only `epochs` of it — the "run 1/3 then stop, resume later" pattern),
  * a dense validation curve (val_every + val_sampling_rate on a fixed subset),
  * a DONE sentinel written on clean completion so the SLURM wrapper's
    self-resubmit relay knows when to stop.

Normalisation contract (identical to the Aurora ERA5+GLORYS path): the dataset
owns z-score normalisation on CPU, so OASIS's internal Batch.normalise /
unnormalise are monkeypatched to no-ops (avoid double-norm + a full duplicate of
the ~14 GB 3D input on-GPU), and Batch.type casts only the float data tensors so
bf16 never rounds lon 359.9 -> 360.0 (which would trip OASIS's [0,360) check).

Usage (via SLURM wrapper):
    sbatch scripts/NERSC/run_oasis_era5_glorys_train.sh S 5e-4 40 oasis-era5-glorys null run_01
"""

import sys
import math
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
print("Adding repo root to sys.path:", repo_root)
sys.path.append(str(repo_root))

import deepspeed
from omegaconf import OmegaConf, DictConfig, open_dict
import hydra

from src.models.oasis_wrappers import build_oasis_model, describe_oasis_arch
from src.models.oasis import Batch as _OASISBatch
from src.data.loaders import build_era5_glorys_dataloaders
from src.train.loss import alpha_depth_weight
from src.train.aurora_train import train_with_validation, validate
import wandb
import torch
import torch.distributed as dist
import os


def is_rank_zero() -> bool:
    if not dist.is_initialized():
        return True
    return dist.get_rank() == 0


def _patch_oasis_batch_for_dataset_normalisation(disable_norm: bool, cast_data_only: bool) -> None:
    """Make OASIS's Batch.normalise/unnormalise no-ops (the dataset already
    z-scores), and cast only float data tensors in Batch.type so metadata
    (lat/lon/time/levels) stays fp32 under bf16."""
    if disable_norm:
        _OASISBatch.normalise   = lambda self, surf_stats=None: self
        _OASISBatch.unnormalise = lambda self, surf_stats=None: self
        if is_rank_zero():
            print("[norm] Dataset owns normalisation — OASIS Batch.normalise/"
                  "unnormalise disabled (no-op) to avoid double-norm + input OOM.")
    if cast_data_only:
        def _type_data_only(self, t):
            _c = lambda x: x.type(t) if torch.is_floating_point(x) else x
            return _OASISBatch(
                surf_vars={k: _c(v) for k, v in self.surf_vars.items()},
                static_vars={k: _c(v) for k, v in self.static_vars.items()},
                atmos_vars={k: _c(v) for k, v in self.atmos_vars.items()},
                metadata=self.metadata,
            )
        _OASISBatch.type = _type_data_only
        if is_rank_zero():
            print("[bf16] OASIS Batch.type patched to cast data only (lat/lon kept "
                  "fp32) so bf16 does not corrupt the coordinate grid.")


@hydra.main(version_base=None, config_path="../configs", config_name="oasis_era5_glorys_config")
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
    # Build ERA5+GLORYS data loaders (dense validation curve via val subset)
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
        val_sampling_rate=(
            None if getattr(train_cfg, "val_sampling_rate", None) is None
            else float(train_cfg.val_sampling_rate)
        ),
    )
    train_loader = loaders["train"]
    val_loader   = loaders["val"]
    test_loader  = loaders["test"]

    steps_per_epoch = len(train_loader)  # per-rank optimizer steps / epoch
    if is_rank_zero():
        print(f"train loader size: {len(train_loader.dataset)}  "
              f"({steps_per_epoch} steps/epoch/rank)")
        print(f"val   loader size: {len(val_loader.dataset)}")
        print(f"test  loader size: {len(test_loader.dataset)}")
        print("Loaders built.")

    # ------------------------------------------------------------------
    # Build OASIS model (feeds ocean_mask_3d as a 3D static var if configured)
    # ------------------------------------------------------------------
    use_small = bool(train_cfg.get("use_small_model", False))
    residual  = bool(getattr(train_cfg, "residual_prediction", False))

    # `sampling_rate < 1` wraps the dataset in one or more torch Subsets, which do not
    # forward attribute access — unwrap to the Era5GlorysZarrDataset that owns the
    # depth levels and the per-depth stats. Needed here (not only for the loss) because
    # the per-level architecture levers index their parameters by depth VALUE.
    _dsobj = train_loader.dataset
    while hasattr(_dsobj, "dataset") and not hasattr(_dsobj, "stats_3d"):
        _dsobj = _dsobj.dataset

    # Architecture levers (all default off — the model is then identical to run 1's).
    arch = cfg.get("oasis_arch", {}) or {}
    arch_flags = dict(
        per_level_gain=bool(arch.get("per_level_gain", False)),
        level_condition=bool(arch.get("level_condition", False)),
        separate_perceiver=list(arch.get("separate_perceiver", []) or []),
        modulation_head=bool(arch.get("modulation_head", False)),
        positive_surf_vars=list(arch.get("positive_surf_vars", []) or []),
        positive_atmos_vars=list(arch.get("positive_atmos_vars", []) or []),
        clamp_at_first_step=bool(arch.get("clamp_at_first_step", False)),
    )
    model = build_oasis_model(xcfg, model_cfg, use_small_model=use_small,
                              residual_prediction=residual,
                              levels=tuple(_dsobj.levels),
                              **arch_flags)
    if is_rank_zero():
        print(f"[model] residual_prediction={residual}"
              + ("  (prediction = x_t + decoder_output; at init this IS persistence)"
                 if residual else "  (predicting the absolute state)"))
        print(describe_oasis_arch(model, **arch_flags))
        print(f"[model] latent_levels={model_cfg.latent_levels} for "
              f"{len(_dsobj.levels)} depth levels")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"OASIS model built — total parameters: {total_params / 1e9:.3f} B")

    # Activation (gradient) checkpointing — recompute encoder/decoder/backbone
    # activations in the backward pass instead of holding them. Main lever that
    # lets the full-global 2041x4320 grid fit 40 GB GPUs (see CLAUDE.md d26).
    if bool(getattr(train_cfg, "activation_checkpointing", True)):
        model.configure_activation_checkpointing()
        if is_rank_zero():
            print("[mem] OASIS activation checkpointing enabled.")

    # Dataset owns normalisation -> disable OASIS internal normalise + protect
    # lat/lon from bf16 rounding.
    _patch_oasis_batch_for_dataset_normalisation(
        disable_norm=bool(getattr(xcfg, "normalise_inputs", True)),
        cast_data_only=bool(getattr(train_cfg, "use_bf16", True)),
    )

    # ------------------------------------------------------------------
    # Inject DeepSpeed WarmupCosineLR (cosine calibrated over the full horizon)
    # ------------------------------------------------------------------
    horizon_epochs = int(getattr(train_cfg, "cosine_horizon_epochs", train_cfg.epochs))
    total_num_steps = max(1, steps_per_epoch * horizon_epochs)
    warmup_frac = float(getattr(train_cfg, "warmup_frac", 0.04))
    warmup_num_steps = max(1, int(round(warmup_frac * total_num_steps)))
    ds_conf = train_cfg.deepspeed.config
    with open_dict(ds_conf):
        ds_conf["scheduler"] = {
            "type": "WarmupCosineLR",
            "params": {
                "total_num_steps": int(total_num_steps),
                "warmup_num_steps": int(warmup_num_steps),
                "warmup_min_ratio": float(getattr(train_cfg, "warmup_min_ratio", 0.0)),
                "cos_min_ratio": float(getattr(train_cfg, "cos_min_ratio", 0.1)),
            },
        }
        # Optional Phase-B memory lever. NB: DeepSpeed optimizer offload needs a
        # DeepSpeedCPUAdam client optimizer; train_with_validation currently builds
        # torch.optim.AdamW, so enabling this alone will NOT offload. Wiring
        # DeepSpeedCPUAdam into train_with_validation is a documented follow-up.
        if bool(getattr(train_cfg, "optimizer_cpu_offload", False)) and is_rank_zero():
            print("[mem][WARN] optimizer_cpu_offload=true requested but not wired "
                  "(needs DeepSpeedCPUAdam in train_with_validation) — ignoring.")
    if is_rank_zero():
        print(f"[sched] WarmupCosineLR: peak_lr={float(train_cfg.lr):.2e}, "
              f"total_num_steps={total_num_steps} "
              f"({horizon_epochs} epoch horizon x {steps_per_epoch} steps/epoch), "
              f"warmup={warmup_num_steps} ({warmup_frac:.1%}), "
              f"cos_min_ratio={float(getattr(train_cfg, 'cos_min_ratio', 0.1))}. "
              f"Running epochs={train_cfg.epochs} "
              f"(~{train_cfg.epochs / horizon_epochs:.0%} of the curve).")

    # ------------------------------------------------------------------
    # Weights & Biases
    # ------------------------------------------------------------------
    wandb_enabled = bool(getattr(cfg, "wandb", {}).get("enabled", True))
    wandb_run = None
    if wandb_enabled and is_rank_zero():
        wandb_project = str(getattr(cfg, "wandb", {}).get("project", "oasis-era5-glorys"))
        wandb_name    = cfg.wandb.run_name
        # Fixed id + resume so every self-resubmit relay hop continues the SAME
        # wandb run -> ONE continuous loss curve across jobs (each hop otherwise
        # does a fresh init = a separate run with the same name). global_step is
        # restored from the checkpoint, so logging continues where it left off.
        wandb_run = wandb.init(project=wandb_project, name=wandb_name,
                               id=wandb_name, resume="allow",
                               config=OmegaConf.to_container(cfg, resolve=True))
        print(f"WandB run started — log dir: {wandb_run.dir}")

    # ------------------------------------------------------------------
    # Loss shaping.
    #
    # `volume_weighting` supplies the cos(lat) cell-area term (and, on its own,
    # a bare dz term for 3D vars -- correct only under POOLED normalisation).
    #
    # `depth_weight_alpha` selects the 3D depth weight under PER-DEPTH
    # normalisation: w_l = [dz_l * sigma_l^2]^alpha, mean-normalised.
    #   alpha = 1  volume-integrated squared PHYSICAL error (AMOC/heat content).
    #              Algebraically identical to pooled normalisation + bare dz --
    #              per-depth normalisation just gives the network a better
    #              conditioned representation of the same objective (deep thetao
    #              spans z +-1 instead of +-0.06). Verified to 2e-16.
    #   alpha = 0  every level equal. Not a physical quantity, but it keeps the
    #              objective off whatever dz*sigma^2 happens to peak at (~156 m).
    # Run 1 uses alpha = 0 for clean attribution against the previous runs.
    #
    # The sigma_l used here is the dataset's OWN per-depth std, so the weight can
    # never drift out of sync with how the targets were normalised.
    # ------------------------------------------------------------------
    alpha = float(getattr(train_cfg, "depth_weight_alpha", 1.0))
    # `_dsobj` (the Era5GlorysZarrDataset that owns the per-depth stats) is unwrapped
    # above, before the model build.
    depth_weights = {
        v: alpha_depth_weight(_dsobj.levels, _dsobj.stats_3d[v]["std"],
                              alpha, torch.device("cpu"), torch.float32)
        for v in _dsobj.var_3d_names
    }
    if bool(getattr(xcfg, "single_depth_stat", False)) and alpha != 1.0:
        raise SystemExit(
            "single_depth_stat=true pools sigma across depth, so the sigma_l^2 "
            "factor in depth_weight_alpha is a constant and alpha stops meaning "
            f"what it says (got alpha={alpha}). Set single_depth_stat=false for "
            "per-depth normalisation, or depth_weight_alpha=1.0."
        )

    loss_kwargs = {
        "volume_weighting": bool(getattr(train_cfg, "volume_weighting", False)),
        "var_weights": (
            OmegaConf.to_container(train_cfg.var_loss_weights, resolve=True)
            if getattr(train_cfg, "var_loss_weights", None) else None
        ),
        "depth_weights": depth_weights,
    }
    if is_rank_zero():
        print(f"[loss] volume_weighting={loss_kwargs['volume_weighting']} "
              f"depth_weight_alpha={alpha} "
              f"single_depth_stat={bool(getattr(xcfg, 'single_depth_stat', False))}")
        print(f"[loss] var_weights={loss_kwargs['var_weights']}")
        _w = depth_weights[_dsobj.var_3d_names[0]]
        print(f"[loss] depth weight ({_dsobj.var_3d_names[0]}, {len(_w)} levels): "
              f"min {_w.min():.4f} max {_w.max():.4f} "
              f"argmax level {int(_w.argmax())} "
              f"({_dsobj.levels[int(_w.argmax())]:.1f} m)")

    # ------------------------------------------------------------------
    # Train (returns only on CLEAN completion of the epoch loop)
    # ------------------------------------------------------------------
    model, best_val, ckpt_dir, ds_engine = train_with_validation(
        train_loader=train_loader,
        val_loader=val_loader,
        model=model,
        epochs=int(train_cfg.epochs),
        val_every=int(train_cfg.val_every),
        log_every=int(train_cfg.get("log_every", 10)),
        lr=float(train_cfg.lr),
        clip_grad=float(train_cfg.clip_grad),
        wandb_run=wandb_run,
        use_bf16=bool(train_cfg.use_bf16),
        ds_train_cfg=train_cfg.deepspeed,
        run_name=cfg.wandb.run_name,
        resume_checkpoint_path=getattr(train_cfg, "resume_checkpoint_path", None),
        warm_start_checkpoint_path=getattr(train_cfg, "warm_start_checkpoint_path", None),
        warm_start_tag=getattr(train_cfg, "warm_start_tag", None),
        validate_only=bool(getattr(train_cfg, "validate_only", False)),
        exclude_vars=xcfg.get("exclude_vars_from_loss", None),
        loss_kwargs=loss_kwargs,
    )
    print(f"Training done — best val loss: {best_val}")

    # ------------------------------------------------------------------
    # DONE sentinel: written ONLY here, after the epoch loop completes cleanly.
    # A walltime kill never reaches this line, so the wrapper resubmits; a clean
    # finish drops DONE and the relay stops. Write before test eval so training
    # completion is recorded even if the (optional) test step has issues.
    # ------------------------------------------------------------------
    if is_rank_zero() and ckpt_dir is not None:
        done_path = Path(ckpt_dir) / "DONE"
        done_path.write_text(
            f"epochs={int(train_cfg.epochs)} best_val={best_val}\n"
        )
        print(f"[relay] wrote completion sentinel: {done_path}")
    if dist.is_initialized():
        dist.barrier()

    # ------------------------------------------------------------------
    # Final test evaluation on the best checkpoint (runs once, at true end).
    # Skipped for LR-tuning trials (skip_test=true): iterating the full test set
    # would add ~30 min/trial and the in-loop val curve is the tuning signal.
    # ------------------------------------------------------------------
    test_metrics = None
    if bool(getattr(train_cfg, "skip_test", False)):
        if is_rank_zero():
            print("[test] skip_test=true — skipping final test evaluation.")
    else:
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
            exclude_vars=xcfg.get("exclude_vars_from_loss", None),
            loss_kwargs=loss_kwargs,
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
