from __future__ import annotations

import dataclasses
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from src.finetune import (
    build_finetune_dataloaders,
    build_regional_finetuning_model,
    load_finetuning_task_config,
)
from src.finetune.train import train_finetuning_model
from src.models.oasis import OASISPretrained, OASISSmallPretrained


def _build_surface_only_oasis(cfg: DictConfig, task_cfg):
    model_cfg = cfg.model_stages[cfg.aurora_model.stage]
    surf_vars = tuple(task_cfg.input_variables)
    common_kwargs = dict(
        surf_vars=surf_vars,
        atmos_vars=tuple(),
        static_vars=tuple(),
        static3d_vars=tuple(),
        encoder_depths=model_cfg.encoder_depths,
        encoder_num_heads=model_cfg.encoder_num_heads,
        decoder_depths=model_cfg.decoder_depths,
        decoder_num_heads=model_cfg.decoder_num_heads,
        latent_levels=model_cfg.latent_levels,
        patch_size=model_cfg.patch_size,
        embed_dim=model_cfg.embed_dim,
        num_heads=model_cfg.num_heads,
        bf16_mode=bool(model_cfg.bf_16_mode),
        max_history_size=max(int(model_cfg.max_history_size), int(task_cfg.history)),
    )
    if bool(getattr(cfg.training, "use_small_model", False)):
        return OASISSmallPretrained(**common_kwargs)
    return OASISPretrained(**common_kwargs)


@hydra.main(version_base=None, config_path="configs", config_name="deepspeed_config")
def main(cfg: DictConfig) -> None:
    if not bool(cfg.finetuning.enabled):
        raise ValueError("This entrypoint only supports finetuning.enabled=true. Use scripts/ds_oasis_train.py for the full-field training path.")
    if not cfg.finetuning.task:
        raise ValueError("finetuning.task must be set to one of: nino34_sst, north_america_psl, north_america_pr (or legacy north_america_precipitation)")

    task_dir = Path(cfg.finetuning.task_config_dir)
    task_cfg = load_finetuning_task_config(str(cfg.finetuning.task), task_dir)
    if getattr(cfg.finetuning, "target_mask_override", None):
        task_cfg = dataclasses.replace(task_cfg, target_mask=str(cfg.finetuning.target_mask_override))

    if int(len(task_cfg.target_variables)) != 1:
        raise ValueError(f"Fine-tuning task '{task_cfg.name}' must define exactly one target variable.")
    if int(task_cfg.output_channels) != 1:
        raise ValueError(f"Fine-tuning task '{task_cfg.name}' must define output_channels=1.")

    loaders, dataset = build_finetune_dataloaders(
        list(cfg.xarray.data_paths),
        cfg.xarray,
        task_cfg,
        batch_size=int(cfg.training.batch_size),
        num_workers=int(cfg.training.num_workers),
    )
    probe_sample = dataset.single_datasets[0][0]
    target_height = int(probe_sample["targets"].shape[-2])
    target_width = int(probe_sample["targets"].shape[-1])

    oasis_model = _build_surface_only_oasis(cfg, task_cfg)
    model = build_regional_finetuning_model(
        oasis_model,
        task_name=task_cfg.name,
        target_variable=task_cfg.target_variable,
        target_height=target_height,
        target_width=target_width,
        num_leads=int(cfg.finetuning.head.num_leads),
        dropout=float(cfg.finetuning.head.dropout),
    )
    if bool(getattr(cfg.finetuning, "freeze_backbone", True)):
        model.freeze_backbone()

    target_stats = dataset.single_datasets[0].stats_2d.get(task_cfg.target_variable, {"mean": 0.0, "std": 1.0})
    results = train_finetuning_model(
        model,
        loaders,
        cfg,
        task_cfg,
        target_stats,
        normalise_targets=bool(getattr(cfg.xarray, "normalise_targets", True)),
    )
    print(OmegaConf.to_yaml(cfg))
    print(results)


if __name__ == "__main__":
    main()