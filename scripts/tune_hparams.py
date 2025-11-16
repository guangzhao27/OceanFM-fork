import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
print("Adding repo root to sys.path:", repo_root)
sys.path.append(str(repo_root))

from typing import Dict, Any
from omegaconf import OmegaConf, DictConfig
import hydra

import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner, NopPruner

from src.models.aurora_wrappers import build_aurora_model
from src.data.loaders import build_toy_train_test_dataloaders
from src.train.aurora_train import train_with_validation

from aurora.normalisation import locations, scales
import numpy as np
import torch
import wandb


def aurora_stats_update(var_2d_dict, var_3d_dict, levels):
    for v in var_2d_dict:
        locations[v] = var_2d_dict[v]['mean']
        scales[v] = var_2d_dict[v]['std']
    for v in var_3d_dict:
        for i, l in enumerate(levels):
            locations[f'{v}_{l}'] = var_3d_dict[v]['mean'][i]
            scales[f'{v}_{l}'] = var_3d_dict[v]['std'][i]
    locations['sea_mask'] = 0.0
    scales['sea_mask'] = 1.0
    return


def dummy_var_stats(cfg):
    levels = [0, 10, 20, 30, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500, 600,
    700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1750, 2000, 2500,
    3000, 3500, 4000, 4500, 5000, 5500
    ]
    level_num = len(levels)
    external_stats_2d = {}
    external_stats_3d = {}
    for var in cfg.var_2d_names:
        external_stats_2d[var] = {"mean": 0.0, "std": 1.0}
    for var in cfg.var_3d_names:
        mean = np.zeros((level_num,),)
        std = np.ones((level_num,),)
        external_stats_3d[var] = {"mean": mean, "std": std}
    aurora_stats_update(external_stats_2d, external_stats_3d, levels)
    return external_stats_2d, external_stats_3d


def suggest_from_space(trial: optuna.Trial, space: Dict[str, Any]) -> Dict[str, Any]:
    params: Dict[str, Any] = {}
    for name, spec in space.items():
        t = spec.get('type', 'float')
        if t == 'float':
            low = spec['low']; high = spec['high']
            log = bool(spec.get('log', False))
            params[name] = trial.suggest_float(name, low, high, log=log)
        elif t == 'int':
            if 'choices' in spec:
                params[name] = trial.suggest_categorical(name, spec['choices'])
            else:
                low = int(spec['low']); high = int(spec['high'])
                step = int(spec.get('step', 1))
                params[name] = trial.suggest_int(name, low, high, step=step)
        elif t == 'categorical':
            params[name] = trial.suggest_categorical(name, spec['choices'])
        else:
            raise ValueError(f"Unknown type in search space for {name}: {t}")
    return params


def build_data(cfg: DictConfig, batch_size: int, num_workers: int):
    xcfg = cfg.xarray
    data_path = str(repo_root / 'data' / 'combined_ncar_cesm2_omip2_Omon_gr_v20190802_006201-012212.nc')
    external_stats_2d, external_stats_3d = dummy_var_stats(xcfg)
    loaders = build_toy_train_test_dataloaders(
        path=data_path,
        cfg=xcfg,
        batch_size=batch_size,
        num_workers=num_workers,
        external_stats_2d=external_stats_2d,
        external_stats_3d=external_stats_3d,
    )
    return loaders


def objective_builder(cfg: DictConfig):
    tune_cfg = cfg.tuning
    space = tune_cfg.space

    def objective(trial: optuna.Trial) -> float:
        # Suggest hyperparams
        params = suggest_from_space(trial, space)

        # Disable wandb for trials
        wandb_run = None
        try:
            wandb.require("service")  # ensure offline/no-op
        except Exception:
            pass

        batch_size = int(params.get('batch_size', cfg.training.batch_size))
        clip_grad = float(params.get('clip_grad', cfg.training.clip_grad))
        lr = float(params.get('lr', cfg.training.lr))
        steps = int(cfg.training.steps)
        val_every = int(cfg.training.val_every)

        loaders = build_data(cfg, batch_size=batch_size, num_workers=cfg.training.num_workers)
        train_loader = loaders['train']
        val_loader = loaders['val']

        # Always use the small model for speed during tuning
        model = build_aurora_model(cfg.xarray, cfg.aurora_model, use_small_model=True)

        # Train and get best validation loss
        model, best_val, _ = train_with_validation(
            train_loader=train_loader,
            val_loader=val_loader,
            model=model,
            steps=steps,
            val_every=val_every,
            lr=lr,
            clip_grad=clip_grad,
            wandb_run=wandb_run,
            use_bf16=cfg.training.use_bf16,
            ds_cfg=cfg.training.get('deepspeed', None),
        )

        # Report to Optuna (minimize loss)
        return float(best_val if np.isfinite(best_val) else np.inf)

    return objective


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    # Sampler and pruner
    direction = cfg.tuning.direction if 'tuning' in cfg and 'direction' in cfg.tuning else 'minimize'
    sampler_name = cfg.tuning.get('sampler', 'tpe')
    pruner_name = cfg.tuning.get('pruner', 'median')

    sampler = TPESampler(seed=42) if sampler_name == 'tpe' else optuna.samplers.RandomSampler(seed=42)
    pruner = MedianPruner() if pruner_name == 'median' else NopPruner()

    study = optuna.create_study(direction=direction, sampler=sampler, pruner=pruner)
    objective = objective_builder(cfg)
    study.optimize(objective, n_trials=int(cfg.tuning.n_trials))

    best = study.best_trial
    print("Best trial:")
    print(f"  value: {best.value}")
    print("  params:")
    for k, v in best.params.items():
        print(f"    {k}: {v}")

    # Save best params next to config
    best_out = {"best_params": best.params, "best_value": best.value}
    out_path = repo_root / 'configs' / 'best_hparams.yaml'
    OmegaConf.save(config=OmegaConf.create(best_out), f=str(out_path))
    print(f"Saved best hyperparameters to {out_path}")


if __name__ == '__main__':
    import sys
    
    # Filter out DeepSpeed-specific arguments that Hydra doesn't recognize
    filtered_args = []
    i = 0
    while i < len(sys.argv):
        arg = sys.argv[i]
        # Skip --local_rank and similar DeepSpeed arguments
        if arg.startswith('--local_rank'):
            i += 1  # Skip this argument
            # If it's --local_rank=N format, we're done
            # If it's --local_rank N format, skip the next arg too
            if '=' not in arg and i < len(sys.argv) and not sys.argv[i].startswith('--'):
                i += 1
        else:
            filtered_args.append(arg)
            i += 1
    
    # Replace sys.argv with filtered arguments
    sys.argv = filtered_args
    
    main()

