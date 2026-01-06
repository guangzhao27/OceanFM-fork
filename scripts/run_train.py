import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
print("Adding repo root to sys.path:", repo_root)
sys.path.append(str(repo_root))

# removed hydra import; use OmegaConf to load yaml directly
from omegaconf import OmegaConf, DictConfig

from src.models.aurora_wrappers import build_aurora_model
from src.data.loaders import build_loader_from_xarray
from src.train.aurora_train import train, train_with_validation
# removed: from configs.xarray_config import XarrayConfig
from aurora.normalisation import locations, scales
import numpy as np
import wandb
import torch

def aurora_stats_update(var_2d_dict, var_3d_dict, static_dict, levels):
    for v in var_2d_dict:
        locations[v] = var_2d_dict[v]['mean']
        scales[v] = var_2d_dict[v]['std']
    for v in var_3d_dict:
        for i, l in enumerate(levels):
            locations[f'{v}_{l}'] = var_3d_dict[v]['mean'][i]
            scales[f'{v}_{l}'] = var_3d_dict[v]['std'][i]
    for v in static_dict:
        locations[v] = static_dict[v]['mean']
        scales[v] = static_dict[v]['std']
    return

def dummy_var_stats(cfg):
    levels = [0, 10, 20, 30, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500, 600,
    700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1750, 2000, 2500,
    3000, 3500, 4000, 4500, 5000, 5500
    ]
    level_num = len(levels)
    external_stats_2d = {}
    external_stats_3d = {}
    static_stats = {}
    for var in cfg.var_2d_names:
        external_stats_2d[var] = {"mean": 0.0, "std": 1.0}
    for var in cfg.var_3d_names:
        mean = np.zeros((level_num,),)
        std = np.ones((level_num,),)
        external_stats_3d[var] = {"mean": mean, "std": std}
    for var in cfg.static_names:
        static_stats[var] = {"mean": 0.0, "std": 1.0}
        


    aurora_stats_update(external_stats_2d, external_stats_3d, static_stats, levels)

    return external_stats_2d, external_stats_3d



def main(cfg: DictConfig):
    # cfg is a DictConfig with sections `xarray` and `aurora_model`
    xcfg = cfg.xarray
    model_cfg = cfg.aurora_model
    train_cfg = cfg.training

    data_path = '/pscratch/sd/g/gzhao27/OFM/data/combined_ncar_cesm2_omip2_Omon_gr_v20190802_006201-012212.nc'
    file_paths = [data_path]
    external_stats_2d, external_stats_3d = dummy_var_stats(xcfg)
    
    train_loader = build_loader_from_xarray(
        path=None,
        file_paths=file_paths,
        xcfg=xcfg,
        batch_size=2,
        num_workers=1,
        external_stats_2d=external_stats_2d,
        external_stats_3d=external_stats_3d,
    )
    print('loader built.')
    
    # pass aurora model config to builder
    model = build_aurora_model(xcfg, model_cfg, use_small_model=True)
    print('model built.')

    # Initialize wandb run and config if enabled
    wandb_enabled = bool(getattr(cfg, 'wandb', {}).get('enabled', True))
    wandb_run = None
    if wandb_enabled:
        wandb_project = str(getattr(cfg, 'wandb', {}).get('project', 'aurora-training'))
        wandb_name = str(getattr(cfg, 'wandb', {}).get('name', 'run_train'))
        wandb_run = wandb.init(project=wandb_project, name=wandb_name)

    model = train(
        loader=train_loader,
        model=model,
        steps=11,
        lr=3e-4,
        clip_grad=1.0,
        wandb_run=wandb_run,
        use_bf16=train_cfg.use_bf16,
    )
    print('training done.')

    if wandb_enabled:
        try:
            wandb.finish()
        except Exception:
            pass

    return model 

# replace plain __main__ entry with Hydra-decorated main
if __name__ == "__main__":
    import sys
    
    # Filter out DeepSpeed-specific arguments
    filtered_args = []
    i = 0
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg.startswith('--local_rank'):
            i += 1
            if '=' not in arg and i < len(sys.argv) and not sys.argv[i].startswith('--'):
                i += 1
        else:
            filtered_args.append(arg)
            i += 1
    sys.argv = filtered_args
    
    # load config.yaml directly (no hydra decorator/wrapper)
    cfg_path = repo_root / "configs" / "config.yaml"
    cfg = OmegaConf.load(str(cfg_path))
    main(cfg)