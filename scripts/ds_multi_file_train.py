import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
print("Adding repo root to sys.path:", repo_root)
sys.path.append(str(repo_root))
import deepspeed
import time

# removed hydra import; use OmegaConf to load yaml directly
from omegaconf import OmegaConf, DictConfig
import hydra

from src.models.aurora_wrappers import build_aurora_model
from src.data.loaders import (
    build_loader_from_xarray, 
    build_toy_train_test_dataloaders, 
    build_train_val_test_dataloaders, 
    build_single_gpu_loader_from_filepaths,
    )
from src.train.aurora_train import train, train_with_validation,validate, test
# removed: from configs.xarray_config import XarrayConfig
# from aurora.normalisation import locations, scales

from aurora.normalisation import locations as aurora_locations, scales as aurora_scales
from src.models.oasis.normalisation import locations as oasis_locations, scales as oasis_scales

_STATS_TARGETS = [
    (aurora_locations, aurora_scales),
    (oasis_locations, oasis_scales),
]

import numpy as np
import wandb
import torch
import torch.distributed as dist
import os
from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint

def is_rank_zero():
    if not dist.is_initialized():
        return True
    return dist.get_rank() == 0

'''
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
'''

from src.models.oasis.normalisation import locations, scales

# Register stats into OASIS and, if installed, Aurora.
_stats_targets = [(locations, scales)]

try:
    from aurora.normalisation import (
        locations as _aurora_locations,
        scales as _aurora_scales,
    )

    if _aurora_locations is not locations:
        _stats_targets.append(
            (_aurora_locations, _aurora_scales)
        )
except Exception:
    # Aurora not installed
    pass


def _level_key(var: str, level_val):
    """
    Match Aurora's level naming convention.
    """
    try:
        lv = round(float(level_val), 3)
        if lv.is_integer():
            level_str = str(int(lv))
        else:
            level_str = str(lv).replace(".", "_")
    except Exception:
        level_str = str(level_val).replace(".", "_")

    return f"{var}_{level_str}"



# Updated function to work with patch
def aurora_stats_update(var_2d_dict, var_3d_dict, static_dict):

    for _loc, _sc in _stats_targets:

        # 2D variables
        for v, stats in var_2d_dict.items():
            _loc[v] = stats["mean"]
            _sc[v] = stats["std"]

        # 3D variables
        for v, stats in var_3d_dict.items():

            levels = stats["levels"]

            for i, level in enumerate(levels):
                key = _level_key(v, level)

                _loc[key] = stats["mean"][i]
                _sc[key] = stats["std"][i]

        # Static variables
        for v, stats in static_dict.items():
            _loc[v] = stats["mean"]
            _sc[v] = stats["std"]

# Below is a helper function that will work with the way OASIS expects to read statistics from the avg. summary statistics file for ocean levels
#the patch below ensure that Aurora can recognize different depths because we are using soil atmos and ocean datasets with different depth levels. The patch will convert the depth levels to string format so that Aurora can recognize them correctly.
def level_to_str(level):
    return str(int(float(level)))

def load_external_stats_for_aurora(stats_path, cfg):
    import xarray as xr

    summary_ds = xr.open_dataset(stats_path)

    var_2d_dict = {}
    var_3d_dict = {}
    static_dict = {}

    VERTICAL_DIMS = (
        "ocean_depth",
        "pressure",
        "soil_depth",
        "depth",
        "deptht",
        "lev",
        "level",
        "plev",
    )

    # ------------------------------------------------------------------
    # 2D variables
    # ------------------------------------------------------------------

    for v in cfg.var_2d_names:
        mean_var = f"{v}_mean"
        std_var = f"{v}_std"

        if mean_var in summary_ds and std_var in summary_ds:
            var_2d_dict[v] = {
                "mean": float(summary_ds[mean_var].values),
                "std": float(summary_ds[std_var].values),
            }

    # ------------------------------------------------------------------
    # 3D variables
    # ------------------------------------------------------------------

    for v in cfg.var_3d_names:

        mean_var = f"{v}_mean"
        std_var = f"{v}_std"

        if mean_var not in summary_ds or std_var not in summary_ds:
            continue

        mean_da = summary_ds[mean_var]
        std_da = summary_ds[std_var]

        vertical_dim = next(
            (d for d in VERTICAL_DIMS if d in mean_da.dims),
            None,
        )

        if vertical_dim is None:
            raise ValueError(
                f"{mean_var} has no recognized vertical dimension. "
                f"dims={mean_da.dims}"
            )

        levels = summary_ds[vertical_dim].values

        var_3d_dict[v] = {
            "mean": mean_da.values,
            "std": std_da.values,
            "levels": levels,
        }

    if not var_3d_dict:
        raise ValueError(
            "Could not find any 3D statistics in external stats file."
        )

    # ------------------------------------------------------------------
    # Static variables
    # ------------------------------------------------------------------

    for v in getattr(cfg, "static_names", []):
        mean_var = f"{v}_mean"
        std_var = f"{v}_std"

        if mean_var in summary_ds and std_var in summary_ds:
            static_dict[v] = {
                "mean": float(summary_ds[mean_var].values),
                "std": float(summary_ds[std_var].values),
            }

    aurora_stats_update(
        var_2d_dict,
        var_3d_dict,
        static_dict,
    )

    print(f"Loaded external Aurora stats from {stats_path}")

    print("Example Aurora stats keys:")
    for v, stats in var_3d_dict.items():
        print(f"  {v}_{stats['levels'][0]}")
        break

    return var_2d_dict, var_3d_dict
# End patch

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
        


    # aurora_stats_update(external_stats_2d, external_stats_3d, static_stats, levels)
    aurora_stats_update(external_stats_2d, external_stats_3d, static_stats)

    return external_stats_2d, external_stats_3d



@hydra.main(version_base=None, config_path="../configs", config_name="deepspeed_config")
def main(cfg: DictConfig):
    #if is_rank_zero():
    #    print(OmegaConf.to_yaml(cfg))

    # cfg is a DictConfig with sections `xarray` and `aurora_model`
    print(f"Current working directory: {os.getcwd()}")
    xcfg = cfg.xarray
    model_cfg = cfg.model_stages[cfg.aurora_model.stage]
    train_cfg = cfg.training
    
    #added the line below to call the patch!
    load_external_stats_for_aurora(xcfg.external_stats_path, xcfg)

    # data_path = '/pscratch/sd/g/gzhao27/OFM/data/combined_ncar_cesm2_omip2_Omon_gr_v20190802_006201-012212.nc'
    data_paths = xcfg.data_paths
    # [
    #     "/pscratch/sd/g/gzhao27/OFM/data/combined_ncar_cesm2_omip2_Omon_gr_v20190802_006201-012212_2.zarr",
    #     "/pscratch/sd/g/gzhao27/OFM/data/combined_ncar_cesm2_omip2_Omon_gr_v20190802_006201-012212.zarr",
    # ]
    # external_stats_2d, external_stats_3d = dummy_var_stats(xcfg)
    
    deepspeed.init_distributed()
    
    # Set device for this rank to avoid GPU mapping issues
    # Get local rank from environment or from distributed group
    local_rank = int(os.environ.get('LOCAL_RANK', torch.distributed.get_rank() % torch.cuda.device_count()))
    print(f"Rank {dist.get_rank()} using GPU {local_rank}") # TO CHECK
    
    # test and val loaders with batch size 1
    loaders = build_train_val_test_dataloaders(
        file_paths=data_paths,
        xcfg=xcfg,
        use_deepspeed=train_cfg.deepspeed.enabled,
        external_stats_path=xcfg.external_stats_path,
        ocean_mask_2d_path=xcfg.ocean_mask_2d_path,
        ocean_mask_3d_path=xcfg.ocean_mask_3d_path,
        batch_size=train_cfg.batch_size,
        num_workers=0,
        sampling_rate=float(getattr(train_cfg, 'sampling_rate', 1.0)),
    )
    train_loader = loaders['train']
    val_loader = loaders['val']
    test_loader = loaders['test']
    if is_rank_zero():
        print(f"train loader size: {len(train_loader.dataset)}")
        print(f"val loader size: {len(val_loader.dataset)}")
        print(f"test loader size: {len(test_loader.dataset)}")
        print('loader built.')
        sample_in, sample_tgt = next(iter(train_loader))
        print(
            "Runtime batch class (input):",
            f"{sample_in.__class__.__module__}.{sample_in.__class__.__name__}",
        )
        print(
            "Runtime batch class (target):",
            f"{sample_tgt.__class__.__module__}.{sample_tgt.__class__.__name__}",
        )
        print(
            "Runtime metadata class:",
            f"{sample_in.metadata.__class__.__module__}.{sample_in.metadata.__class__.__name__}",
            "packed_3d_pre_normalised=",
            bool(getattr(sample_in.metadata, "packed_3d_pre_normalised", False)),
        )
    
    # pass aurora model config to builder
    use_small = train_cfg.get('use_small_model', True)
    model = build_aurora_model(xcfg, model_cfg, use_small_model=use_small)
    if is_rank_zero():
        print(
            "Runtime model class:",
            f"{model.__class__.__module__}.{model.__class__.__name__}",
        )
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"model built, Total parameters: {total_params/1e9:.2f} b")



    # Initialize wandb run based on config flag
    wandb_enabled = bool(getattr(cfg, 'wandb', {}).get('enabled', True))
    wandb_run = None
    if wandb_enabled and is_rank_zero():
        wandb_project = str(getattr(cfg, 'wandb', {}).get('project', 'aurora-training'))
        wandb_name = cfg.wandb.run_name

        print("Before wandb.init()")
        t0 = time.time()
        wandb_run = wandb.init(project=wandb_project, name=wandb_name)
        print(f"After wandb.init() ({time.time() - t0:.1f}s)")

        print(f"WandB starting running")
        log_dir = wandb_run.dir
        print(f"  Log Path: {log_dir}")
    
    model, best_val, ckpt_dir, ds_engine = train_with_validation(
        train_loader=train_loader,
        val_loader=val_loader,
        model=model,
        epochs=train_cfg.epochs,
        max_steps=getattr(train_cfg, 'max_steps', None),
        val_every=train_cfg.val_every,
        log_every=train_cfg.get('log_every', 10),  # Default to 10 if not specified
        lr=train_cfg.lr,
        clip_grad=train_cfg.clip_grad,
        wandb_run=wandb_run,
        use_bf16=train_cfg.use_bf16,
        ds_train_cfg=train_cfg.deepspeed,
        run_name=cfg.wandb.run_name,
        resume_checkpoint_path=getattr(train_cfg, 'resume_checkpoint_path', None),
        validate_only=getattr(train_cfg, 'validate_only', False),
        exclude_vars=xcfg.get('exclude_vars_from_loss', None),
        lr_scheduler_cfg=train_cfg.get('lr_scheduler', None),
    )
    print('training done. best val loss:', best_val)
    if ckpt_dir and is_rank_zero():
        # sd = get_fp32_state_dict_from_zero_checkpoint(checkpoint_dir, tag=f"global_step{global_step}")
        # torch.save(sd, "/path/to/consolidated_fp32.pt")
        print(f"Best checkpoint saved at: {ckpt_dir}")

    # Load best model for testing - synchronize across all ranks
    if is_rank_zero():
        print('Loading best checkpoint for testing...')
    
    # All ranks load the checkpoint (DeepSpeed handles distributed loading)
    ds_engine.load_checkpoint(ckpt_dir, tag="best_model")
    
    # Synchronize all processes
    if dist.is_initialized():
        dist.barrier() # TO CHECK
    
    if is_rank_zero():
        print('Starting test evaluation...')
    
    test_metrics = validate(
        loader=test_loader, # TO CHECK: use train_loader for test?
        model=model,
        device="cuda",
        wandb_run=wandb_run,
        use_bf16=True,
        final_test=True,
        save_predictions=getattr(train_cfg, 'validate_only', False),
        ds_engine=ds_engine,
    )
    print(f"Test metrics: {test_metrics}")
    
    # if is_rank_zero():
        
        
    #     try:
    #         if best_ckpt:
    #             model.load_state_dict(torch.load(best_ckpt))
    #             print('Loaded best model for testing')
    #         else:
    #             print('Warning: No best checkpoint path returned; using final model state.')
    #     except Exception as e:
    #         print(f'Warning: Could not load best model: {e}. Using final model state.')

    # Run test evaluation
    # if is_rank_zero():
    #     print('Starting test evaluation...')
    #     test_metrics = validate(
    #         loader=test_loader,
    #         model=model,
    #         device="cuda",
    #         wandb_run=wandb_run,
    #         use_bf16=True,
    #         final_test=True,
    #         save_predictions=False
    #     )

    #     print(f"Test metrics: {test_metrics}")
        
    heldout_test_path = xcfg.heldout_test_path
    if heldout_test_path:
        if is_rank_zero():
            print(f"Starting held-out test evaluation on {heldout_test_path}...")
        
        # heldout_loader = build_single_gpu_loader_from_filepaths( #build single loader
        #     file_path=heldout_test_path,
        #     xcfg=xcfg,
        #     batch_size=1,
        #     ocean_mask_2d_path=xcfg.ocean_mask_2d_path,
        #     ocean_mask_3d_path=xcfg.ocean_mask_3d_path,
        #     shuffle=False,
        #     num_workers=0,
        # )
        heldout_loader = build_train_val_test_dataloaders(
            file_paths = heldout_test_path,
            xcfg=xcfg,
            use_deepspeed=train_cfg.deepspeed.enabled,
            external_stats_path=xcfg.external_stats_path,
            ocean_mask_2d_path=xcfg.ocean_mask_2d_path,
            ocean_mask_3d_path=xcfg.ocean_mask_3d_path,
            batch_size=train_cfg.batch_size,
            num_workers=0,
        )['test'] # TO CHECK: use 'train' split for heldout test?
        heldout_test_metrics = validate(
            loader=heldout_loader,
            model=model,
            device="cuda",
            wandb_run=wandb_run,
            use_bf16=True,
            save_predictions=getattr(train_cfg, 'validate_only', False),
            final_test=True,
            hold_out=True,
            ds_engine=ds_engine,
        )
        if is_rank_zero():
            print(f"Held-out Test metrics: {heldout_test_metrics}")
    
    if wandb_enabled and is_rank_zero():
        wandb.finish()

    if is_rank_zero():
        return model, test_metrics
    else:
        return

if __name__ == "__main__":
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
