import sys
from pathlib import Path



repo_root = Path(__file__).resolve().parent.parent
print("Adding repo root to sys.path:", repo_root)
sys.path.append(str(repo_root))
from src.train.aurora_train import validate
import deepspeed
import hydra
from omegaconf import OmegaConf, DictConfig
import numpy as np
import torch
import os

from src.models.aurora_wrappers import build_aurora_model
from src.data.loaders import build_toy_train_test_dataloaders, build_train_val_test_dataloaders, build_train_val_test_from_xarray, collate_xarray_aurora
from aurora.normalisation import locations, scales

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



@hydra.main(version_base=None, config_path="../configs", config_name="deepspeed_config")
def main(cfg: DictConfig):
    # cfg is a DictConfig with sections `xarray` and `aurora_model`
    print(f"Current working directory: {os.getcwd()}")
    xcfg = cfg.xarray
    model_cfg = cfg.model_stages[cfg.aurora_model.stage]
    train_cfg = cfg.training

    data_path = '/pscratch/sd/g/gzhao27/OFM/data/combined_ncar_cesm2_omip2_Omon_gr_v20190802_006201-012212.nc'
    data_paths = [
        "/pscratch/sd/g/gzhao27/OFM/data/combined_ncar_cesm2_omip2_Omon_gr_v20190802_006201-012212_2.zarr",
        "/pscratch/sd/g/gzhao27/OFM/data/combined_ncar_cesm2_omip2_Omon_gr_v20190802_006201-012212.zarr",
    ]
    external_stats_2d, external_stats_3d = dummy_var_stats(xcfg)
    deepspeed.init_distributed()
    # datasets = build_train_val_test_from_xarray(
    #     path = data_path,
    #     xcfg = xcfg,
    #     external_stats_2d=external_stats_2d,
    #     external_stats_3d=external_stats_3d,
    # )
    # train_dataset = datasets["train"]
    # val_dataset = datasets["val"]
    # test_dataset = datasets["test"]
    # from torch.utils.data import Dataset, DataLoader
    # train_loader = DataLoader(
    #     train_dataset,
    #     batch_size=1,
    #     shuffle=True,
    #     num_workers=0,
    #     collate_fn=collate_xarray_aurora,
    # )
    
    loaders = build_train_val_test_dataloaders(
        file_paths=data_paths,
        xcfg=xcfg,
        use_deepspeed=train_cfg.deepspeed.enabled,
        external_stats_path=xcfg.external_stats_path,
        ocean_mask_2d_path=xcfg.ocean_mask_2d_path,
        ocean_mask_3d_path=xcfg.ocean_mask_3d_path,
        batch_size=1,
        num_workers=0,
    )
    train_loader = loaders['train']
    val_loader = loaders['val']
    test_loader = loaders['test']
    print('loader built.')
    
    # loaders = build_toy_train_test_dataloaders(
    #     path=data_path,
    #     xcfg=xcfg,
    #     train_cfg=train_cfg,
    #     external_stats_2d=external_stats_2d,
    #     external_stats_3d=external_stats_3d,
    # )
    # train_loader = loaders['train']
    # val_loader = loaders['val']
    # test_loader = loaders['test']
    print('loader built.')

    model = build_aurora_model(xcfg, model_cfg, use_small_model=False)

    ds_train_cfg = train_cfg.deepspeed
    ds_config = OmegaConf.to_container(ds_train_cfg.config, resolve=True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.05)
    ds_engine, opt, _, _ = deepspeed.initialize(
        model=model,
        optimizer=opt,
        model_parameters=model.parameters(),
        config=ds_config,
    )
    print("Initialized DeepSpeed engine.")
    
    for epoch in range(2):
        train_loader.sampler.set_epoch(epoch)
        for i, (batch_in, batch_tgt) in enumerate(train_loader):
            
            global_rank = ds_engine.global_rank
            print(f"[Global Rank {global_rank}] meta data at batch {i}: {batch_in.metadata.time}")
        
    # val_metrics = validate(
    #     loader=val_loader,
    #     model=model,
    #     device='cuda',
    #     wandb_run=None,
    #     use_bf16=False,
    #     step=0
    # )
            
if __name__ == "__main__":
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