import sys
from pathlib import Path


repo_root = Path(__file__).resolve().parent.parent
print("Adding repo root to sys.path:", repo_root)
sys.path.append(str(repo_root))

from src.models.aurora_wrappers import build_aurora_model
from src.data.loaders import build_loader_from_xarray
from src.train.aurora_train import train
from configs.xarray_config import XarrayConfig

import numpy as np
def dummy_var_stats(cfg, level_num):
    external_stats_2d = {}
    external_stats_3d = {}
    for var in cfg.var_2d_names:
        external_stats_2d[var] = {"mean": 0.0, "std": 1.0}
    for var in cfg.var_3d_names:
        mean = np.zeros((level_num,),)
        std = np.ones((level_num,),)
        external_stats_3d[var] = {"mean": mean, "std": std}
    
    return external_stats_2d, external_stats_3d

def main():
    cfg = XarrayConfig()
    data_path = '/pscratch/sd/g/gzhao27/OFM/data/combined_ncar_cesm2_omip2_Omon_gr_v20190802_006201-012212.nc'
    level_num = 33  # set according to dataset
    external_stats_2d, external_stats_3d = dummy_var_stats(cfg, level_num)
    
    
    train_loader = build_loader_from_xarray(
        path=data_path,
        cfg=cfg,
        batch_size=2,
        num_workers=1,
        external_stats_2d=external_stats_2d,
        external_stats_3d=external_stats_3d,
    )
    print('loader built.')
    
    model = build_aurora_model(cfg, use_small_model=True)
    print('model built.')

    model = train(
        loader=train_loader,
        model=model,
        steps=11,
        lr=3e-4,
        clip_grad=1.0,
    )
    print('training done.')
    return model 

if __name__ == "__main__":
    main()