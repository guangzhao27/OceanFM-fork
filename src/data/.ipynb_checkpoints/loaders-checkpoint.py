from typing import Dict, Tuple, List, Optional
from aurora import Batch, Metadata
import torch
from datetime import datetime, timedelta, timezone
from torch.utils.data import Dataset, DataLoader
from .dataset import XarrayNextStep, MultiXarrayNextStep
from configs.xarray_config import XarrayConfig
import xarray as xr

def collate_xarray_aurora(batch: List[Tuple[dict, dict]]) -> Tuple[Batch, Batch]:
    def stack_side(side_dicts: List[dict]) -> Batch:
        # stack each tensor along batch dim; assume same keys per sample
        # 1) surf / atmos
        def stack_var_dict(list_of_var_dicts: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
            keys = list(list_of_var_dicts[0].keys())
            out = {}
            for k in keys:
                tensors = [d[k] for d in list_of_var_dicts]
                out[k] = torch.cat(tensors, dim=0)  # concat B
            return out

        surf_stacked  = stack_var_dict([d["var_2ds"]  for d in side_dicts])
        atmos_stacked = stack_var_dict([d["var_3ds"] for d in side_dicts])
        static_vars   = side_dicts[0]["static_vars"]    # identical across batch
        
        
        # change time of days to datetime objects
        times = []
        for d in side_dicts:
            days = d["metadata"]["time"][0]
            print(days)
            t = timedelta(days=days) + datetime(1958, 1, 1, tzinfo=timezone.utc)
            times.append(t)

        lat = side_dicts[0]["metadata"]["lat"]
        lon = side_dicts[0]["metadata"]["lon"]
        levels = tuple(side_dicts[0]["metadata"]["levels"])

        meta = Metadata(
            lat=lat,
            lon=lon,
            time=tuple(times),               
            atmos_levels=levels,
        )
        return Batch(surf_vars=surf_stacked, atmos_vars=atmos_stacked,
                     static_vars=static_vars, metadata=meta)

    ins  = [b[0] for b in batch]
    tgts = [b[1] for b in batch]
    return stack_side(ins), stack_side(tgts)

# --------- Usage example ---------

def build_loader_from_xarray(
    path: str,
    cfg: XarrayConfig = XarrayConfig(),
    file_paths: Optional[List[str]] = None, 
    batch_size: int = 4,
    num_workers: int = 4,
    external_stats_2d: Optional[Dict[str, Tuple[float, float]]] = None,
    external_stats_3d: Optional[Dict[str, Tuple[float, float]]] = None,
) -> DataLoader:
    assert path is not None or file_paths is not None, "Either path or file_paths must be provided."
    if path:
        # Open lazily with chunks to keep IO efficient
        ds = xr.open_dataset(path, decode_times=False)
        ds = ds.sortby("lat", ascending=False)
        dataset = XarrayNextStep(
            ds, 
            cfg, 
            external_stats_2d=external_stats_2d, 
            external_stats_3d=external_stats_3d,
            )
    else:
        dataset = MultiXarrayNextStep(
            file_paths,
            cfg,
            external_stats_2d=external_stats_2d,
            external_stats_3d=external_stats_3d,
        )
    
    return DataLoader(dataset,
                      batch_size=batch_size,
                      shuffle=True,
                      num_workers=num_workers,
                      pin_memory=True,
                      collate_fn=collate_xarray_aurora)