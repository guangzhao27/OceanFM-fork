from typing import Dict, Tuple, List, Optional
from aurora import Batch, Metadata
import torch
from datetime import datetime, timedelta, timezone
from torch.utils.data import Dataset, DataLoader, Subset
from .dataset import XarrayNextStep, MultiXarrayNextStep, open_xarray, XarrayNextStepFromPath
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
        ds = open_xarray(path, decode_times=False, lat_ascending=False)  # ensure lat is descending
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
            external_stats_path=cfg.external_stats_path,
            ocean_mask_2d_path=cfg.ocean_mask_2d_path,
            ocean_mask_3d_path=cfg.ocean_mask_3d_path,
            normalise_inputs=True,
            normalise_targets=True,
        )
    
    return DataLoader(dataset,
                      batch_size=batch_size,
                      shuffle=True,
                      num_workers=num_workers,
                      pin_memory=True,
                      collate_fn=collate_xarray_aurora)

def build_train_val_test_dataloaders(
    file_paths, 
    cfg, 
    external_stats_path: str, 
    ocean_mask_2d_path: str,
    ocean_mask_3d_path: str,
    batch_size: int = 4,
    num_workers: int = 4,
) -> Dict[str, DataLoader]:
    full_ds = MultiXarrayNextStep(
        file_paths,
        cfg,
        external_stats_path=external_stats_path,
        ocean_mask_2d_path=ocean_mask_2d_path,
        ocean_mask_3d_path=ocean_mask_3d_path,
    )
    train_ds = Subset(full_ds, full_ds.get_split("train"))
    val_ds   = Subset(full_ds, full_ds.get_split("val"))
    test_ds  = Subset(full_ds, full_ds.get_split("test"))
    
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_xarray_aurora
    )
    
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_xarray_aurora
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_xarray_aurora
    )
    
    return {
        'train': train_loader,
        'val': val_loader,
        'test': test_loader
    }

def build_toy_train_test_dataloaders(
    path: Optional[str] = None,
    cfg: XarrayConfig = XarrayConfig(),
    batch_size: int = 4,
    num_workers: int = 4,
    train_ratio: float = 0.1,
    val_ratio: float = 0.15,
    test_ratio: float = 0.75,
    external_stats_2d: Optional[Dict[str, Tuple[float, float]]] = None,
    external_stats_3d: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Dict[str, DataLoader]:
    """
    Build DataLoaders for train, validation, and test sets by splitting
    a single dataset into three continuous time chunks.
    
    Args:
        path: Path to xarray file
        file_paths: List of paths for multi-file dataset
        cfg: XarrayConfig instance
        batch_size: Batch size for all loaders
        num_workers: Number of workers for all loaders
        train_ratio: Ratio of data for training (default: 0.7)
        val_ratio: Ratio of data for validation (default: 0.15)
        test_ratio: Ratio of data for testing (default: 0.15)
        external_stats_2d: External statistics for 2D variables
        external_stats_3d: External statistics for 3D variables
    
    Returns:
        Dictionary containing 'train', 'val', and 'test' DataLoaders
    """
    # assert path is not None, "Either path or file_paths must be provided."
    # assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"
    
    # Load the full dataset
    ds = open_xarray(path, decode_times=False, lat_ascending=False)
    
    # Get total time steps
    total_time_steps = len(ds.time)
    
    # Calculate split indices (continuous chunks)
    train_end = int(total_time_steps * train_ratio)
    val_end = train_end + int(total_time_steps * val_ratio)
    
    # Split dataset into three continuous time chunks
    train_ds = ds.isel(time=slice(0, train_end))
    val_ds = ds.isel(time=slice(train_end, val_end))
    test_ds = ds.isel(time=slice(val_end, None))
    
    print(f"Dataset split:")
    print(f"  Train: {len(train_ds.time)} time steps (indices 0-{train_end-1})")
    print(f"  Val:   {len(val_ds.time)} time steps (indices {train_end}-{val_end-1})")
    print(f"  Test:  {len(test_ds.time)} time steps (indices {val_end}-{total_time_steps-1})")
    
    # Create datasets
    train_dataset = XarrayNextStep(
        train_ds,
        cfg,
        external_stats_2d=external_stats_2d,
        external_stats_3d=external_stats_3d,
    )
    
    val_dataset = XarrayNextStep(
        val_ds,
        cfg,
        external_stats_2d=external_stats_2d,
        external_stats_3d=external_stats_3d,
    )
    
    test_dataset = XarrayNextStep(
        test_ds,
        cfg,
        external_stats_2d=external_stats_2d,
        external_stats_3d=external_stats_3d,
    )
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,  # Shuffle training data
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_xarray_aurora
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,  # Don't shuffle validation
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_xarray_aurora
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,  # Don't shuffle test
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_xarray_aurora
    )
    
    return {
        'train': train_loader,
        'val': val_loader,
        'test': test_loader
    }
