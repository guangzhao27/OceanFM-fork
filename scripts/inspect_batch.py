#!/usr/bin/env python
"""
Script to inspect a batch sample from the data loader.
Useful for checking if data is normalized and understanding data shapes/values.
"""

import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
sys.path.append(str(repo_root))

from omegaconf import OmegaConf
import hydra
from src.data.loaders import build_train_val_test_dataloaders
import torch
import numpy as np

@hydra.main(version_base=None, config_path="../configs", config_name="deepspeed_config")
def inspect_batch(cfg):
    """
    Load a batch from the training data and print detailed statistics.
    """
    xcfg = cfg.xarray
    train_cfg = cfg.training
    data_paths = xcfg.data_paths
    
    print("=" * 80)
    print("BATCH INSPECTION SCRIPT")
    print("=" * 80)
    print(f"\nData paths: {data_paths}")
    print(f"Number of files: {len(data_paths)}")
    
    # Build loaders without distributed setup (single GPU mode)
    print("\nBuilding data loaders...")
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
    
    print(f"Train loader size: {len(train_loader.dataset)}")
    print(f"Val loader size: {len(val_loader.dataset)}")
    print(f"Test loader size: {len(test_loader.dataset)}")
    
    # Get one batch from each
    print("\n" + "=" * 80)
    print("TRAINING BATCH SAMPLE")
    print("=" * 80)
    
    for batch_idx, (batch_in, batch_tgt) in enumerate(train_loader):
        if batch_idx == 0:
            inspect_batch_data(batch_in, "Input", xcfg)
            inspect_batch_data(batch_tgt, "Target", xcfg)
            break
    
    print("\n" + "=" * 80)
    print("VALIDATION BATCH SAMPLE")
    print("=" * 80)
    
    for batch_idx, (batch_in, batch_tgt) in enumerate(val_loader):
        if batch_idx == 0:
            inspect_batch_data(batch_in, "Input", xcfg)
            inspect_batch_data(batch_tgt, "Target", xcfg)
            break
    
    print("\n" + "=" * 80)
    print("TEST BATCH SAMPLE")
    print("=" * 80)
    
    for batch_idx, (batch_in, batch_tgt) in enumerate(test_loader):
        if batch_idx == 0:
            inspect_batch_data(batch_in, "Input", xcfg)
            inspect_batch_data(batch_tgt, "Target", xcfg)
            break


def inspect_batch_data(batch, batch_type, xcfg):
    """
    Print detailed statistics of a batch.
    
    Args:
        batch: Batch object with var_2ds, var_3ds, static_vars, metadata
        batch_type: "Input" or "Target"
        xcfg: Configuration object
    """
    print(f"\n{batch_type} Batch Structure:")
    print(f"  Type: {type(batch)}")
    print(f"  Keys: {batch.__dict__.keys() if hasattr(batch, '__dict__') else 'N/A'}")
    
    # 2D variables
    if hasattr(batch, 'surf_vars'):
        print(f"\n{batch_type} 2D Variables (surf_vars):")
        for var_name, tensor in batch.surf_vars.items():
            print(f"  {var_name}:")
            print(f"    Shape: {tensor.shape}")
            print(f"    Dtype: {tensor.dtype}")
            print(f"    Min: {tensor.min().item():.6f}")
            print(f"    Max: {tensor.max().item():.6f}")
            print(f"    Mean: {tensor.mean().item():.6f}")
            print(f"    Std: {tensor.std().item():.6f}")
            print(f"    NaN count: {torch.isnan(tensor).sum().item()}")
            print(f"    Sample values (first 5): {tensor.flatten()[:5]}")
    
    # 3D variables
    if hasattr(batch, 'atmos_vars'):
        print(f"\n{batch_type} 3D Variables (atmos_vars):")
        for var_name, tensor in batch.atmos_vars.items():
            print(f"  {var_name}:")
            print(f"    Shape: {tensor.shape}")
            print(f"    Dtype: {tensor.dtype}")
            print(f"    Min: {tensor.min().item():.6f}")
            print(f"    Max: {tensor.max().item():.6f}")
            print(f"    Mean: {tensor.mean().item():.6f}")
            print(f"    Std: {tensor.std().item():.6f}")
            print(f"    NaN count: {torch.isnan(tensor).sum().item()}")
            print(f"    Sample values (first 5): {tensor.flatten()[:5]}")
    
    # Static variables
    if hasattr(batch, 'static_vars'):
        print(f"\n{batch_type} Static Variables:")
        for var_name, tensor in batch.static_vars.items():
            print(f"  {var_name}:")
            print(f"    Shape: {tensor.shape}")
            print(f"    Dtype: {tensor.dtype}")
            print(f"    Min: {tensor.min().item():.6f}")
            print(f"    Max: {tensor.max().item():.6f}")
            print(f"    Mean: {tensor.mean().item():.6f}")
            if tensor.numel() > 1:
                print(f"    Std: {tensor.std().item():.6f}")
    
    # Metadata
    if hasattr(batch, 'metadata'):
        print(f"\n{batch_type} Metadata:")
        meta = batch.metadata
        print(f"  Time: {meta.time}")
        print(f"  Atmos levels: {meta.atmos_levels}")
        print(f"  Lat shape: {meta.lat.shape}")
        print(f"  Lon shape: {meta.lon.shape}")
        print(f"  Lat range: [{meta.lat.min().item():.2f}, {meta.lat.max().item():.2f}]")
        print(f"  Lon range: [{meta.lon.min().item():.2f}, {meta.lon.max().item():.2f}]")
    
    print(f"\n{batch_type} Normalization Check:")
    print(f"  All values in [-5, 5] (typical for normalized data)? Check above min/max values")
    print(f"  Mean near 0? {0.1 if hasattr(batch, 'surf_vars') and abs(list(batch.surf_vars.values())[0].mean().item()) < 0.1 else 0}")
    print(f"  Std near 1? Check above std values")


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
    
    inspect_batch()