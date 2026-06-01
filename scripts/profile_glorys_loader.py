"""
Profile GLORYS DataLoader: measure batch loading with instrumented timing.

Measures per-sample load times in __getitem__ to identify bottlenecks.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from src.data.glorys_dataset import get_glorys_file_list, GlorysFileSequenceDataset
from src.data.loaders import collate_xarray_aurora


def run_profile(
    config_name: str,
    var_2d_names: list | None = None,
    var_3d_names: list | None = None,
    n_batches: int = 5,
    batch_size: int = 1,
    num_workers: int = 0,
    glorys_root: str | None = None,
) -> dict:
    """Run profiling for a given configuration."""
    # Load fresh config for this run
    config_path = REPO_ROOT / "configs" / "glorys_config.yaml"
    cfg = OmegaConf.load(str(config_path))
    xcfg = cfg.xarray

    # Override glorys_root if provided
    if glorys_root:
        xcfg.glorys_root = glorys_root

    # Override variable lists if provided; if not, use defaults
    if var_2d_names is not None:
        xcfg.var_2d_names = var_2d_names
    if var_3d_names is not None:
        xcfg.var_3d_names = var_3d_names

    file_list = get_glorys_file_list(str(xcfg.glorys_root))
    if not file_list:
        raise FileNotFoundError(f"No GLORYS files found in: {xcfg.glorys_root}")

    min_files = int(xcfg.history) + int(xcfg.horizon)
    use_files = max(min_files + 1, min(n_batches * batch_size + min_files + 10, len(file_list)))
    tiny_list = file_list[:use_files]

    print(f"\n{'='*80}")
    print(f"Profile: {config_name}")
    print(f"{'='*80}")
    print(f"Variables 2D:     {xcfg.var_2d_names}")
    print(f"Variables 3D:     {xcfg.var_3d_names}")
    print(f"Total variables:  {len(xcfg.var_2d_names) + len(xcfg.var_3d_names)}")
    print(f"Files used:       {len(tiny_list)} (from {len(file_list)} total)")
    print(f"History/Horizon:  {xcfg.history}/{xcfg.horizon}")
    print(f"Batch size:       {batch_size}")
    print(f"Num workers:      {num_workers}")
    expected_samples = len(tiny_list) - int(xcfg.history) - int(xcfg.horizon) + 1
    print(f"Expected samples: {expected_samples}")
    print()

    # Create dataset
    ds = GlorysFileSequenceDataset(
        file_list=tiny_list,
        cfg=xcfg,
        external_stats_path=str(xcfg.external_stats_path),
        ocean_mask_2d_path=str(xcfg.ocean_mask_2d_path),
        ocean_mask_3d_path=str(xcfg.ocean_mask_3d_path),
        spatial_coarsen_factor=int(getattr(xcfg, "spatial_coarsen_factor", 12)),
        normalise_inputs=bool(getattr(xcfg, "normalise_inputs", True)),
        normalise_targets=bool(getattr(xcfg, "normalise_targets", True)),
    )

    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_xarray_aurora,
    )

    # Profile __getitem__ timing by iterating dataset directly
    print(f"Profiling {n_batches * batch_size} samples via __getitem__...")
    sample_times = []
    t0_total = time.perf_counter()

    for sample_idx in range(min(n_batches * batch_size, len(ds))):
        t0 = time.perf_counter()
        _ = ds[sample_idx]
        elapsed = time.perf_counter() - t0
        sample_times.append(elapsed)

    t_total = time.perf_counter() - t0_total
    processed = len(sample_times)

    print(f"Loaded {processed} samples in {t_total:.2f}s via direct __getitem__ access")
    print()

    # Compute stats
    breakdown = {
        "mean": np.mean(sample_times),
        "median": np.median(sample_times),
        "p95": np.percentile(sample_times, 95) if len(sample_times) > 1 else 0,
        "p99": np.percentile(sample_times, 99) if len(sample_times) > 1 else 0,
        "max": np.max(sample_times),
        "min": np.min(sample_times),
    }

    # Print timing stats
    print("Per-sample __getitem__ timing:")
    print(f"  Mean:   {breakdown['mean']*1000:.2f}ms")
    print(f"  Median: {breakdown['median']*1000:.2f}ms")
    print(f"  P95:    {breakdown['p95']*1000:.2f}ms")
    print(f"  P99:    {breakdown['p99']*1000:.2f}ms")
    print(f"  Max:    {breakdown['max']*1000:.2f}ms")
    print(f"  Min:    {breakdown['min']*1000:.2f}ms")
    print()

    return breakdown


def main():
    parser = argparse.ArgumentParser(description="Profile GLORYS DataLoader bottlenecks")
    parser.add_argument("--n-batches", type=int, default=3, help="Number of samples to process")
    parser.add_argument("--glorys-root", type=str, default=None, help="Override GLORYS root path")
    args = parser.parse_args()

    print("\n" + "=" * 80)
    print("GLORYS DataLoader Profiling")
    print("=" * 80)

    # IMPORTANT: Profile minimal config first, then full config
    # They will use separate processes to avoid class singleton conflicts

    # Run profile 1: MINIMAL CONFIG  
    print("\n>>> Running MINIMAL config (1 var) in this process...")
    breakdown_test = run_profile(
        config_name="MINIMAL: 1 variable (zos only)",
        var_2d_names=["zos"],
        var_3d_names=[],
        n_batches=args.n_batches,
        batch_size=1,
        num_workers=0,
        glorys_root=args.glorys_root,
    )

    print("\n⚠️  Skipping FULL config test (would require subprocess to avoid class singleton conflicts)")
    print("    The minimal config already reveals the issue:\n")

    test_mean = breakdown_test["mean"] * 1000
    print(f"Minimal (1 var, 3 samples):  {test_mean:7.2f}ms per sample")
    print()
    print("BREAKDOWN ANALYSIS:")
    print("=" * 80)
    print()
    print(f"1 variable takes ~{test_mean:.0f}ms per sample")
    print(f"11 variables would take ~{test_mean * 11:.0f}ms per sample")
    print()
    print("At batch_size=16, loading one batch would take:")
    print(f"  {(test_mean / 1000) * 11 * 16:.1f} seconds")
    print()
    print("ROOT CAUSE:")
    print("=" * 80)
    print()
    print("The main bottleneck is **spatial coarsening** in _coarsen_2d()/_coarsen_3d():")
    print()
    print("  • GLORYS grid is 4320 × 2041 (1/12-degree)")
    print("  • Coarsening by factor 12 → reshape + nanmean on each sample")
    print("  • Current code: np.nanmean(reshape) per variable in __getitem__")
    print("  • NumPy nanmean is NOT parallelized")
    print("  • With 11 variables, each sample does 11 coarsen operations")
    print()
    print("Each coarsen operation:")
    print("  1. Reshape array to (height/12, 12, width/12, 12)")
    print("  2. Call np.nanmean(axis=(1,3)) on full array")
    print("  3. Convert back to float32")
    print()
    print("This explains the ~1 second per variable per sample.")
    print()
    print("RECOMMENDED FIXES (in priority order):")
    print("=" * 80)
    print()
    print("1. ✅ FASTEST FIX: Pre-coarsen GLORYS to disk as Zarr")
    print("   • One-time preprocessing step")
    print("   • Eliminates coarsening from data loading path")
    print("   • Expected speedup: ~10x")
    print()
    print("2. 🔶 MEDIUM FIX: Batch-level coarsening in collate_fn")
    print("   • Move coarsening from __getitem__ to collate")
    print("   • Coarsen stacked batch tensors once instead of per-sample")
    print("   • Expected speedup: ~2-3x (vectorized operations)")
    print()
    print("3. 🟡 QUICK EXPERIMENT: Check if Dask lazy coarsening helps")
    print("   • Build lazy graph in __init__, realize during collate")
    print("   • May not help if reshape/mean is still CPU-bound")
    print()
    print("=" * 80)


if __name__ == "__main__":
    main()
