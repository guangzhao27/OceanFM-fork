#!/usr/bin/env python3
"""
Compute normalization statistics from a subset of ERA5+GLORYS yearly zarr files.

Loading all years to compute stats is unnecessary and expensive.  Sampling
every ~10 years gives a representative estimate.  Default sample: 1993, 2003, 2013.

Output NetCDF schema (compatible with load_external_stats_from_summary):
  - 2D variables: {var}_mean (scalar), {var}_std (scalar)
  - 3D variables: {var}_mean (depth,), {var}_std (depth,)
  - Coordinate:   depth

Example:
    python data_processing/build_era5_glorys_stats.py \
      --zarr_dir /global/cfs/cdirs/m4259/OFM/ERA5_GLORY \
      --sample_years 1993 2003 2013 \
      --output /global/cfs/cdirs/m4259/OFM/ERA5_GLORY/era5_glorys_stats.nc \
      --overwrite
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List

import numpy as np
import xarray as xr

EPS: float = 1e-8
ERA5_VARIABLES = ("d2m", "ro", "ssrd", "strd", "t2m", "tp", "u10", "v10")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build ERA5+GLORYS normalization stats.")
    parser.add_argument("--zarr_dir", type=str, required=True,
                        help="Directory containing era5_glorys_YYYY.zarr files.")
    parser.add_argument("--sample_years", type=int, nargs="+", default=[1993, 2003, 2013],
                        help="Years to sample for statistics computation.")
    parser.add_argument("--zarr_pattern", type=str, default="era5_glorys_{year}.zarr",
                        help="Zarr filename pattern; {year} is replaced.")
    parser.add_argument("--output", type=str, required=True,
                        help="Output NetCDF path for stats file.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_sample_zarrs(zarr_dir: str, sample_years: List[int], pattern: str) -> xr.Dataset:
    """Open sampled year zarrs and concatenate along time."""
    paths = []
    for year in sorted(sample_years):
        p = Path(zarr_dir) / pattern.format(year=year)
        if not p.exists():
            raise FileNotFoundError(f"Zarr not found for year {year}: {p}")
        paths.append(str(p))
        print(f"[INFO] Including year {year}: {p}")

    datasets = [xr.open_zarr(p) for p in paths]
    combined = xr.concat(datasets, dim="time")
    return combined


def compute_stats(ds: xr.Dataset) -> xr.Dataset:
    """
    For each data variable compute mean and std, reducing over (time, lat, lon).
    3D variables (time, depth, lat, lon) retain the depth dimension.
    """
    print(f"[INFO] Dataset time length: {len(ds.time)} days across {len(set(ds.time.dt.year.values))} years")

    mean_vars = {}
    std_vars  = {}

    for var_name, da in ds.data_vars.items():
        dims = set(da.dims)
        if not {"time", "lat", "lon"}.issubset(dims):
            print(f"[SKIP] {var_name}: dims {da.dims} missing time/lat/lon")
            continue

        reduce_dims = ["time", "lat", "lon"]
        print(f"[STAT] Computing {var_name} {da.dims} ...", end=" ", flush=True)

        mean_da = da.mean(dim=reduce_dims).compute().astype(np.float32)
        std_da  = da.std(dim=reduce_dims).compute().astype(np.float32)
        std_da  = xr.where(std_da < EPS, EPS, std_da).astype(np.float32)

        mean_vars[f"{var_name}_mean"] = mean_da
        std_vars[f"{var_name}_std"]   = std_da
        print("done")

    out = xr.Dataset({**mean_vars, **std_vars})
    out.attrs["description"] = (
        "ERA5+GLORYS normalization statistics computed from sampled years"
    )
    return out


def main() -> None:
    args = parse_args()

    if os.path.exists(args.output):
        if args.overwrite:
            os.remove(args.output)
            print(f"[INFO] Removed existing stats file: {args.output}")
        else:
            raise FileExistsError(f"Output exists: {args.output}; use --overwrite.")

    print(f"[INFO] Loading sample years: {args.sample_years}")
    ds = load_sample_zarrs(args.zarr_dir, args.sample_years, args.zarr_pattern)

    stats = compute_stats(ds)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    stats.to_netcdf(args.output)
    print(f"[INFO] Stats written to: {args.output}")
    print(f"[INFO] Variables in stats file: {list(stats.data_vars)}")

    for ds_year in getattr(ds, "_file_obj", []):
        try:
            ds_year.close()
        except Exception:
            pass
    ds.close()
    stats.close()
    print("[INFO] Done.")


if __name__ == "__main__":
    main()
