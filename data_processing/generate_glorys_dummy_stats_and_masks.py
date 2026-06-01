#!/usr/bin/env python3
"""
Generate dummy summary statistics and land masks for GLORYS12 data.

Samples a small number of daily files spread evenly across the full time range,
computes per-variable mean and std, then builds boolean ocean masks from finite
values in the thetao field.

Outputs (in --output_dir):
  glorys_dummy_stats.nc      -- {var}_mean / {var}_std for all GLORYS vars
                                 2D vars: scalar; 3D vars: 1-D array (depth,)
  glorys_dummy_2d_mask.nc    -- land_mask (latitude, longitude), bool
                                 True = ocean cell at surface level
  glorys_dummy_3d_mask.nc    -- land_mask (depth, latitude, longitude), bool
                                 True = ocean cell at the given depth level

Usage
-----
python data_processing/generate_glorys_dummy_stats_and_masks.py \\
    --glorys_root /global/cfs/cdirs/m4259/GLORYS/...P1D-m_202311 \\
    --output_dir  /pscratch/sd/g/gzhao27/glorys_data \\
    --n_samples   30 \\
    --coarsen_factor 12
"""

import argparse
import glob
import os
import sys

import numpy as np
import xarray as xr

# Variable sets matching glorys_config.yaml
VAR_2D = ["zos", "mlotst", "bottomT", "sithick", "siconc", "usi", "vsi"]
VAR_3D = ["thetao", "so", "uo", "vo"]

# Dimension name candidates (first match wins)
_LAT_CANDS   = ["latitude", "lat", "y"]
_LON_CANDS   = ["longitude", "lon", "x"]
_DEPTH_CANDS = ["depth", "level", "lev", "plev"]
_TIME_CANDS  = ["time", "valid_time"]


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _find(ds, candidates):
    """Return first candidate name present in ds.dims or ds.coords."""
    for c in candidates:
        if c in ds.dims or c in ds.coords:
            return c
    raise KeyError(
        f"None of {candidates} found. dims={tuple(ds.dims)}, "
        f"coords={tuple(ds.coords)}"
    )


def _get_file_list(glorys_root: str):
    """Glob all daily GLORYS .nc files, sorted chronologically."""
    root = glorys_root.rstrip("/")
    files = sorted(glob.glob(root + "/*/*/*nc"))
    if not files:
        files = sorted(glob.glob(root + "/*/*.nc"))
    return files


def _sample_evenly(file_list, n: int):
    """Return *n* files spread evenly across *file_list* (linspace indices)."""
    total = len(file_list)
    if total <= n:
        return list(file_list)
    idx = np.linspace(0, total - 1, n, dtype=int)
    return [file_list[i] for i in idx]


def _coarsen_2d(arr: np.ndarray, f: int) -> np.ndarray:
    """Block-average (lat, lon) by factor f using nanmean. Returns (H_c, W_c)."""
    if f == 1:
        return arr
    lat_s, lon_s = arr.shape
    lt  = (lat_s // f) * f
    lnt = (lon_s // f) * f
    a = arr[:lt, :lnt].reshape(lt // f, f, lnt // f, f)
    with np.errstate(all="ignore"):
        return np.nanmean(a, axis=(1, 3)).astype(np.float32)


def _coarsen_3d(arr: np.ndarray, f: int) -> np.ndarray:
    """Block-average (depth, lat, lon) by factor f using nanmean. Returns (L, H_c, W_c)."""
    if f == 1:
        return arr
    L, lat_s, lon_s = arr.shape
    lt  = (lat_s // f) * f
    lnt = (lon_s // f) * f
    a = arr[:, :lt, :lnt].reshape(L, lt // f, f, lnt // f, f)
    with np.errstate(all="ignore"):
        return np.nanmean(a, axis=(2, 4)).astype(np.float32)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate dummy GLORYS stats and masks."
    )
    parser.add_argument(
        "--glorys_root", required=True,
        help="Root directory containing YYYY/MM/*.nc GLORYS files.",
    )
    parser.add_argument(
        "--output_dir", required=True,
        help="Directory where output .nc files are written.",
    )
    parser.add_argument(
        "--n_samples", type=int, default=30,
        help="Number of files to sample for statistics (default: 30).",
    )
    parser.add_argument(
        "--coarsen_factor", type=int, default=12,
        help="Spatial coarsening factor (default: 12 → 1/12 deg → ~1 deg).",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    f = args.coarsen_factor

    # -----------------------------------------------------------------------
    # Discover and sample files
    # -----------------------------------------------------------------------
    all_files = _get_file_list(args.glorys_root)
    if not all_files:
        print(f"ERROR: No .nc files found under {args.glorys_root}")
        sys.exit(1)
    print(f"Found {len(all_files)} GLORYS files total.")

    sampled = _sample_evenly(all_files, args.n_samples)
    print(f"Sampling {len(sampled)} files for statistics.")

    # -----------------------------------------------------------------------
    # Accumulators
    # -----------------------------------------------------------------------
    # For online mean/std: accumulate sum and sum-of-squares
    stats2d_sum   = {v: 0.0 for v in VAR_2D}
    stats2d_sumsq = {v: 0.0 for v in VAR_2D}
    stats2d_count = {v: 0   for v in VAR_2D}

    stats3d_sum   = {}   # {var: np.ndarray (L,)}
    stats3d_sumsq = {}
    stats3d_count = {}

    depth_vals   = None  # (L,) float32
    lat_coarse   = None  # (H_c,) float32
    lon_coarse   = None  # (W_c,) float32
    H_c = W_c = L = 0

    # For masks: True if ANY sampled file had a finite value at that cell
    mask_2d_any = None   # (H_c, W_c)
    mask_3d_any = None   # (L, H_c, W_c)

    # -----------------------------------------------------------------------
    # Process sampled files
    # -----------------------------------------------------------------------
    for idx, fpath in enumerate(sampled):
        print(f"  [{idx + 1}/{len(sampled)}] {os.path.basename(fpath)}")
        try:
            ds = xr.open_dataset(fpath, mask_and_scale=True, decode_times=False)
        except Exception as exc:
            print(f"    WARNING: Could not open file — {exc}. Skipping.")
            continue

        try:
            lat_name   = _find(ds, _LAT_CANDS)
            lon_name   = _find(ds, _LON_CANDS)
            depth_name = _find(ds, _DEPTH_CANDS)
            time_name  = _find(ds, _TIME_CANDS)
        except KeyError as exc:
            print(f"    WARNING: Dimension lookup failed — {exc}. Skipping.")
            ds.close()
            continue

        # Initialise accumulators on first successful file
        if depth_vals is None:
            depth_vals = ds[depth_name].values.astype(np.float32)
            L = len(depth_vals)
            for v in VAR_3D:
                stats3d_sum[v]   = np.zeros(L, dtype=np.float64)
                stats3d_sumsq[v] = np.zeros(L, dtype=np.float64)
                stats3d_count[v] = np.zeros(L, dtype=np.int64)

        if lat_coarse is None:
            lat_raw = ds[lat_name].values.astype(np.float32)
            lon_raw = ds[lon_name].values.astype(np.float32)
            lt  = (len(lat_raw) // f) * f
            lnt = (len(lon_raw) // f) * f
            lat_coarse = lat_raw[:lt].reshape(-1, f).mean(axis=1).astype(np.float32)
            lon_coarse = lon_raw[:lnt].reshape(-1, f).mean(axis=1).astype(np.float32)
            H_c, W_c = len(lat_coarse), len(lon_coarse)
            mask_2d_any = np.zeros((H_c, W_c), dtype=bool)
            mask_3d_any = np.zeros((L, H_c, W_c), dtype=bool)

        # --- 2D variables ---
        for vname in VAR_2D:
            if vname not in ds.data_vars:
                continue
            try:
                da  = ds[vname].isel({time_name: 0})
                arr = da.transpose(lat_name, lon_name).values.astype(np.float32)
                arr_c = _coarsen_2d(arr, f)                 # (H_c, W_c)
                finite = np.isfinite(arr_c)
                mask_2d_any |= finite
                stats2d_sum[vname]   += float(np.nansum(arr_c))
                stats2d_sumsq[vname] += float(np.nansum(arr_c ** 2))
                stats2d_count[vname] += int(finite.sum())
            except Exception as exc:
                print(f"    WARNING: 2D var '{vname}' — {exc}. Skipping.")

        # --- 3D variables ---
        for vname in VAR_3D:
            if vname not in ds.data_vars:
                continue
            try:
                da  = ds[vname].isel({time_name: 0})
                arr = da.transpose(depth_name, lat_name, lon_name).values.astype(np.float32)
                arr_c = _coarsen_3d(arr, f)                 # (L, H_c, W_c)
                finite = np.isfinite(arr_c)
                mask_3d_any |= finite
                for li in range(L):
                    stats3d_sum[vname][li]   += float(np.nansum(arr_c[li]))
                    stats3d_sumsq[vname][li] += float(np.nansum(arr_c[li] ** 2))
                    stats3d_count[vname][li] += int(finite[li].sum())
            except Exception as exc:
                print(f"    WARNING: 3D var '{vname}' — {exc}. Skipping.")

        ds.close()

    if depth_vals is None or lat_coarse is None:
        print("ERROR: No files were successfully processed.")
        sys.exit(1)

    # -----------------------------------------------------------------------
    # Compute final statistics
    # -----------------------------------------------------------------------
    print("\nComputing final statistics …")

    data_vars = {}

    for vname in VAR_2D:
        n = stats2d_count[vname]
        if n > 0:
            mu  = stats2d_sum[vname] / n
            var = stats2d_sumsq[vname] / n - mu ** 2
            sig = float(np.sqrt(max(var, 0.0)))
        else:
            print(f"  WARNING: No valid data for 2D var '{vname}' — using mean=0, std=1.")
            mu, sig = 0.0, 1.0
        data_vars[f"{vname}_mean"] = xr.DataArray(float(mu))
        data_vars[f"{vname}_std"]  = xr.DataArray(max(float(sig), 1e-8))

    for vname in VAR_3D:
        ns   = stats3d_count[vname]                            # (L,) int64
        safe = ns > 0
        mu_arr  = np.where(safe, stats3d_sum[vname] / np.where(safe, ns, 1), 0.0)
        var_arr = np.where(
            safe,
            stats3d_sumsq[vname] / np.where(safe, ns, 1) - mu_arr ** 2,
            1.0,
        )
        if not safe.all():
            missing_levels = np.where(~safe)[0].tolist()
            print(
                f"  WARNING: No valid data at depth levels {missing_levels} "
                f"for 3D var '{vname}' — using mean=0, std=1 at those levels."
            )
        sig_arr = np.maximum(np.sqrt(np.maximum(var_arr, 0.0)), 1e-8).astype(np.float32)
        mu_arr  = mu_arr.astype(np.float32)

        coords = {"depth": depth_vals}
        data_vars[f"{vname}_mean"] = xr.DataArray(mu_arr,  dims=["depth"], coords=coords)
        data_vars[f"{vname}_std"]  = xr.DataArray(sig_arr, dims=["depth"], coords=coords)

    stats_ds = xr.Dataset(data_vars)
    out_stats = os.path.join(args.output_dir, "glorys_dummy_stats.nc")
    stats_ds.to_netcdf(out_stats)
    print(f"Saved: {out_stats}")

    # -----------------------------------------------------------------------
    # Save 2D mask
    # -----------------------------------------------------------------------
    mask_2d_da = xr.DataArray(
        mask_2d_any,
        dims=["latitude", "longitude"],
        coords={"latitude": lat_coarse, "longitude": lon_coarse},
        name="land_mask",
    )
    out_2d = os.path.join(args.output_dir, "glorys_dummy_2d_mask.nc")
    mask_2d_da.to_dataset().to_netcdf(out_2d)
    print(f"Saved: {out_2d}")

    # -----------------------------------------------------------------------
    # Save 3D mask
    # -----------------------------------------------------------------------
    mask_3d_da = xr.DataArray(
        mask_3d_any,
        dims=["depth", "latitude", "longitude"],
        coords={
            "depth":     depth_vals,
            "latitude":  lat_coarse,
            "longitude": lon_coarse,
        },
        name="land_mask",
    )
    out_3d = os.path.join(args.output_dir, "glorys_dummy_3d_mask.nc")
    mask_3d_da.to_dataset().to_netcdf(out_3d)
    print(f"Saved: {out_3d}")

    print("\nDone.")
    print(f"  Stats : {out_stats}")
    print(f"  Mask 2D: {out_2d}")
    print(f"  Mask 3D: {out_3d}")
    ocean_frac_2d = mask_2d_any.mean() * 100
    print(f"  Ocean fraction (surface): {ocean_frac_2d:.1f}%")


if __name__ == "__main__":
    main()
