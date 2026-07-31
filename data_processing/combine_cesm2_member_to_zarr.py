#!/usr/bin/env python3
"""
Combine one CESM2 ensemble-member subdirectory into a single Zarr store,
matching the layout of the existing OMIP zarr stores (../zarr-omip / OMIP-zarr).

Each member subdirectory (e.g. CESM2_remap/historical/r1i1p1f1 or
CESM2_remap/piControl/r1i1p1f1) holds one NetCDF file per variable. For
`historical` there is a single file per variable (Omon_thetao.nc); for
`piControl` each variable is split into ~100yr time chunks
(Omon_thetao_000101-009912.nc, ...). This script:

  1. For each ocean variable, finds all matching files and concatenates them
     along time (open_mfdataset, combine='by_coords').
  2. Merges the variables into one Dataset.
  3. Renames the vertical dim `lev` -> `depth` and converts cm -> m, so it
     matches the OMIP convention (depth in meters, ascending).
  4. Writes Zarr with time-chunked layout {time:1, depth:-1, lat:-1, lon:-1}
     and consolidated metadata, identical to convert_nc_to_zarr.py defaults.

Note on differences vs the OMIP stores:
  - The OMIP stores also carry surface wind `uas`/`vas` (tiled NCEP/JRA
    forcing). This CESM2 download has no 10m winds, so wind is NOT included.
  - These CESM2 files are on a 0.5..359.5 lon grid with 20 ocean levels,
    vs the OMIP 0..359 / 37-level grid. Stats and land masks must be
    regenerated for this grid before training.

Usage:
    python combine_cesm2_member_to_zarr.py <member_dir> <output_zarr> [options]

Examples:
    # historical member (single file per var)
    python combine_cesm2_member_to_zarr.py \
        /hpcgpfs01/work/csi/xuw/aofm/CESM2_remap/historical/r1i1p1f1 \
        ../zarr-cesm2/CESM2_historical_r1i1p1f1.zarr

    # piControl member (time-split files, auto-concatenated)
    python combine_cesm2_member_to_zarr.py \
        /hpcgpfs01/work/csi/xuw/aofm/CESM2_remap/piControl/r1i1p1f1 \
        ../zarr-cesm2/CESM2_piControl_r1i1p1f1.zarr --overwrite

Options:
    --vars thetao,so,uo,vo,tos,zos   ocean variables to include (default: all present)
    --overwrite                      replace existing output zarr
    --no-depth-convert               keep `lev` (cm) as-is instead of depth (m)
"""

import argparse
import glob
import os
import shutil
import sys
import time
import warnings

import numpy as np
import xarray as xr

# Ocean variables we attempt to combine, in the canonical channel order.
# 3D (have a vertical dim) vs 2D is detected automatically per file.
DEFAULT_VARS = ["thetao", "so", "uo", "vo", "tos", "zos"]

# Candidate names for the vertical dimension in the source files.
LEVEL_CANDIDATES = ["lev", "depth", "level"]


def _find_var_files(member_dir, var):
    """Return sorted list of NetCDF files for `var` in `member_dir`.

    Matches both the single-file layout (Omon_thetao.nc) and the
    time-split layout (Omon_thetao_000101-009912.nc, ...).
    """
    single = sorted(glob.glob(os.path.join(member_dir, f"Omon_{var}.nc")))
    split = sorted(glob.glob(os.path.join(member_dir, f"Omon_{var}_*.nc")))
    return single + split


def _open_var(files, var):
    """Open one variable's file(s), concatenating over time, return DataArray.

    Only the geophysical variable is kept (bounds variables are dropped) so
    that merging across variables never hits coordinate-bounds conflicts.
    """
    if len(files) == 1:
        ds = xr.open_dataset(files[0])
    else:
        # by_coords sorts/aligns on the time coordinate of each chunk.
        ds = xr.open_mfdataset(
            files, combine="by_coords", parallel=False,
            data_vars="minimal", coords="minimal", compat="override",
        )
    if var not in ds.data_vars:
        raise KeyError(f"variable '{var}' not found in {files[0]}")
    return ds[var]


def combine_member(member_dir, output_zarr, variables=None,
                   overwrite=False, depth_convert=True, verbose=True):
    if variables is None:
        variables = DEFAULT_VARS

    warnings.filterwarnings("ignore", message=".*multiple fill values.*")
    warnings.filterwarnings("ignore", message=".*chunks separate.*")

    if not os.path.isdir(member_dir):
        print(f"ERROR: member dir not found: {member_dir}")
        return False

    if os.path.exists(output_zarr):
        if overwrite:
            if verbose:
                print(f"Removing existing zarr: {output_zarr}")
            shutil.rmtree(output_zarr)
        else:
            print(f"WARNING: output already exists, skipping: {output_zarr}")
            return True

    t0 = time.time()
    arrays = {}
    for var in variables:
        files = _find_var_files(member_dir, var)
        if not files:
            if verbose:
                print(f"  - {var}: no files found, skipping")
            continue
        if verbose:
            print(f"  - {var}: {len(files)} file(s)")
        arrays[var] = _open_var(files, var)

    if not arrays:
        print(f"ERROR: no requested variables found in {member_dir}")
        return False

    # CESM2 per-variable files carry time stamps that differ by microseconds
    # (e.g. thetao 12:59:59.999997 vs tos 13:00:00.000007). An outer join would
    # treat these as distinct times and NaN-fill, silently corrupting tos/zos.
    # All variables share the same monthly sequence in the same order, so we
    # require equal time length and align with join='override' (take the first
    # variable's coordinates).
    tlens = {v: a.sizes["time"] for v, a in arrays.items() if "time" in a.dims}
    if len(set(tlens.values())) > 1:
        print(f"ERROR: variables have mismatched time lengths: {tlens}")
        return False
    ds = xr.merge(arrays.values(), compat="override", join="override")

    # Normalise the vertical coordinate to OMIP convention: name `depth`, in m.
    lev_name = next((c for c in LEVEL_CANDIDATES if c in ds.dims), None)
    if lev_name is not None:
        if lev_name != "depth":
            ds = ds.rename({lev_name: "depth"})
        if depth_convert:
            units = str(ds["depth"].attrs.get("units", "")).lower()
            if units.startswith("cm") or "centimet" in units:
                ds["depth"] = ds["depth"] / 100.0
                ds["depth"].attrs["units"] = "m"
                if verbose:
                    print("  depth: converted cm -> m")

    # Chunk: one timestep per chunk, full field otherwise (matches OMIP stores).
    chunks = {"time": 1}
    for d in ("depth", "lat", "lon"):
        if d in ds.dims:
            chunks[d] = ds.sizes[d]
    ds = ds.chunk(chunks)

    if verbose:
        print(f"Combined dataset: dims={dict(ds.sizes)} vars={list(ds.data_vars)}")
        print(f"Writing zarr: {output_zarr}")

    try:
        ds.to_zarr(output_zarr, mode="w", consolidated=True)
    except Exception as e:  # noqa: BLE001
        print(f"FAILED: {e}")
        if os.path.exists(output_zarr):
            shutil.rmtree(output_zarr)
        return False
    finally:
        ds.close()

    if verbose:
        size_gb = sum(
            os.path.getsize(os.path.join(r, f))
            for r, _, fs in os.walk(output_zarr) for f in fs
        ) / (1024 ** 3)
        print(f"Done in {time.time() - t0:.1f}s, output {size_gb:.2f} GB")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("member_dir", help="member subdirectory of per-variable NetCDF files")
    p.add_argument("output_zarr", help="output .zarr path")
    p.add_argument("--vars", default=None,
                   help="comma-separated ocean variables (default: all present)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--no-depth-convert", action="store_true",
                   help="keep vertical coord as-is (do not convert cm->m)")
    args = p.parse_args()

    variables = args.vars.split(",") if args.vars else None
    ok = combine_member(
        args.member_dir, args.output_zarr,
        variables=variables, overwrite=args.overwrite,
        depth_convert=not args.no_depth_convert,
    )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
