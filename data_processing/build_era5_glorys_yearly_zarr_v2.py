#!/usr/bin/env python3
"""
Memory-efficient version of build_era5_glorys_yearly_zarr.py.

Root cause of OOM in v1: all 8 ERA5 zarr stores were kept open across all
365 iterations, causing unbounded LRU chunk cache growth.

Fix: open each ERA5 zarr store once per day, extract to numpy, close
immediately, then gc.collect() between days. Peak RAM per day is ~300 MB
(ERA5 day) + GLORYS lazy graph flushed chunk-by-chunk during zarr write.

Same CLI as the original; same output format and schema.

Example:
    python data_processing/build_era5_glorys_yearly_zarr_v2.py \
      --year 2019 \
      --glorys_root /global/cfs/cdirs/m4259/GLORYS/GLOBAL_MULTIYEAR_PHY_001_030/cmems_mod_glo_phy_my_0.083deg_P1D-m_202311 \
      --era5_root /global/cfs/cdirs/m4259/OFM/ERA5_bilinear_remap_onto_GLORYS_grid \
      --output_dir /global/cfs/cdirs/m4259/OFM/ERA5_GLORY \
      --output_name era5_glorys_2019.zarr \
      --stats_name era5_glorys_2019_stats.nc \
      --overwrite
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import xarray as xr


ERA5_VARIABLES: Tuple[str, ...] = ("d2m", "ro", "ssrd", "strd", "t2m", "tp", "u10", "v10")
EPS: float = 1e-8
DATE_RE = re.compile(r"_(\d{8})_R\d{8}\.nc$")


@dataclass(frozen=True)
class BuildReport:
    year: int
    expected_days: int
    used_days: int
    glorys_variables: List[str]
    era5_variables: List[str]
    merged_variables: List[str]
    first_day: str
    last_day: str
    output_zarr: str
    output_stats: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge GLORYS + ERA5 into one yearly Zarr (memory-efficient)."
    )
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--glorys_root", type=str, required=True)
    parser.add_argument("--era5_root", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--output_name", type=str, default=None)
    parser.add_argument("--stats_name", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--chunk_lat", type=int, default=256)
    parser.add_argument("--chunk_lon", type=int, default=256)
    parser.add_argument("--chunk_depth", type=int, default=5)
    parser.add_argument(
        "--allow_missing_days",
        action="store_true",
        help="Use date intersection instead of strict full-year requirement.",
    )
    return parser.parse_args()


def expected_daily_index(year: int) -> pd.DatetimeIndex:
    return pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")


def list_glorys_files_by_day(glorys_root: str, year: int) -> Dict[pd.Timestamp, str]:
    year_root = Path(glorys_root) / str(year)
    pattern = str(year_root / "*" / "*.nc")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No GLORYS files found for year={year} at: {pattern}")

    by_day: Dict[pd.Timestamp, str] = {}
    duplicates: List[str] = []
    for path in files:
        name = os.path.basename(path)
        m = DATE_RE.search(name)
        if not m:
            continue
        day = pd.Timestamp(m.group(1))
        if day in by_day:
            duplicates.append(path)
            continue
        by_day[day] = path

    if not by_day:
        raise ValueError("Could not parse any GLORYS day from filenames.")
    if duplicates:
        print(f"[WARN] Duplicate GLORYS day files found; keeping first. count={len(duplicates)}")
    return by_day


def validate_and_get_dates(
    year: int,
    glorys_map: Dict[pd.Timestamp, str],
    era5_root: str,
    allow_missing_days: bool,
) -> pd.DatetimeIndex:
    """Validate GLORYS coverage and probe ERA5 time axes (without keeping stores open)."""
    expected = expected_daily_index(year)
    glorys_days = pd.DatetimeIndex(sorted(glorys_map.keys()))

    era5_intersection: pd.DatetimeIndex | None = None
    start = pd.Timestamp(f"{year}-01-01")
    end = pd.Timestamp(f"{year}-12-31")

    for var in ERA5_VARIABLES:
        path = str(Path(era5_root) / f"{var}.zarr")
        # Opened only to read the time axis, then immediately closed.
        ds = xr.open_zarr(path, consolidated=False)
        ds_year = ds.sel(time=slice(start, end))
        idx = pd.DatetimeIndex(pd.to_datetime(ds_year["time"].values).normalize().unique()).sort_values()
        ds.close()
        del ds, ds_year
        gc.collect()
        if len(idx) == 0:
            raise ValueError(f"ERA5 variable '{var}' has no timestamps for year={year}")
        era5_intersection = idx if era5_intersection is None else era5_intersection.intersection(idx)

    assert era5_intersection is not None

    if allow_missing_days:
        dates = expected.intersection(glorys_days).intersection(era5_intersection)
        if len(dates) == 0:
            raise ValueError("No overlapping daily timestamps among GLORYS and ERA5.")
        return dates

    miss_g = expected.difference(glorys_days)
    miss_e = expected.difference(era5_intersection)
    if len(miss_g) > 0:
        raise ValueError(f"GLORYS missing {len(miss_g)} day(s), first: {miss_g[0].date()}")
    if len(miss_e) > 0:
        raise ValueError(f"ERA5 missing {len(miss_e)} day(s), first: {miss_e[0].date()}")
    return expected


def open_glorys_day(glorys_path: str, day: pd.Timestamp) -> xr.Dataset:
    ds = xr.open_dataset(glorys_path, decode_times=False)
    rename_map = {}
    if "latitude" in ds.dims:
        rename_map["latitude"] = "lat"
    if "longitude" in ds.dims:
        rename_map["longitude"] = "lon"
    if rename_map:
        ds = ds.rename(rename_map)
    ds = ds.assign_coords(time=("time", np.array([np.datetime64(day)])))
    return ds


def extract_era5_day_to_numpy(
    era5_root: str,
    var: str,
    day: pd.Timestamp,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Open one ERA5 zarr variable, extract one day, return (data, lat, lon).

    The zarr store is opened and closed within this function so the LRU
    chunk cache is released before the next call.
    """
    path = str(Path(era5_root) / f"{var}.zarr")
    ds = xr.open_zarr(path, consolidated=False)

    lat_name = "latitude" if "latitude" in ds.dims else "lat"
    lon_name = "longitude" if "longitude" in ds.dims else "lon"

    if "number" in ds.coords and ds["number"].ndim == 0:
        ds = ds.reset_coords("number", drop=True)

    da = ds[var].sel(time=[day])
    data = da.values.astype(np.float32)  # load to RAM now; store is closed next
    lat = ds[lat_name].values.astype(np.float32)
    lon = ds[lon_name].values.astype(np.float32)

    ds.close()
    del ds, da
    return data, lat, lon


def cast_data_vars_float32(ds: xr.Dataset) -> xr.Dataset:
    casted = {}
    for name, da in ds.data_vars.items():
        if np.issubdtype(da.dtype, np.floating):
            casted[name] = da.astype(np.float32)
        else:
            casted[name] = da
    return ds.assign(casted)


def build_merged_day(
    glorys_path: str,
    era5_root: str,
    day: pd.Timestamp,
) -> xr.Dataset:
    """Build a merged GLORYS+ERA5 dataset for one day.

    ERA5 variables are extracted one at a time; each zarr store is closed
    immediately after extraction to prevent LRU cache accumulation.
    """
    gday = open_glorys_day(glorys_path, day)

    era5_arrays: Dict[str, xr.DataArray] = {}
    era5_lat = era5_lon = None
    for var in ERA5_VARIABLES:
        data, lat, lon = extract_era5_day_to_numpy(era5_root, var, day)
        if era5_lat is None:
            era5_lat = lat
            era5_lon = lon
        era5_arrays[var] = xr.DataArray(
            data,
            dims=["time", "lat", "lon"],
            coords={
                "time": gday["time"].values,
                "lat": era5_lat,
                "lon": era5_lon,
            },
        )
        gc.collect()

    era5_day = xr.Dataset(era5_arrays)
    merged = xr.merge([gday, era5_day], compat="override")
    merged = cast_data_vars_float32(merged)

    gday.close()
    del gday, era5_day, era5_arrays
    gc.collect()
    return merged


def _lustre_rmtree(path: str) -> None:
    """Delete a directory tree reliably on Lustre / CFS.

    Lustre's metadata server can reject rm -rf on directories with many nested
    subdirectories (zarr v3 stores c/ chunk dirs).  `find -depth -delete` works
    bottom-up and handles this correctly.  Falls back to shutil.rmtree on error.
    """
    result = subprocess.run(
        ["find", path, "-depth", "-delete"],
        capture_output=True,
    )
    if result.returncode != 0 or os.path.exists(path):
        # Fallback: walk manually bottom-up
        for root, dirs, files in os.walk(path, topdown=False):
            for f in files:
                try:
                    os.unlink(os.path.join(root, f))
                except OSError:
                    pass
            for d in dirs:
                try:
                    os.rmdir(os.path.join(root, d))
                except OSError:
                    pass
        try:
            os.rmdir(path)
        except OSError:
            pass
    if os.path.exists(path):
        raise OSError(f"Failed to delete existing zarr: {path}")


def write_zarr_streaming(
    dates: pd.DatetimeIndex,
    glorys_map: Dict[pd.Timestamp, str],
    era5_root: str,
    out_path: str,
    overwrite: bool,
    chunk_lat: int,
    chunk_lon: int,
    chunk_depth: int,
) -> None:
    if os.path.exists(out_path):
        if overwrite:
            _lustre_rmtree(out_path)
        else:
            raise FileExistsError(f"Output zarr exists: {out_path}; use --overwrite.")

    first = True
    for i, day in enumerate(dates):
        merged_day = build_merged_day(glorys_map[day], era5_root, day)

        chunks: Dict[str, int] = {"time": 1}
        if "lat" in merged_day.dims:
            chunks["lat"] = int(chunk_lat)
        if "lon" in merged_day.dims:
            chunks["lon"] = int(chunk_lon)
        if "depth" in merged_day.dims:
            chunks["depth"] = int(chunk_depth)

        if first:
            merged_day.chunk(chunks).to_zarr(out_path, mode="w")
            first = False
        else:
            merged_day.chunk(chunks).to_zarr(out_path, mode="a", append_dim="time")

        merged_day.close()
        del merged_day
        gc.collect()

        if (i + 1) % 30 == 0 or (i + 1) == len(dates):
            print(f"[INFO] Wrote {i + 1}/{len(dates)} day(s) to zarr")


def summarize_dataset(ds: xr.Dataset) -> xr.Dataset:
    mean_dict = {}
    std_dict = {}
    for var_name, da in ds.data_vars.items():
        if not {"time", "lat", "lon"}.issubset(set(da.dims)):
            continue
        reduce_dims = ["time", "lat", "lon"]
        mean_da = da.mean(dim=reduce_dims)
        std_da = da.std(dim=reduce_dims)
        std_da = xr.where(std_da < EPS, EPS, std_da)
        mean_dict[f"{var_name}_mean"] = mean_da
        std_dict[f"{var_name}_std"] = std_da
    out = xr.Dataset({**mean_dict, **std_dict})
    out.attrs["description"] = "Normalization statistics from merged ERA5+GLORYS yearly zarr"
    return out


def save_report(report: BuildReport, output_dir: str, year: int) -> None:
    path = Path(output_dir) / f"era5_glorys_{year}_report.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report.__dict__, f, indent=2)


def main() -> None:
    args = parse_args()
    year = args.year

    output_name = args.output_name or f"era5_glorys_{year}.zarr"
    stats_name = args.stats_name or f"era5_glorys_{year}_stats.nc"

    os.makedirs(args.output_dir, exist_ok=True)
    out_zarr = str(Path(args.output_dir) / output_name)
    out_stats = str(Path(args.output_dir) / stats_name)

    print(f"[INFO] Building merged dataset for year={year}")
    glorys_map = list_glorys_files_by_day(args.glorys_root, year)

    dates = validate_and_get_dates(
        year=year,
        glorys_map=glorys_map,
        era5_root=args.era5_root,
        allow_missing_days=args.allow_missing_days,
    )
    print(f"[INFO] Using {len(dates)} day(s), first={dates[0].date()}, last={dates[-1].date()}")

    # Probe first day for schema/coordinate verification.
    probe_merged = build_merged_day(glorys_map[dates[0]], args.era5_root, dates[0])
    glorys_vars = sorted([str(v) for v in probe_merged.data_vars if v not in ERA5_VARIABLES])
    merged_vars = sorted([str(v) for v in probe_merged.data_vars])
    print(f"[INFO] GLORYS vars: {glorys_vars}")
    print(f"[INFO] ERA5 vars: {list(ERA5_VARIABLES)}")
    print(f"[INFO] Merged vars: {merged_vars}")

    report = BuildReport(
        year=year,
        expected_days=len(expected_daily_index(year)),
        used_days=len(dates),
        glorys_variables=glorys_vars,
        era5_variables=list(ERA5_VARIABLES),
        merged_variables=merged_vars,
        first_day=str(pd.Timestamp(dates[0]).date()),
        last_day=str(pd.Timestamp(dates[-1]).date()),
        output_zarr=out_zarr,
        output_stats=out_stats,
    )
    save_report(report, args.output_dir, year)
    print(f"[INFO] Report written: {Path(args.output_dir) / f'era5_glorys_{year}_report.json'}")

    probe_merged.close()
    del probe_merged
    gc.collect()

    if args.dry_run:
        print("[INFO] Dry-run complete. No zarr/stats written.")
        return

    print(f"[INFO] Writing zarr: {out_zarr}")
    write_zarr_streaming(
        dates=dates,
        glorys_map=glorys_map,
        era5_root=args.era5_root,
        out_path=out_zarr,
        overwrite=args.overwrite,
        chunk_lat=args.chunk_lat,
        chunk_lon=args.chunk_lon,
        chunk_depth=args.chunk_depth,
    )

    print(f"[INFO] Computing stats: {out_stats}")
    ds_for_stats = xr.open_zarr(out_zarr)
    stats_ds = summarize_dataset(ds_for_stats)
    if os.path.exists(out_stats):
        if args.overwrite:
            os.remove(out_stats)
        else:
            raise FileExistsError(f"Stats file exists: {out_stats}; use --overwrite.")
    stats_ds.to_netcdf(out_stats)
    ds_for_stats.close()
    stats_ds.close()

    print("[INFO] Done.")


if __name__ == "__main__":
    main()
