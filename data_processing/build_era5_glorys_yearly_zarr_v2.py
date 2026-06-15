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
      --era5_root /pscratch/sd/a/anolan/OFM-ERA5_remapping/netcdf \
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
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import xarray as xr


ERA5_VARIABLES: Tuple[str, ...] = ("d2m", "ro", "ssrd", "strd", "t2m", "tp", "u10", "v10")

# New ERA5 source layout: per-variable directories of monthly daily-aggregate
# NetCDF files on the GLORYS grid, e.g.
#   {era5_root}/2m_temperature/2m_temperature_daily_mean_2019_01.nc
# Each file holds the short var name (t2m, u10, ...) over (valid_time, latitude, longitude).
# Maps short var -> (directory name, aggregation kind).
ERA5_VAR_DIRS: Dict[str, Tuple[str, str]] = {
    "u10": ("10m_u_component_of_wind", "daily_mean"),
    "v10": ("10m_v_component_of_wind", "daily_mean"),
    "d2m": ("2m_dewpoint_temperature", "daily_mean"),
    "t2m": ("2m_temperature", "daily_mean"),
    "ro": ("runoff", "daily_sum"),
    "ssrd": ("surface_solar_radiation_downwards", "daily_sum"),
    "strd": ("surface_thermal_radiation_downwards", "daily_sum"),
    "tp": ("total_precipitation", "daily_sum"),
}

EPS: float = 1e-8
DATE_RE = re.compile(r"_(\d{8})_R\d{8}\.nc$")


def era5_monthly_path(era5_root: str, var: str, year: int, month: int) -> str:
    """Path to the monthly ERA5 NetCDF for a variable, e.g.
    {era5_root}/2m_temperature/2m_temperature_daily_mean_2019_01.nc
    """
    dir_name, kind = ERA5_VAR_DIRS[var]
    fname = f"{dir_name}_{kind}_{year}_{month:02d}.nc"
    return str(Path(era5_root) / dir_name / fname)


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
    # Full-grid spatial chunks (1 chunk per var per day) to keep the file/inode
    # count tiny: the old 256x256x5 chunking produced ~2.7M files/year (~82M for
    # 30 yr), which blew the CFS inode quota. Full-spatial => ~7K files/year.
    # A 3D chunk is 50*2041*4320*4 B ~= 1.76 GB; the build only holds one day in
    # memory and training reads whole global fields, so single big chunks are fine.
    parser.add_argument("--chunk_lat", type=int, default=2041)
    parser.add_argument("--chunk_lon", type=int, default=4320)
    parser.add_argument("--chunk_depth", type=int, default=50)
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
        # Probe the 12 monthly NetCDF files for this var/year; read valid_time only.
        days_for_var: List[pd.Timestamp] = []
        for month in range(1, 13):
            path = era5_monthly_path(era5_root, var, year, month)
            if not os.path.exists(path):
                continue
            ds = xr.open_dataset(path)
            times = pd.to_datetime(ds["valid_time"].values).normalize()
            ds.close()
            del ds
            days_for_var.extend(list(times))
        gc.collect()
        idx = pd.DatetimeIndex(sorted(set(days_for_var)))
        idx = idx[(idx >= start) & (idx <= end)]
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


class Era5MonthlyReader:
    """Reads ERA5 days while keeping at most one open monthly NetCDF per var.

    The ERA5 monthly NetCDFs are large (hundreds of MB). Opening one per day
    per variable — as the original ``extract_era5_day_to_numpy`` did — meant
    ~31x8 full-file opens per month and dominated the per-day build cost.

    This reader caches the open Dataset handle for each variable and reopens
    only when the month changes. The handles stay lazy (only the requested
    day is loaded via ``.values``), so memory stays bounded to one day's slice.
    Days must be iterated in chronological order for the cache to be effective.
    """

    def __init__(self, era5_root: str) -> None:
        self.era5_root = era5_root
        # var -> (year, month, open Dataset)
        self._cache: Dict[str, Tuple[int, int, xr.Dataset]] = {}

    def _get_ds(self, var: str, year: int, month: int) -> xr.Dataset:
        cached = self._cache.get(var)
        if cached is not None:
            cy, cm, ds = cached
            if cy == year and cm == month:
                return ds
            ds.close()
            del self._cache[var]
        path = era5_monthly_path(self.era5_root, var, year, month)
        ds = xr.open_dataset(path)
        self._cache[var] = (year, month, ds)
        return ds

    def day_to_numpy(
        self, var: str, day: pd.Timestamp
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (data, lat, lon) for one day; data shape (1, lat, lon)."""
        ds = self._get_ds(var, day.year, day.month)
        # lat/lon stored as 1D data vars 'lat'/'lon' over dims latitude/longitude.
        lat = ds["lat"].values.astype(np.float32)
        lon = ds["lon"].values.astype(np.float32)
        da = ds[var].sel(valid_time=[np.datetime64(day)])
        data = da.values.astype(np.float32)  # (1, latitude, longitude)
        del da
        return data, lat, lon

    def close(self) -> None:
        for _var, (_y, _m, ds) in list(self._cache.items()):
            try:
                ds.close()
            except Exception:
                pass
        self._cache.clear()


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
    era5_reader: "Era5MonthlyReader",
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
        data, lat, lon = era5_reader.day_to_numpy(var, day)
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
    """Clear an existing zarr store path on Lustre / CFS quickly.

    Deleting a zarr v3 store in place is pathologically slow on this CFS/Lustre
    (the deeply nested ``c/`` chunk dirs delete at only a few entries/second via
    ``find -delete`` or rmtree — a full year's store can take *hours*, blowing
    the job wall limit).  Instead we just *rename* the store aside to a sibling
    ``.trash_*`` directory, which is an O(1) metadata op, and let the build
    recreate the path immediately.  The renamed cruft is left for out-of-band
    cleanup (e.g. ``find <dir>/.trash_* -depth -delete`` in a maintenance job).

    Falls back to in-place bottom-up deletion only if the rename fails.
    """
    parent = os.path.dirname(os.path.abspath(path))
    trash = os.path.join(parent, f".trash_{os.path.basename(path)}_{os.getpid()}_{int(time.time())}")
    try:
        os.rename(path, trash)
        print(f"[INFO] Existing store renamed aside (fast overwrite): {trash}", flush=True)
        return
    except OSError as exc:
        print(f"[WARN] rename-aside failed ({exc}); falling back to in-place delete", flush=True)

    result = subprocess.run(["find", path, "-depth", "-delete"], capture_output=True)
    if result.returncode != 0 or os.path.exists(path):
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
        raise OSError(f"Failed to clear existing zarr: {path}")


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

    era5_reader = Era5MonthlyReader(era5_root)
    first = True
    try:
        for i, day in enumerate(dates):
            merged_day = build_merged_day(glorys_map[day], era5_reader, day)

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
                print(f"[INFO] Wrote {i + 1}/{len(dates)} day(s) to zarr", flush=True)
    finally:
        era5_reader.close()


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
    probe_reader = Era5MonthlyReader(args.era5_root)
    try:
        probe_merged = build_merged_day(glorys_map[dates[0]], probe_reader, dates[0])
    finally:
        probe_reader.close()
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
    probe_merged.close()
    del probe_merged
    gc.collect()

    if args.dry_run:
        # In dry-run we still emit the report for inspection (no zarr written).
        save_report(report, args.output_dir, year)
        print(f"[INFO] Report written (dry-run): {Path(args.output_dir) / f'era5_glorys_{year}_report.json'}")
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

    # Write the report LAST, only after the zarr + stats are fully written, so a
    # partial/timed-out year never leaves a 365/365 report that would make the
    # SLURM skip-logic wrongly treat it as complete on rerun.
    save_report(report, args.output_dir, year)
    print(f"[INFO] Report written: {Path(args.output_dir) / f'era5_glorys_{year}_report.json'}")

    print("[INFO] Done.")


if __name__ == "__main__":
    main()
