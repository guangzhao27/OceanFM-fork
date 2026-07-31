#!/usr/bin/env python3
"""
Quick data-validation report + plots for a combined CESM2 (or OMIP) zarr store.

Produces, per variable, into <out_dir>:
  - <var>_map.png      : surface map at the first timestep (depth=0 for 3D)
  - <var>_timeseries.png : global ocean-mean time series (NaN-aware)
  - <var>_profile.png  : time-mean global vertical profile (3D vars only)
And prints a text summary (dims, NaN fraction, min/mean/max) so you can
eyeball physical plausibility before training.

Uses matplotlib `imshow` only (no cartopy), matching the repo's plotting
style in scripts/IC2/eval_with_plot.py. Latitude is assumed ascending in
storage, so maps are drawn origin='lower' to come out north-up.

Usage:
    python validate_cesm2_zarr.py <zarr_path> [--out_dir DIR] [--time_idx N]

Example:
    python validate_cesm2_zarr.py \
        ../zarr-cesm2/CESM2_historical_r1i1p1f1.zarr \
        --out_dir ../zarr-cesm2/validation_plots/historical_r1i1p1f1
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

# Per-variable colormaps for nicer reading; falls back to viridis.
CMAPS = {
    "thetao": "RdYlBu_r", "tos": "RdYlBu_r",
    "so": "viridis", "sos": "viridis",
    "uo": "RdBu_r", "vo": "RdBu_r",
    "zos": "RdBu_r",
}

LEVEL_CANDIDATES = ["depth", "lev", "level"]


def _level_dim(da):
    return next((c for c in LEVEL_CANDIDATES if c in da.dims), None)


def _robust_limits(arr):
    """2nd/98th percentile limits, NaN-aware, for stable color scaling."""
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return None, None
    return np.percentile(finite, 2), np.percentile(finite, 98)


def plot_map(da, var, out_path, time_idx=0):
    sl = da.isel(time=time_idx)
    lev = _level_dim(sl)
    if lev is not None:
        sl = sl.isel({lev: 0})
    field = np.asarray(sl.values, dtype="float64")
    vmin, vmax = _robust_limits(field)

    lat = da["lat"].values
    extent = [float(da["lon"].min()), float(da["lon"].max()),
              float(lat.min()), float(lat.max())]
    origin = "lower" if lat[0] < lat[-1] else "upper"

    fig, ax = plt.subplots(figsize=(10, 4.5))
    im = ax.imshow(field, origin=origin, extent=extent, aspect="auto",
                   cmap=CMAPS.get(var, "viridis"), vmin=vmin, vmax=vmax)
    nan_frac = np.mean(~np.isfinite(field))
    ax.set_title(f"{var}  t={time_idx}"
                 + (f" (surface, {lev}=0)" if lev else "")
                 + f"   NaN={nan_frac:.0%}")
    ax.set_xlabel("lon"); ax.set_ylabel("lat")
    plt.colorbar(im, ax=ax, shrink=0.85)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_timeseries(da, var, out_path):
    dims = [d for d in da.dims if d != "time"]
    series = da.mean(dim=dims, skipna=True).values
    t = np.arange(series.size)
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(t, series, lw=0.8)
    ax.set_title(f"{var}  global mean vs time")
    ax.set_xlabel("time index"); ax.set_ylabel(f"mean {var}")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_profile(da, var, out_path):
    lev = _level_dim(da)
    if lev is None:
        return
    horiz = [d for d in da.dims if d != lev]
    prof = da.mean(dim=horiz, skipna=True).values
    depth = da[lev].values
    fig, ax = plt.subplots(figsize=(4, 5))
    ax.plot(prof, depth, marker="o", ms=3)
    ax.invert_yaxis()
    ax.set_title(f"{var}  mean profile")
    ax.set_xlabel(f"mean {var}"); ax.set_ylabel(f"{lev}")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("zarr_path")
    p.add_argument("--out_dir", default=None,
                   help="output dir for plots (default: <zarr>/validation_plots)")
    p.add_argument("--time_idx", type=int, default=0)
    args = p.parse_args()

    out_dir = args.out_dir or os.path.join(args.zarr_path.rstrip("/"),
                                           "validation_plots")
    os.makedirs(out_dir, exist_ok=True)

    ds = xr.open_zarr(args.zarr_path)
    print(f"Store: {args.zarr_path}")
    print(f"Dims:  {dict(ds.sizes)}")
    print(f"Coords:{list(ds.coords)}")
    print("-" * 72)
    print(f"{'var':10s} {'shape':24s} {'NaN%':>6s} {'min':>11s} {'mean':>11s} {'max':>11s}")

    for var in ds.data_vars:
        da = ds[var]
        if "lat" not in da.dims or "lon" not in da.dims:
            continue  # skip bounds / scalar helpers
        sample = da.isel(time=args.time_idx) if "time" in da.dims else da
        vals = np.asarray(sample.values, dtype="float64")
        finite = vals[np.isfinite(vals)]
        nan_frac = np.mean(~np.isfinite(vals)) * 100
        if finite.size:
            print(f"{var:10s} {str(tuple(da.shape)):24s} {nan_frac:6.1f} "
                  f"{finite.min():11.3f} {finite.mean():11.3f} {finite.max():11.3f}")
        else:
            print(f"{var:10s} {str(tuple(da.shape)):24s} {nan_frac:6.1f}  (all NaN)")

        plot_map(da, var, os.path.join(out_dir, f"{var}_map.png"),
                 time_idx=args.time_idx)
        if "time" in da.dims:
            plot_timeseries(da, var, os.path.join(out_dir, f"{var}_timeseries.png"))
        if _level_dim(da) is not None:
            plot_profile(da, var, os.path.join(out_dir, f"{var}_profile.png"))

    print("-" * 72)
    print(f"Plots written to: {out_dir}")
    ds.close()


if __name__ == "__main__":
    main()
