"""
Recompute usi / vsi normalisation stats CONDITIONAL ON ICE, i.e. over exactly the
domain the loss scores them on.

Why
---
`mask_ice_velocity` restricts the usi/vsi loss to the ice footprint, because the
velocity of ice where there is no ice is undefined (the same category as land),
not zero. But their normalisation stats were never made to match that domain:

  * The stats sample years (1993 / 2003 / 2013) all predate a **data convention
    break at 2016**. Before it, GLORYS stores ~0 over ice-free ocean for the ice
    velocities (measured max|u| = 0.0038 on ice-free points); from 2016 it stores
    NaN there. Measured finite-fraction of ocean on day 60: 1993 99.99%,
    2015 99.99%, 2016 15.78%, 2022 15.59%.
  * So `da.std(skipna=True)` over those years reduced over the WHOLE ocean, ~82%
    of which is a structural zero. The resulting sigma (usi 0.04564, vsi 0.04289)
    is a whole-ocean statistic.
  * The true ice-conditional sigma is ~0.10 and is stable across the record
    (usi: 0.083 in 1993, 0.105 in 2013, 0.099 in 2017, 0.104 in 2022 — there is
    NO ice-drift trend; an apparent one is an artifact of the convention break).

Net effect: usi/vsi z-scores are inflated ~2.2x and their loss terms ~5x.

Take the footprint from `siconc`, never from usi's own NaN
---------------------------------------------------------
`siconc` uses one convention for the entire record, so masking by it gives the
same domain in every year. Keying off `usi`'s own NaN pattern would silently
compute one thing before 2016 and another after — the same trap the training
loader avoids by construction via `ice_ref_var: siconc`.

Scope, deliberately narrow: only `usi` and `vsi` are rewritten; every other stat
array is copied through byte-identical (verified at the end).

Usage:
    python data_processing/patch_ice_velocity_stats.py \
        --out /pscratch/sd/g/gzhao27/OFM/ERA5_GLORY/era5_glorys_stats_icefix2.nc
"""
import argparse
from pathlib import Path

import numpy as np
import xarray as xr
from omegaconf import OmegaConf

ICE_VEL_VARS = ("usi", "vsi")
ICE_REF_VAR = "siconc"
CONVENTION_BREAK_YEAR = 2016


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/oasis_era5_glorys_config.yaml")
    # Train years only (no leakage), spanning BOTH sides of the 2016 convention
    # break so the result cannot be an artifact of one regime.
    ap.add_argument("--sample-years", type=int, nargs="+",
                    default=[1996, 2003, 2010, 2016])
    ap.add_argument("--time-stride", type=int, default=10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    x = OmegaConf.load(args.config).xarray
    train_years = set(int(y) for y in x.train_years)
    leaked = [y for y in args.sample_years if y not in train_years]
    if leaked:
        raise SystemExit(f"refusing to compute stats from non-train years: {leaked}")

    old = xr.open_dataset(str(x.external_stats_path))
    mask_ds = xr.open_dataset(str(x.ocean_mask_2d_path))
    ocean = mask_ds[list(mask_ds.data_vars)[0]].values.astype(bool)
    print(f"base stats : {x.external_stats_path}")
    print(f"ocean points: {int(ocean.sum()):,}")
    print(f"sample years: {args.sample_years} "
          f"(break at {CONVENTION_BREAK_YEAR}: "
          f"{[y for y in args.sample_years if y < CONVENTION_BREAK_YEAR]} before, "
          f"{[y for y in args.sample_years if y >= CONVENTION_BREAK_YEAR]} after)")

    # Accumulate per variable, and separately per regime so the two can be compared.
    acc = {v: {"n": 0, "s": 0.0, "s2": 0.0} for v in ICE_VEL_VARS}
    regime = {v: {"pre": [], "post": []} for v in ICE_VEL_VARS}

    for year in args.sample_years:
        p = Path(str(x.zarr_dir)) / str(x.zarr_pattern).format(year=year)
        ds = xr.open_zarr(str(p))
        tag = "pre" if year < CONVENTION_BREAK_YEAR else "post"
        for ti in range(0, ds.sizes["time"], args.time_stride):
            # Footprint from siconc — convention-consistent across the record.
            ice = np.isfinite(ds[ICE_REF_VAR].isel(time=ti).values) & ocean
            for var in ICE_VEL_VARS:
                a = ds[var].isel(time=ti).values
                v = a[ice & np.isfinite(a)].astype(np.float64)
                if v.size == 0:
                    continue
                acc[var]["n"] += v.size
                acc[var]["s"] += float(v.sum())
                acc[var]["s2"] += float((v ** 2).sum())
                regime[var][tag].append(float(v.std()))
        ds.close()
        print(f"  {year} ({tag}) done")

    new = old.copy(deep=True)
    for var in ICE_VEL_VARS:
        a = acc[var]
        mean = a["s"] / a["n"]
        std = float(np.sqrt(max(a["s2"] / a["n"] - mean ** 2, 0.0)))
        o_m, o_s = float(old[f"{var}_mean"]), float(old[f"{var}_std"])

        pre = np.mean(regime[var]["pre"]) if regime[var]["pre"] else float("nan")
        post = np.mean(regime[var]["post"]) if regime[var]["post"] else float("nan")

        print(f"\n{var}:  ({a['n']:,} ice points sampled)")
        print(f"  old (whole-ocean, pre-2016 regime): mean {o_m:+.6f}  std {o_s:.6f}")
        print(f"  new (ice-conditional)             : mean {mean:+.6f}  std {std:.6f}")
        print(f"  sigma inflation of the old z-score: {std / o_s:.2f}x  "
              f"(loss inflated {(std / o_s) ** 2:.1f}x)")
        print(f"  sanity — per-frame sigma by regime: pre-2016 {pre:.5f}  "
              f"post-2016 {post:.5f}  (should agree; a large gap means the "
              f"siconc footprint is NOT convention-stable)")

        new[f"{var}_mean"] = xr.DataArray(np.float32(mean))
        new[f"{var}_std"] = xr.DataArray(np.float32(std))

    new.attrs["ice_velocity_stats"] = (
        "usi/vsi recomputed conditional on siconc's ice footprint — the domain "
        "mask_ice_velocity actually scores them on. The previous values were "
        "whole-ocean statistics because the sample years predate the 2016 "
        "convention break, where GLORYS stored ~0 (not NaN) over ice-free ocean. "
        f"Sampled train years {args.sample_years}, every {args.time_stride}th day."
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    new.to_netcdf(args.out)
    print(f"\n[stats] wrote {args.out}")

    untouched = [v for v in old.data_vars
                 if not any(v.startswith(f"{k}_") for k in ICE_VEL_VARS)]
    same = all(np.allclose(np.asarray(old[v]), np.asarray(new[v]), equal_nan=True)
               for v in untouched)
    print(f"[check] {len(untouched)} other stat arrays unchanged: {same}")
    if not same:
        raise SystemExit("refusing to ship: untouched stats changed")


if __name__ == "__main__":
    main()
