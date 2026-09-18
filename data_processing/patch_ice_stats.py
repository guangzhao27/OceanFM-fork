"""
Recompute siconc / sithick normalisation stats over the FULL ocean, counting
ice-free water as a physical zero.

Why: GLORYS stores NaN for sea-ice fields in ice-free water, and the existing
stats were taken with xarray's skipna, i.e. over ice-covered points only. That
made `siconc`'s mean 0.82 — the concentration of typical pack ice — so the
loader's mean-fill told the model that the ~84% of the ocean with no ice has 82%
ice cover. Ice-free water is not missing data: concentration and thickness there
are genuinely 0.

Scope, deliberately narrow:
  * Only `siconc` and `sithick` are rewritten. Ice-free water has zero
    concentration and zero thickness — those are facts.
  * `usi` / `vsi` are NOT touched. The velocity OF ice where there is no ice is
    undefined, not zero — the same category as land. That case is handled by
    masking the loss to the ice footprint, not by inventing a value.
  * All other variables are copied through byte-identical.

Land is excluded entirely (it is undefined for every variable); only points
inside the 2D ocean mask contribute.

Usage:
    python data_processing/patch_ice_stats.py \
        --out /global/cfs/cdirs/m4259/OFM/ERA5_GLORY/era5_glorys_stats_icefix.nc
"""
import argparse
from pathlib import Path

import numpy as np
import xarray as xr
from omegaconf import OmegaConf

ICE_ZERO_VARS = ("siconc", "sithick")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/oasis_era5_glorys_config.yaml")
    ap.add_argument("--sample-years", type=int, nargs="+", default=[1993, 2003, 2013],
                    help="Same years the original stats sampled.")
    ap.add_argument("--time-stride", type=int, default=5,
                    help="Use every Nth day. A mean/std over ~9M spatial points "
                         "is not short of samples; this only bounds I/O.")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    x = OmegaConf.load(args.config).xarray
    old = xr.open_dataset(str(x.external_stats_path))

    mask_ds = xr.open_dataset(str(x.ocean_mask_2d_path))
    ocean = mask_ds[list(mask_ds.data_vars)[0]].values.astype(bool)
    n_ocean = int(ocean.sum())
    print(f"ocean points: {n_ocean:,} ({100*n_ocean/ocean.size:.2f}% of grid)")

    new = old.copy(deep=True)
    for var in ICE_ZERO_VARS:
        tot = tot2 = 0.0
        n = 0
        n_ice = 0
        for year in args.sample_years:
            p = Path(str(x.zarr_dir)) / str(x.zarr_pattern).format(year=year)
            ds = xr.open_zarr(str(p))
            nt = ds.sizes["time"]
            for ti in range(0, nt, args.time_stride):
                a = ds[var].isel(time=ti).values
                finite = np.isfinite(a)
                # ice-free ocean -> physical zero; land contributes nothing
                v = np.where(finite, a, 0.0)[ocean]
                tot += float(v.sum())
                tot2 += float((v.astype(np.float64) ** 2).sum())
                n += v.size
                n_ice += int((finite & ocean).sum())
            ds.close()

        mean = tot / n
        var_ = max(tot2 / n - mean ** 2, 0.0)
        std = float(np.sqrt(var_))
        o_m, o_s = float(old[f"{var}_mean"]), float(old[f"{var}_std"])
        p_ice = n_ice / n

        # Cross-check against the analytic relation: with the ice-free points set
        # to 0, mean must equal p_ice * old_mean (old stats being conditional on
        # ice). A mismatch would mean the old stats are not what we think.
        expect = p_ice * o_m
        print(f"\n{var}:")
        print(f"  ice fraction of ocean      : {100*p_ice:.2f}%")
        print(f"  old (ice-covered only)     : mean {o_m:.4f}  std {o_s:.4f}")
        print(f"  new (full ocean, ice-free=0): mean {mean:.4f}  std {std:.4f}")
        print(f"  analytic check p*old_mean  : {expect:.4f}  "
              f"(diff {abs(expect-mean):.2e})")
        print(f"  ice-free now encodes to    : z-score {(0-mean)/std:+.3f} "
              f"(was {(0-o_m)/o_s:+.3f} if filled with 0 physical, "
              f"but the loader filled it with the MEAN = z-score 0.000)")

        new[f"{var}_mean"] = xr.DataArray(np.float32(mean))
        new[f"{var}_std"] = xr.DataArray(np.float32(std))

    new.attrs["ice_zero_fill"] = (
        "siconc/sithick recomputed over the full ocean with ice-free water as a "
        "physical zero; usi/vsi deliberately unchanged (undefined without ice). "
        f"Sampled years {args.sample_years}, every {args.time_stride}th day."
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    new.to_netcdf(args.out)
    print(f"\n[stats] wrote {args.out}")

    untouched = [v for v in old.data_vars
                 if not any(v.startswith(f"{k}_") for k in ICE_ZERO_VARS)]
    same = all(np.allclose(np.asarray(old[v]), np.asarray(new[v]), equal_nan=True)
               for v in untouched)
    print(f"[check] {len(untouched)} other stat arrays unchanged: {same}")


if __name__ == "__main__":
    main()
