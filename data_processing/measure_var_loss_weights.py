"""
Measure `training.var_loss_weights` for the RESIDUAL training arm.

Why this is needed
------------------
Under residual prediction the model's target is the one-day tendency, so each
variable's loss at initialisation is proportional to `E[(dx/sigma)^2]` — that is,
to how *unpredictable by persistence* the variable is in its own z-units. Fast
weather-driven fields (ice drift, ocean currents, mixed-layer depth) then swamp
the slow autocorrelated tracers that set the density field driving AMOC, and with
equal weights `thetao`/`so` receive essentially no gradient.

Setting `var_loss_weights[v] = 1 / E[(dx/sigma_v)^2]` makes every variable start
at a loss of 1.0. This is the same fix as normalising the target by the tendency
std, applied per VARIABLE rather than per depth level — per-depth would also
amplify the abyss (where the daily change is largely numerical noise) by ~46x.

Without residual this script is unnecessary: z-scoring the absolute state already
gives `E[z^2] ~ 1` for every variable. `--absolute` reports that as a check.

Each variable is measured over exactly the domain the loss scores it on:
  * `usi`/`vsi`  -> ice footprint only, taken from `siconc` at the TARGET step
                   (siconc's NaN convention is stable across the record; usi's
                   is NOT -- it breaks at 2016)
  * `siconc`/`sithick` -> whole ocean, ice-free water zero-filled (it is a real 0)
  * other 2D    -> whole ocean
  * 3D          -> per level, then combined with the same depth weight the loss
                   uses, w_l = [dz_l * (sigma_l/sigma_ref)^2]^alpha
All spatial means carry the cos(lat) cell-area weight, as the loss does.

Train years only — normalisation constants must never be fitted to val/test.

Usage:
    python data_processing/measure_var_loss_weights.py
    python data_processing/measure_var_loss_weights.py --absolute   # Arm 1 check
"""
import argparse
import json

import numpy as np
import xarray as xr
from omegaconf import OmegaConf

ICE_VEL = ("usi", "vsi")
ICE_ZERO = ("siconc", "sithick")
ICE_REF = "siconc"


def layer_thickness(depths: np.ndarray) -> np.ndarray:
    """dz from level midpoints — mirrors src/train/loss.py:layer_thickness."""
    mid = (depths[1:] + depths[:-1]) / 2
    edges = np.concatenate([[0.0], mid, [depths[-1] + (depths[-1] - depths[-2]) / 2]])
    return np.diff(edges).clip(min=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/oasis_era5_glorys_config.yaml")
    ap.add_argument("--years", type=int, nargs="+", default=[1996, 2003, 2010, 2016],
                    help="Train years only; span both sides of the 2016 break.")
    ap.add_argument("--days", type=int, nargs="+", default=[45, 135, 225, 315],
                    help="Day-of-year starts, one per season.")
    ap.add_argument("--alpha", type=float, default=0.0,
                    help="Depth weight exponent; must match training.alpha.")
    ap.add_argument("--absolute", action="store_true",
                    help="Measure E[z^2] of the absolute state (the no-residual arm) "
                         "instead of the tendency.")
    ap.add_argument("--out", default=None, help="Optional JSON output path.")
    args = ap.parse_args()

    x = OmegaConf.load(args.config).xarray
    train_years = set(int(y) for y in x.train_years)
    leaked = [y for y in args.years if y not in train_years]
    if leaked:
        raise SystemExit(f"refusing to measure from non-train years: {leaked}")

    st = xr.open_dataset(str(x.external_stats_path))
    mask_ds = xr.open_dataset(str(x.ocean_mask_2d_path))
    ocean = mask_ds[list(mask_ds.data_vars)[0]].values.astype(bool)
    D = [int(i) for i in x.depth_indices]
    v2 = [v for v in x.var_2d_names if v not in set(x.exclude_vars_from_loss)]
    v3 = list(x.var_3d_names)

    print(f"stats : {x.external_stats_path}")
    print(f"years : {args.years}   days: {args.days}   alpha: {args.alpha}")
    print(f"mode  : {'absolute state E[z^2]' if args.absolute else 'tendency E[(dx/sigma)^2]'}")
    print(f"vars  : {v2} + {v3}\n")

    acc: dict[str, list[float]] = {}
    for year in args.years:
        ds = xr.open_zarr(f"{x.zarr_dir}/{str(x.zarr_pattern).format(year=year)}")
        lat = ds.lat.values.astype(np.float64)
        w = np.cos(np.deg2rad(lat)).clip(0)[:, None]
        depths = ds.depth.values[D].astype(np.float64)
        dz = layer_thickness(depths)

        for t0 in args.days:
            t1 = t0 if args.absolute else t0 + 1
            # Ice footprint at the TARGET step, from siconc — never from usi.
            ice_fp = np.isfinite(ds[ICE_REF].isel(time=t1).values) & ocean

            for v in v2:
                m = float(st[f"{v}_mean"].values)
                s = max(float(st[f"{v}_std"].values), 1e-8)
                a = ds[v].isel(time=t0).values.astype(np.float64)
                b = ds[v].isel(time=t1).values.astype(np.float64)
                if v in ICE_ZERO:  # ice-free water is a physical zero
                    a = np.where(~np.isfinite(a) & ocean, 0.0, a)
                    b = np.where(~np.isfinite(b) & ocean, 0.0, b)
                valid = np.isfinite(a) & np.isfinite(b) & ocean
                if v in ICE_VEL:
                    valid &= ice_fp
                d = ((b - m) / s) ** 2 if args.absolute else ((b - a) / s) ** 2
                acc.setdefault(v, []).append(
                    float((np.where(valid, d, 0.0) * w).sum() / (w * valid).sum())
                )

            for v in v3:
                ml = np.asarray(st[f"{v}_mean"].values, float)[D]
                sl = np.maximum(np.asarray(st[f"{v}_std"].values, float)[D], 1e-8)
                a = ds[v].isel(time=t0, depth=D).values.astype(np.float64)
                b = ds[v].isel(time=t1, depth=D).values.astype(np.float64)
                valid = np.isfinite(a) & np.isfinite(b)
                num = (b - ml[:, None, None]) if args.absolute else (b - a)
                d = (num / sl[:, None, None]) ** 2
                per = (np.where(valid, d, 0.0) * w[None]).sum(axis=(1, 2)) / np.clip(
                    (w[None] * valid).sum(axis=(1, 2)), 1e-12, None
                )
                live = (w[None] * valid).sum(axis=(1, 2)) > 0
                # Same depth weight the loss applies.
                sref = float(np.sqrt(max(np.mean(sl ** 2 + ml ** 2) - ml.mean() ** 2, 1e-8)))
                wl = (dz * (sl / sref) ** 2) ** args.alpha
                acc.setdefault(v, []).append(
                    float((per[live] * wl[live]).sum() / wl[live].sum())
                )
        ds.close()
        print(f"  {year} done")

    stat = {v: (float(np.mean(a)), float(np.std(a))) for v, a in acc.items()}
    tot = sum(m for m, _ in stat.values())
    print(f"\n{'variable':10s} {'init loss':>12s} {'sd across':>11s} {'share':>8s} "
          f"{'weight 1/loss':>14s}")
    for v in v2 + v3:
        m, sd = stat[v]
        print(f"{v:10s} {m:12.6f} {sd:11.6f} {m / tot * 100:7.2f}% {1 / m:14.2f}")
    ice = sum(stat[v][0] for v in ICE_ZERO + ICE_VEL)
    print(f"\n  ice (4 vars)  : {ice / tot * 100:5.2f}%")
    print(f"  3D  (4 vars)  : {sum(stat[v][0] for v in v3) / tot * 100:5.2f}%")
    print(f"  thetao + so   : {(stat['thetao'][0] + stat['so'][0]) / tot * 100:5.2f}%")

    if not args.absolute:
        weights = {v: round(1.0 / stat[v][0], 4) for v in v2 + v3}
        print("\n# paste into configs/oasis_era5_glorys_config.yaml under training:")
        print("  var_loss_weights:")
        for v in v2 + v3:
            print(f"    {v}: {weights[v]}")
        if args.out:
            with open(args.out, "w") as f:
                json.dump({"weights": weights,
                           "init_loss": {v: stat[v][0] for v in v2 + v3},
                           "years": args.years, "days": args.days,
                           "alpha": args.alpha,
                           "stats_file": str(x.external_stats_path)}, f, indent=2)
            print(f"\n[out] {args.out}")


if __name__ == "__main__":
    main()
