"""T0.5 -- AMOC forecasting from frozen OASIS latents (linear probe).

Design of record: `Agent Report/downstream_probe_design.md`. This is a probe, not
a fine-tune: nothing here touches model weights, and the model's decoder is
bypassed entirely. Inputs are the frozen backbone latents written by
`scripts/extract_oasis_latents.py`; the head is ridge regression.

The one thing that makes or breaks this experiment
--------------------------------------------------
Time does NOT break AMOC's circularity. `psi` is strongly autocorrelated day to
day and `psi(t)` is a linear functional of the model's own input, so a probe can
score a high raw correlation at any lead by decoding `psi(t)` and echoing it. It
would have forecast nothing. **`psi(t)` is therefore fed to every rung, the
baseline included, and the reported score is the partial correlation given
`psi(t)`** -- i.e. does the latent carry anything BEYOND persistence?

Either outcome is a result: winning means the representation holds more than
persistence, not winning means it holds persistence and no more.

Other decisions carried from the design doc:
  * Latitude-shared probe. `psi(y, z)` is the zonal-then-vertical integral of `v`
    AT latitude y, so the map "latent here -> psi here" is the same operator
    everywhere. Sharing turns latitude into sample count rather than into more
    outputs (ridge decomposes column-wise over targets, so per-latitude fits
    would not help any single latitude at all).
  * Targets are ANOMALIES against a per-location seasonal cycle. Against absolute
    `psi` a pooled probe scores well by fitting the mean structure versus
    latitude while understanding no variability.
  * The target is divided by `dx(phi) = R cos(phi) dlambda`, an analytic function
    of latitude the probe should not waste capacity on.
  * The equatorial band is excluded: this streamfunction produces measured
    +209/-150 Sv artifacts within ~15 deg of the equator (log.md 2026-07-21).
  * Cross-validation blocks by YEAR. Daily ocean fields decorrelate over days to
    months, so random splits put the same ocean state in both folds.
  * Significance is a t-test over per-YEAR out-of-fold partial correlations,
    never over rows. With ~22 latitude rows at 3.3 deg against AMOC's 5-10 deg
    meridional coherence, and strong within-year dependence, the independent
    units are the years, not the rows.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

R_EARTH = 6.371e6


class _ConcatRows:
    """Row-indexable view over several memmapped (n_i, tokens, dim) arrays.

    Never materialises the stack: 438 samples x 22032 tokens x 512 dims is ~10 GB
    in float16, and the login node has already OOM-killed a lightweight watcher.
    Features are built one sample at a time.
    """
    def __init__(self, arrs):
        self.arrs = arrs
        self.offsets = np.cumsum([0] + [a.shape[0] for a in arrs])
        self.shape = (int(self.offsets[-1]), *arrs[0].shape[1:])

    def __getitem__(self, i):
        k = int(np.searchsorted(self.offsets, i, side="right") - 1)
        return self.arrs[k][i - self.offsets[k]]


def token_grid(npz):
    """Map flattened latent tokens back to (level, lat_row, lon_col).

    The encoder emits `(B, L*Ht*Wt, D)` with `patch_res = (latent_levels,
    H//patch, W//patch)`, i.e. C-order over (level, lat, lon). `check_ordering`
    below verifies that empirically rather than trusting it.
    """
    lat_g, lon_g = npz["lat_grid"], npz["lon_grid"]
    p = int(npz["patch_size"])
    Ht, Wt = len(lat_g) // p, len(lon_g) // p
    lat_tok = lat_g[: Ht * p].reshape(Ht, p).mean(1)
    lon_tok = lon_g[: Wt * p].reshape(Wt, p).mean(1)
    return Ht, Wt, p, lat_tok, lon_tok


def check_ordering(Z, Ht, Wt, n_lev, lat_tok):
    """Sanity-check the (level, lat, lon) reshape.

    If the flattening order were wrong every probe feature would be drawn from
    the wrong ocean, and the failure would look exactly like "no signal". The
    test: reshaped correctly, the per-token latent magnitude must vary far more
    across LATITUDE than a random permutation of the same tokens would.
    """
    z = np.asarray(Z[0], dtype=np.float32).reshape(n_lev, Ht, Wt, -1)
    mag = np.linalg.norm(z, axis=-1).mean(0)          # (Ht, Wt)
    real = mag.mean(1).std()                           # spread across latitude
    rng = np.random.default_rng(0)
    perm = np.array([rng.permutation(mag.ravel()).reshape(Ht, Wt).mean(1).std()
                     for _ in range(20)])
    print(f"[check] latitudinal structure {real:.4f} vs shuffled "
          f"{perm.mean():.4f} +/- {perm.std():.4f}  -> ratio {real/perm.mean():.1f}x")
    if real < 3 * perm.mean():
        print("[check] WARNING: little latitudinal structure. The token reshape "
              "order may be wrong -- do not trust the probe result.")
    return mag


def seasonal_anomaly(y, times):
    """Remove mean + annual + semiannual harmonics per column of `y`."""
    doy = ((times - times.astype("datetime64[Y]")).astype("timedelta64[D]")
           .astype(float))
    w = 2 * np.pi * doy / 365.25
    D = np.column_stack([np.ones_like(w), np.cos(w), np.sin(w),
                         np.cos(2 * w), np.sin(2 * w)])
    coef, *_ = np.linalg.lstsq(D, y, rcond=None)
    return y - D @ coef


def ridge_fit(X, y, lam, n_free=0):
    """Ridge with the LAST `n_free` columns left unpenalised.

    The control psi(t) and the intercept must not be shrunk. Penalising them
    (the first version did) lets the PCA components stand in for a shrunk
    psi(t), and after psi(t) is partialled out the residual prediction
    anti-correlates with the target -- a k-dependent artifact that showed up as a
    partial r negative in 6/6 years at k=10 and could equally inflate large k.
    """
    n, p = X.shape
    pen = np.ones(p)
    if n_free:
        pen[-n_free:] = 0.0
    A = X.T @ X + lam * np.diag(pen)
    return np.linalg.solve(A, X.T @ y)


def demean_groups(v, groups):
    """Subtract each group's mean (groups: integer label per row)."""
    out = v.astype(np.float64).copy()
    for g in np.unique(groups):
        m = groups == g
        out[m] -= out[m].mean()
    return out


def partial_corr(pred, truth, ctrl):
    """Correlation of pred with truth after regressing psi(t) out of BOTH."""
    C = np.column_stack([np.ones_like(ctrl), ctrl])
    res = lambda v: v - C @ np.linalg.lstsq(C, v, rcond=None)[0]
    a, b = res(pred), res(truth)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent-dirs", nargs="+",
                    default=["Agent Report/Experiment data/latents"],
                    help="One or more extraction output dirs (one per year when "
                         "extraction was split by year); they are concatenated.")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--leads", type=int, nargs="+", default=[5, 10, 30, 90],
                    help="Lead times in DAYS; each must be a multiple of the "
                         "extraction stride.")
    ap.add_argument("--k-list", type=int, nargs="+", default=[10, 30, 100, 300],
                    help="PCA components. The claim only holds if the latent "
                         "curve beats the baseline at EVERY k.")
    ap.add_argument("--null-rotate-years", action="store_true",
                    help="Pipeline null: replace each sample's latent with the one "
                         "from the SAME day of the NEXT year (cyclic). Keeps the "
                         "feature distribution and seasonal phase, breaks the link "
                         "to the actual ocean state. A correct pipeline must score "
                         "~0 at every lead; a systematic value is method bias.")
    ap.add_argument("--feature-cache", default=None,
                    help="Optional .npy path: load the (sample,row,dim) feature "
                         "matrix if present, else build and save it.")
    ap.add_argument("--lat-band", type=float, nargs=2, default=[15.0, 70.0])
    ap.add_argument("--south-band", type=float, nargs=2, default=[-34.0, -15.0])
    args = ap.parse_args()

    npzs, Zs = [], []
    for dd in args.latent_dirs:
        d = Path(dd)
        nz = np.load(d / f"amoc_series_{args.tag}.npz", allow_pickle=True)
        zz = np.load(d / f"z_backbone_{args.tag}.npy", mmap_mode="r")
        npzs.append(nz); Zs.append(zz)
    npz = npzs[0]
    for nz in npzs[1:]:                       # grids must be identical to concatenate
        for key in ("lat", "depth", "lat_grid", "lon_grid", "patch_size", "stride"):
            if not np.array_equal(np.asarray(nz[key]), np.asarray(npz[key])):
                raise SystemExit(f"cannot concatenate: '{key}' differs across dirs")
    psi = np.concatenate([nz["psi_truth"] for nz in npzs])
    lat_psi, depth = npz["lat"], npz["depth"]
    times = np.concatenate([nz["times"] for nz in npzs]).astype("datetime64[D]")
    stride = int(npz["stride"])
    Z = _ConcatRows(Zs)
    # `open_memmap` pre-creates the full-size .npy, so an extraction that died
    # partway leaves a tail of zeros that a probe would silently consume as
    # features. The .npz is only written on clean completion, so a length
    # mismatch between the two is exactly that failure.
    if Z.shape[0] != psi.shape[0]:
        raise SystemExit(
            f"sample-count mismatch: z_backbone has {Z.shape[0]} rows but "
            f"amoc_series has {psi.shape[0]}. The latent file is from a "
            f"different (probably incomplete or superseded) extraction run — "
            f"re-extract before probing.")
    n_lev = Z.shape[1] // ((len(npz["lat_grid"]) // int(npz["patch_size"])) *
                           (len(npz["lon_grid"]) // int(npz["patch_size"])))
    Ht, Wt, p, lat_tok, lon_tok = token_grid(npz)
    print(f"samples {Z.shape[0]}  tokens {Z.shape[1]} = {n_lev}x{Ht}x{Wt}  "
          f"dim {Z.shape[2]}  stride {stride} d")
    check_ordering(Z, Ht, Wt, n_lev, lat_tok)

    # --- token rows to use: Atlantic mid-latitudes, equator excluded ---
    keep = (((lat_tok >= args.lat_band[0]) & (lat_tok <= args.lat_band[1])) |
            ((lat_tok >= args.south_band[0]) & (lat_tok <= args.south_band[1])))
    rows = np.where(keep)[0]
    atl = (lon_tok >= 280.0) | (lon_tok <= 20.0)
    print(f"usable latitude rows {len(rows)} ({lat_tok[rows].min():.1f}.."
          f"{lat_tok[rows].max():.1f} deg)  Atlantic lon tokens {atl.sum()}/{Wt}")

    # --- targets: psi per token row, all depths, divided by dx(phi) ---
    half = (lat_tok[0] - lat_tok[1]) / 2 if Ht > 1 else 1.0
    Y = np.full((len(times), len(rows), len(depth)), np.nan, dtype=np.float64)
    for r, j in enumerate(rows):
        m = np.abs(lat_psi - lat_tok[j]) <= abs(half)
        if m.sum() == 0:
            continue
        dx = R_EARTH * np.cos(np.deg2rad(lat_tok[j]))
        Y[:, r, :] = psi[:, :, m].mean(-1).T.T / dx * 1e6   # Sv -> m^2/s per rad
    good = np.isfinite(Y).all(axis=(0, 2))
    rows, Y = rows[good], Y[:, good]
    print(f"rows with psi coverage: {len(rows)}")

    # --- features: Atlantic-sector mean latent per (sample, row) ---
    cache = Path(args.feature_cache) if args.feature_cache else None
    if cache is not None and cache.exists():
        X = np.load(cache)
        print(f"[cache] loaded features from {cache}")
    else:
        X = np.empty((len(times), len(rows), n_lev * Z.shape[2]), dtype=np.float32)
        for i in range(len(times)):
            z = np.asarray(Z[i], dtype=np.float32).reshape(n_lev, Ht, Wt, -1)
            X[i] = z[:, rows][:, :, atl].mean(2).transpose(1, 0, 2).reshape(len(rows), -1)
        if cache is not None:
            np.save(cache, X)
            print(f"[cache] saved features to {cache}")
    if args.null_rotate_years:
        yrs = times.astype("datetime64[Y]").astype(int)
        per_year = np.bincount(yrs - yrs.min())
        if len(set(per_year)) != 1:
            raise SystemExit(f"--null-rotate-years needs equal samples per year, got {per_year}")
        X = np.roll(X, -int(per_year[0]), axis=0)
        print(f"[null] features rotated by one year ({per_year[0]} samples)")
    print(f"feature matrix {X.shape}")

    # --- AMOC index per (date, row); anomalies are computed INSIDE each fold ---
    idx_raw = Y.max(-1)                                   # (time, row)

    years = times.astype("datetime64[Y]").astype(int) + 1970
    uy = np.unique(years)
    print(f"years {uy}  -> {len(uy)}-fold leave-one-year-out, everything fitted in-fold\n")

    # Everything that sees data is fitted on the TRAINING years only: the seasonal
    # cycle, the feature standardisation, the PCA rotation and the ridge. The first
    # version fitted the first three on all years, and a rotated-year feature null
    # (features from the same day of a different year) then scored a SYSTEMATIC
    # negative partial r (-0.03..-0.10, 0/6 years positive) -- method bias, not
    # physics. Pairs are also kept within one calendar year, so a Dec source never
    # pairs with a Jan target that sits in a training year (or vice versa).
    doy = ((times - times.astype("datetime64[Y]")).astype("timedelta64[D]").astype(float))
    w_ = 2 * np.pi * doy / 365.25
    Dsn = np.column_stack([np.ones_like(w_), np.cos(w_), np.sin(w_), np.cos(2 * w_), np.sin(2 * w_)])
    tmap = {t: i for i, t in enumerate(times)}
    n_r = len(rows)

    print(f"{'lead':>6s} {'k':>5s} {'within_mean':>12s} {'pos':>5s} {'t(n-1)':>7s}   per-year (within-row temporal partial r | psi(t))")
    for lead in args.leads:
        if lead % stride:
            print(f"  (skip lead {lead}: not a multiple of stride {stride})")
            continue
        pairs = [(i, tmap[t + np.timedelta64(lead, "D")]) for i, t in enumerate(times)
                 if t + np.timedelta64(lead, "D") in tmap]
        si = np.array([a for a, _ in pairs]); ti = np.array([b for _, b in pairs])
        same_year = years[si] == years[ti]
        si, ti = si[same_year], ti[same_year]
        res = {k: [] for k in args.k_list}
        for y0 in uy:
            dtr = years != y0
            coef, *_ = np.linalg.lstsq(Dsn[dtr], idx_raw[dtr], rcond=None)
            A = idx_raw - Dsn @ coef                      # in-fold anomalies (time, row)
            tr = years[si] != y0; te = years[si] == y0
            Xtr = X[si[tr]].reshape(-1, X.shape[-1]).astype(np.float64)
            Xte = X[si[te]].reshape(-1, X.shape[-1]).astype(np.float64)
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
            Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
            _, _, Vt = np.linalg.svd(Xtr, full_matrices=False)
            ytr = A[ti[tr]].reshape(-1); ctr = A[si[tr]].reshape(-1)
            yte = A[ti[te]].reshape(-1); cte = A[si[te]].reshape(-1)
            rte = np.tile(np.arange(n_r), int(te.sum()))
            for k in args.k_list:
                kk = min(k, Vt.shape[0])
                Ptr = Xtr @ Vt[:kk].T; Pte = Xte @ Vt[:kk].T
                w = ridge_fit(np.column_stack([Ptr, ctr, np.ones(len(ctr))]), ytr, 1.0, n_free=2)
                pte = np.column_stack([Pte, cte, np.ones(len(cte))]) @ w
                res[k].append(partial_corr(demean_groups(pte, rte), demean_groups(yte, rte),
                                           demean_groups(cte, rte)))
        for k in args.k_list:
            per = np.array(res[k])
            tstat = per.mean() / (per.std(ddof=1) / np.sqrt(len(per)) + 1e-12)
            print(f"{lead:6d} {k:5d} {per.mean():+12.3f} {int((per > 0).sum()):3d}/{len(per)} "
                  f"{tstat:+7.2f}   {np.round(per, 2)}")


if __name__ == "__main__":
    main()
