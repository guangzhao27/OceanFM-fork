"""
Evaluate a trained OASIS ERA5+GLORYS checkpoint.

Two things, both using the checkpoint's post-fix (commit 1a33e27) val loss:

  1. Per-variable validation metrics (MAE in z-score units, relative RMSE,
     approximate physical-unit MAE) on the SAME val_sampling_rate=0.1 fixed
     subset used during training (seed=4321), so results are directly
     comparable to the training wandb curve.

  2. Autoregressive rollout: at every step, the 8 ERA5 atmospheric forcing
     variables are teacher-forced from ground truth; the 11 GLORYS ocean
     variables are fed back from the model's own prior prediction. Reports
     per-step / per-variable loss and plots raw (physical-unit)
     prediction-vs-ground-truth maps.

Single GPU, no DeepSpeed/distributed — loads weights via
deepspeed.utils.zero_to_fp32.get_fp32_state_dict_from_zero_checkpoint, same
pattern as scripts/diag_val_divergence.py.

Usage:
    python scripts/eval_oasis_rollout.py \
        --checkpoint checkpoints/oasis_d26_S_run01 --tag global_step6500 \
        --output-dir "Agent Report/high-res"
"""
import argparse
import gc
import sys
from pathlib import Path
from datetime import timedelta
from collections import defaultdict

repo_root = Path(__file__).resolve().parent.parent
sys.path.append(str(repo_root))

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint

from src.models.oasis_wrappers import build_oasis_model
from src.models.oasis import Batch as OASISBatch, Metadata as OASISMetadata
from src.data.era5_glorys_dataset import Era5GlorysZarrDataset
from src.data.loaders import collate_xarray_aurora
from src.train.loss import (
    next_step_loss, next_step_metrics, _crop_to_pred, mse_ignore_nan,
    layer_thickness as _layer_dz_impl,
)
from src.train.amoc import amoc_from_batch
# Rollout step shared with the pinned benchmark, so both scripts feed the model
# the same states: land reset to 0 and ice velocity zeroed off the predicted ice.
from scripts.eval_oasis_mae_table import advance, build_hygiene


def _layer_dz(levels, device):
    return _layer_dz_impl(levels, device, torch.float32)


def _denorm_vo(batch, val_ds, var="vo"):
    """Return a shallow copy of `batch` with `vo` back in m/s.

    The dataset z-scores per depth (x-mean)/std; AMOC integrates the velocity
    itself, so it has to be undone before the streamfunction is formed.
    """
    if var not in batch.atmos_vars:
        return batch
    st = val_ds.stats_3d[var]
    v = batch.atmos_vars[var]
    mean = torch.as_tensor(np.asarray(st["mean"], dtype=np.float32),
                           device=v.device).view(1, 1, -1, 1, 1)
    std = torch.as_tensor(np.asarray(st["std"], dtype=np.float32),
                          device=v.device).view(1, 1, -1, 1, 1)
    out = dict(batch.atmos_vars)
    out[var] = v.float() * std + mean
    return OASISBatch(surf_vars=batch.surf_vars, static_vars=batch.static_vars,
                      atmos_vars=out, metadata=batch.metadata)

UNITS = {
    "zos": "m", "bottomT": "degC", "mlotst": "m", "siconc": "frac",
    "sithick": "m", "usi": "m/s", "vsi": "m/s",
    "thetao": "degC", "so": "psu", "uo": "m/s", "vo": "m/s",
}


def patch_oasis_batch():
    """Same monkeypatch as ds_oasis_era5_glorys_train.py: dataset already
    z-scores (normalise/unnormalise -> no-op), and Batch.type casts only the
    float data tensors so bf16 never touches lat/lon/time."""
    OASISBatch.normalise = lambda self, surf_stats=None: self
    OASISBatch.unnormalise = lambda self, surf_stats=None: self

    def _type_data_only(self, t):
        _c = lambda x: x.type(t) if torch.is_floating_point(x) else x
        return OASISBatch(
            surf_vars={k: _c(v) for k, v in self.surf_vars.items()},
            static_vars={k: _c(v) for k, v in self.static_vars.items()},
            atmos_vars={k: _c(v) for k, v in self.atmos_vars.items()},
            metadata=self.metadata,
        )
    OASISBatch.type = _type_data_only


def load_checkpoint(model, ckpt_dir, tag):
    sd = get_fp32_state_dict_from_zero_checkpoint(ckpt_dir, tag=tag)

    def _fix(k):
        k = k.replace("._checkpoint_wrapped_module", "")
        for p in ("module.", "_forward_module."):
            if k.startswith(p):
                k = k[len(p):]
        return k

    sd = {_fix(k): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[ckpt] loaded {ckpt_dir}/{tag}: {len(missing)} missing, {len(unexpected)} unexpected keys")
    if missing:
        print("  missing (first 5):", missing[:5])
    if unexpected:
        print("  unexpected (first 5):", unexpected[:5])

    # A non-strict load silently DROPS anything the model has no slot for. For the
    # decoder's per-level gain that turns every gain into an implicit 1 and scores a
    # different model than the one that was trained -- the same silent scheme
    # mismatch as the `--residual` bug. Refuse it instead.
    dropped = [k for k in unexpected if "atmos_gain" in k]
    if dropped:
        raise SystemExit(
            f"This checkpoint was trained WITH the decoder's per-level gain "
            f"({len(dropped)} tensors) but the model was built without it, so the "
            f"gains would be dropped and every level scored at gain 1. "
            f"Pass --per-level-gain."
        )
    if any("atmos_gain" in k for k in missing):
        print("[ckpt] NOTE: --per-level-gain is on but this checkpoint has no gain; "
              "the gains stay at their initialisation of 1, which is equivalent to "
              "not using the gain at all.")
    return model


def subsample_indices(n, rate, seed):
    g = torch.Generator().manual_seed(seed)
    k = max(1, int(n * rate))
    return torch.randperm(n, generator=g)[:k].tolist()


def _masked_reduce(pred, tgt, dim, valid=None, kind="mse"):
    """MSE or MAE over `dim`, counting only positions in `valid`.

    `valid` defaults to `isfinite(tgt)` — which reproduces
    src.train.loss.mse_ignore_nan exactly (minus its scalar-denom assert, so
    partial reductions such as per-depth also work).

    NB for this dataset: the loader masks land to NaN and THEN normalises, and
    `_norm_*` fills NaN with the mean — so by the time the target reaches here
    it is finite everywhere and `isfinite` selects the whole grid, land
    included. Pass an explicit ocean `valid` mask to get ocean-only numbers.

    Returns (reduced, denom) so callers can volume-weight or detect empty
    levels (the 5727.9 m level has zero ocean points).
    """
    if valid is None:
        valid = torch.isfinite(tgt)
    diff = (pred - tgt)
    diff = diff.pow(2) if kind == "mse" else diff.abs()
    diff = diff.masked_fill(~valid, 0.0)
    denom = valid.sum(dim=dim)
    return diff.sum(dim=dim) / denom.clamp_min(1), denom


def _masked_mse(pred, tgt, dim, valid=None):
    return _masked_reduce(pred, tgt, dim, valid=valid, kind="mse")[0]


def assert_land_is_zero(tgt, ocean_mask, name):
    """Self-check: every point the mask calls land must be EXACTLY 0 in the
    normalised target (land -> NaN -> filled with the mean -> 0 after z-score).

    Catches a flipped/rolled mask (the orientation bug CLAUDE.md warns about)
    and any wrong assumption about the fill, before either can silently produce
    plausible-looking but wrong ocean-only numbers.
    """
    land = (~ocean_mask.bool()).expand_as(tgt)
    if not land.any():
        return
    bad = int((tgt.masked_select(land) != 0).sum().item())
    if bad:
        raise AssertionError(
            f"[mask-check] {name}: {bad} points the ocean mask calls LAND are "
            f"non-zero in the normalised target. The mask is misaligned with the "
            f"data (orientation/roll) or the NaN-fill assumption is wrong — "
            f"ocean-only metrics would be meaningless. Aborting."
        )




# ---------------------------------------------------------------------------
# Task 1: per-variable validation metrics
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_val_metrics(model, val_ds, indices, exclude_vars, device,
                    ocean_2d_names=(), ocean_3d_names=()):
    """Validation metrics computed BOTH ways in one forward pass:

      * all-grid  — land included (what next_step_loss actually optimizes today,
                    because the loader's NaN-fill defeats mse_ignore_nan)
      * ocean-only — land excluded via the dataset's ocean masks

    Returns (mean_metrics, n, stats) where stats holds, per variable:
      mse_all / mse_ocean          scalar MSE in z-score space
      mae_ocean                    scalar MAE in z-score space
      depth_mse_ocean[name]        (L,) per-depth ocean-only MSE   (3D only)
      depth_mae_ocean[name]        (L,) per-depth ocean-only MAE   (3D only)
      depth_npts[name]             (L,) ocean point count per level (3D only)
    """
    model.eval()
    sums = defaultdict(float)
    acc = {
        "mse_all": defaultdict(float), "mse_ocean": defaultdict(float),
        "mae_all": defaultdict(float), "mae_ocean": defaultdict(float),
    }
    depth = {"mse": {}, "mae": {}, "npts": {}}
    spatial = {}                       # var -> (H,W) accumulated squared error
    monthly = defaultdict(lambda: defaultdict(float))   # month -> var -> mse
    monthly_n = defaultdict(int)
    amoc_rows = []                     # per-sample AMOC index, pred vs truth
    psi_sum = {"pred": None, "tgt": None}
    psi_lat = None
    checked = False
    n = 0
    for idx in indices:
        inp, tgt = val_ds[idx]
        batch_in, batch_tgt = collate_xarray_aurora([(inp, tgt)])
        batch_tgt = batch_tgt.to(device)
        pred = model(batch_in)  # forward casts+moves batch internally (see model.py:237-240)
        month = batch_tgt.metadata.time[0].month
        monthly_n[month] += 1
        loss = next_step_loss(pred, batch_tgt, exclude_vars=exclude_vars)
        metrics = next_step_metrics(pred, batch_tgt, exclude_vars=exclude_vars)
        sums["loss"] += float(loss.item())
        for k, v in metrics.items():
            sums[k] += v

        # Ocean masks, cropped the same way the prediction is (Batch.crop drops
        # the last lat row at patch 40) and moved to the compute device.
        m2d = val_ds.ocean_mask_2d.to(device)            # (1, H, W)
        m3d = val_ds.ocean_mask_3d.to(device)            # (L, H, W)

        for name in ocean_2d_names:
            p = pred.surf_vars[name].float()
            t = _crop_to_pred(batch_tgt.surf_vars[name], p).float()
            ocean = _crop_to_pred(m2d, p).bool()          # (1, H', W')
            if not checked:
                assert_land_is_zero(t, ocean, name)
            ov = ocean.expand_as(t)
            acc["mse_all"][name]   += float(_masked_mse(p, t, dim=(-2, -1)).mean().item())
            acc["mse_ocean"][name] += float(_masked_mse(p, t, dim=(-2, -1), valid=ov).mean().item())
            acc["mae_all"][name]   += float(_masked_reduce(p, t, (-2, -1), kind="mae")[0].mean().item())
            acc["mae_ocean"][name] += float(_masked_reduce(p, t, (-2, -1), valid=ov, kind="mae")[0].mean().item())

        for name in ocean_3d_names:
            p = pred.atmos_vars[name].float()
            t = _crop_to_pred(batch_tgt.atmos_vars[name], p).float()
            ocean = _crop_to_pred(m3d, p).bool()          # (L, H', W')
            if not checked:
                assert_land_is_zero(t, ocean, name)
            ov = ocean.expand_as(t)

            flat = lambda x: x.mean(dim=tuple(range(x.dim() - 1)))  # (B,T,L) -> (L,)
            mse_l_all, _        = _masked_reduce(p, t, (-2, -1), kind="mse")
            mse_l_oc, denom_l   = _masked_reduce(p, t, (-2, -1), valid=ov, kind="mse")
            mae_l_oc, _         = _masked_reduce(p, t, (-2, -1), valid=ov, kind="mae")
            mse_l_all, mse_l_oc, mae_l_oc = flat(mse_l_all), flat(mse_l_oc), flat(mae_l_oc)
            npts = denom_l.reshape(-1, denom_l.shape[-1])[0].float()  # (L,) same every b,t

            acc["mse_all"][name]   += float(mse_l_all.mean().item())
            # Volume-weighted so empty/near-empty levels cannot skew the scalar
            # (the 5727.9 m level has zero ocean points).
            w = npts / npts.sum().clamp_min(1)
            acc["mse_ocean"][name] += float((mse_l_oc * w).sum().item())
            acc["mae_ocean"][name] += float((mae_l_oc * w).sum().item())

            for key, arr in (("mse", mse_l_oc), ("mae", mae_l_oc)):
                a = arr.detach().cpu().numpy()
                depth[key][name] = a if name not in depth[key] else depth[key][name] + a
            depth["npts"][name] = npts.detach().cpu().numpy()

        # ---- spatial error maps + seasonal stratification ----
        # Per-gridpoint squared error, land set to NaN so it never plots. 3D vars
        # are volume-averaged over depth so every variable yields one (H,W) map.
        for name in list(ocean_2d_names) + list(ocean_3d_names):
            is3d = name in ocean_3d_names
            p = (pred.atmos_vars if is3d else pred.surf_vars)[name].float()
            src = batch_tgt.atmos_vars if is3d else batch_tgt.surf_vars
            t = _crop_to_pred(src[name], p).float()
            ocean = _crop_to_pred(m3d if is3d else m2d, p).bool()
            err2 = (p - t).pow(2)[0, 0]                       # (L,H,W) or (H,W)
            if is3d:
                dz = _layer_dz(val_ds.levels, err2.device)
                w = (ocean.float() * dz.view(-1, 1, 1))
                emap = (err2 * w).sum(0) / w.sum(0).clamp_min(1e-12)
                omap = ocean.any(0)
            else:
                emap, omap = err2, ocean[0]
            emap = emap.masked_fill(~omap, float("nan")).detach().cpu().numpy()
            spatial[name] = emap if name not in spatial else np.nansum(
                np.stack([spatial[name], emap]), axis=0)
            monthly[month][name] += float(np.nanmean(emap))

        # ---- AMOC streamfunction, prediction vs truth ----
        # MUST be done in physical units. The batch carries z-scored vo, and the
        # z-score subtracts a per-level mean: since the true basin-integrated
        # transport is ~0 by mass conservation, integrating (v-mean)/std yields
        # -mean*area/std — a large artefact that has nothing to do with the
        # model. Undo the normalisation first.
        # Denormalise ONCE per side: each call copies the full (1,1,L,H,W) vo
        # (~0.9 GB fp32 at native res), so reusing these instead of calling per
        # use keeps a couple of GB off the GPU.
        p_dn = _denorm_vo(pred, val_ds)
        t_dn = _denorm_vo(batch_tgt, val_ds)
        # The model's Batch.crop drops the last latitude row (2041 -> 2040 at
        # patch 40). Crop the target to match BEFORE anything reads it, so the
        # streamfunction is integrated over identical geometry on both sides and
        # the isfinite mask below lines up with the prediction it indexes.
        if "vo" in t_dn.atmos_vars and "vo" in p_dn.atmos_vars:
            t_dn.atmos_vars["vo"] = _crop_to_pred(
                t_dn.atmos_vars["vo"], p_dn.atmos_vars["vo"]
            )
        a_p = amoc_from_batch(p_dn)
        a_t = amoc_from_batch(t_dn)
        if a_p is not None and a_t is not None:
            psi_p, lat_sel, idx_p = a_p
            psi_t, lat_sel_t, idx_t = a_t
            assert psi_p.shape == psi_t.shape, (
                f"AMOC psi shape mismatch pred{tuple(psi_p.shape)} vs "
                f"tgt{tuple(psi_t.shape)} — the two sides are on different grids, "
                f"so the section comparison would be meaningless."
            )
            psi_lat = lat_sel.detach().cpu().numpy()
            for k, v in (("pred", psi_p), ("tgt", psi_t)):
                a = v.detach().cpu().numpy()
                psi_sum[k] = a if psi_sum[k] is None else psi_sum[k] + a
            # Amplitude ratio: does the model damp the velocity field, or get
            # its magnitude right but the spatial structure wrong? AMOC is a
            # small residual of large opposing transports, so those two failure
            # modes need very different fixes.
            vp = p_dn.atmos_vars["vo"][0, 0]
            vt = t_dn.atmos_vars["vo"][0, 0]
            fin = torch.isfinite(vt)
            amoc_rows.append({
                "month": month,
                "amoc_26N_pred": float(idx_p.item()),
                "amoc_26N_truth": float(idx_t.item()),
                "vo_std_pred": float(vp[fin].std().item()),
                "vo_std_truth": float(vt[fin].std().item()),
            })

        checked = True
        n += 1
        del pred, batch_in, batch_tgt, loss
        if n % 20 == 0:
            gc.collect()
            torch.cuda.empty_cache()
            print(f"  [val] {n}/{len(indices)}")

    stats = {k: {name: v / n for name, v in d.items()} for k, d in acc.items()}
    stats["depth_mse_ocean"] = {k: v / n for k, v in depth["mse"].items()}
    stats["depth_mae_ocean"] = {k: v / n for k, v in depth["mae"].items()}
    stats["depth_npts"] = depth["npts"]
    stats["spatial_mse"] = {k: v / n for k, v in spatial.items()}
    stats["monthly_mse"] = {
        mth: {v: s / monthly_n[mth] for v, s in d.items()} for mth, d in monthly.items()
    }
    stats["monthly_n"] = dict(monthly_n)
    stats["amoc"] = amoc_rows
    stats["psi_lat"] = psi_lat
    stats["psi_mean"] = {k: (v / n if v is not None else None) for k, v in psi_sum.items()}
    return {k: v / n for k, v in sums.items()}, n, stats


def build_val_table(stats, ocean_2d_names, ocean_3d_names, stats_2d, stats_3d):
    """Per-variable table, all-grid vs ocean-only side by side.

    Physical columns are filled only for 2D vars: a 3D var's error does not
    aggregate meaningfully into one physical number (each depth has its own
    std, spanning an order of magnitude), so those live in the per-depth table.
    """
    mse_all, mse_oc = stats["mse_all"], stats["mse_ocean"]
    mae_oc = stats["mae_ocean"]
    tot_all = sum(mse_all.values()) or 1.0
    tot_oc = sum(mse_oc.values()) or 1.0

    rows = []
    for name in list(ocean_2d_names) + list(ocean_3d_names):
        is3d = name in ocean_3d_names
        m_all, m_oc, a_oc = mse_all[name], mse_oc[name], mae_oc[name]
        row = {
            "variable": name,
            "kind": "3D" if is3d else "2D",
            "units": UNITS.get(name, ""),
            "mse_all_grid": m_all,
            "mse_ocean": m_oc,
            "ocean_vs_all": m_oc / m_all if m_all else float("nan"),
            "pct_of_loss_all_grid": 100.0 * m_all / tot_all,
            "pct_of_loss_ocean": 100.0 * m_oc / tot_oc,
            "rmse_ocean_zscore": float(np.sqrt(m_oc)),
            "mae_ocean_zscore": a_oc,
        }
        if is3d:
            row["rmse_ocean_physical"] = np.nan   # see per-depth table
            row["mae_ocean_physical"] = np.nan
        else:
            std = float(stats_2d[name]["std"])
            row["rmse_ocean_physical"] = float(np.sqrt(m_oc)) * std
            row["mae_ocean_physical"] = a_oc * std
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("mse_ocean", ascending=False)
    return df.reset_index(drop=True)


def build_depth_table(stats, levels, stats_3d):
    """Per-depth ocean-only error for the 3D vars, in both spaces.

    Data is z-scored per depth, so physical error at level l is
    RMSE_phys[l] = sqrt(MSE_norm[l]) * std[l] and MAE_phys[l] = MAE_norm[l] * std[l].
    Levels with no ocean points (e.g. 5727.9 m) are emitted with NaN metrics
    rather than a fabricated zero.
    """
    rows = []
    for name, mse_arr in stats["depth_mse_ocean"].items():
        mae_arr = stats["depth_mae_ocean"][name]
        npts = stats["depth_npts"][name]
        std_l = np.asarray(stats_3d[name]["std"], dtype=np.float64)
        for li, depth in enumerate(levels):
            empty = npts[li] <= 0
            rows.append({
                "variable": name,
                "level_idx": li,
                "depth_m": float(depth),
                "ocean_points": int(npts[li]),
                "mse_zscore": np.nan if empty else float(mse_arr[li]),
                "rmse_zscore": np.nan if empty else float(np.sqrt(mse_arr[li])),
                "mae_zscore": np.nan if empty else float(mae_arr[li]),
                "rmse_physical": np.nan if empty else float(np.sqrt(mse_arr[li]) * std_l[li]),
                "mae_physical": np.nan if empty else float(mae_arr[li] * std_l[li]),
                "units": UNITS.get(name, ""),
            })
    return pd.DataFrame(rows)


def plot_depth_profiles(depth_df, out_path):
    """Three rows: normalized RMSE (loss space), physical RMSE, physical MAE.
    Levels with no ocean points are NaN and simply do not plot."""
    names = list(depth_df["variable"].unique())
    specs = [
        ("rmse_zscore", "RMSE (z-score)", "tab:blue", None),
        ("rmse_physical", "RMSE", "tab:red", "units"),
        ("mae_physical", "MAE", "tab:green", "units"),
    ]
    fig, axes = plt.subplots(len(specs), len(names),
                             figsize=(4.2 * len(names), 4.2 * len(specs)))
    if len(names) == 1:
        axes = axes.reshape(len(specs), 1)

    for i, name in enumerate(names):
        d = depth_df[depth_df["variable"] == name].sort_values("depth_m")
        units = d["units"].iloc[0]
        for r, (col, label, color, use_units) in enumerate(specs):
            ax = axes[r, i]
            ax.plot(d[col], d["depth_m"], marker="o", ms=3, color=color)
            ax.invert_yaxis()
            ax.set_yscale("symlog")
            unit_str = f" ({units})" if use_units else ""
            ax.set_title(f"{name} — {label}{unit_str}", fontsize=10)
            ax.set_xlabel(f"{label}{unit_str}")
            ax.set_ylabel("depth (m)")
            ax.grid(alpha=0.3)

    fig.suptitle("Per-depth validation error — OCEAN POINTS ONLY (land excluded)\n"
                 "row 1: z-score space (what the loss sees) | rows 2-3: physical units",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"[plot] wrote {out_path}")


# ---------------------------------------------------------------------------
# Task 2: autoregressive rollout with teacher-forced ERA5 forcing
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_rollout(model, val_ds, start_indices, n_steps, patch_size,
                 era5_2d_names, exclude_vars, ocean_2d_names, ocean_3d_names, device):
    """Returns:
      step_metrics: {step: {var_key: mean_value}} averaged over all starts
      snapshots: {start_idx: {step: {"pred": Batch, "tgt": Batch}}} for step in {1, n_steps}
                 (raw normalized-space Batches, denormalized later for plotting)
    """
    model.eval()
    step_accum = {s: defaultdict(list) for s in range(1, n_steps + 1)}
    snapshots = {}
    snapshot_steps = {1, n_steps}
    snapshot_start = None  # only the FIRST successfully-processed start is snapshotted
    hygiene = None  # built once the prediction's lat extent is known

    for si, g in enumerate(start_indices):
        store_start, _ = val_ds._index[g]
        store_end, _ = val_ds._index[g + n_steps - 1]
        if store_start != store_end:
            print(f"  [rollout] skip start {g}: crosses a year boundary")
            continue
        if snapshot_start is None:
            snapshot_start = g

        print(f"  [rollout] start {si + 1}/{len(start_indices)}  global_idx={g}")
        inp_dict, _ = val_ds[g]
        current_in, _ = collate_xarray_aurora([(inp_dict, inp_dict)])
        current_in = current_in.crop(patch_size).to(device)

        capture = (g == snapshot_start)
        if capture:
            snapshots[g] = {}
        for step in range(1, n_steps + 1):
            target_idx = g + step - 1
            _, tgt_dict_k = val_ds[target_idx]
            _, batch_tgt_k = collate_xarray_aurora([(inp_dict, tgt_dict_k)])
            batch_tgt_k = batch_tgt_k.crop(patch_size).to(device)

            pred = model(current_in)
            if hygiene is None:
                n_lat = pred.surf_vars[ocean_2d_names[0]].shape[-2]
                hygiene = build_hygiene(val_ds, n_lat, device, torch.float32)

            # Ocean-only metrics, same convention as the validation table above.
            # (next_step_loss/next_step_metrics would include land — see
            # _masked_reduce's docstring — so they are not used here.)
            m2d = val_ds.ocean_mask_2d.to(device)
            m3d = val_ds.ocean_mask_3d.to(device)
            step_loss = 0.0
            for name in ocean_2d_names:
                p = pred.surf_vars[name].float()
                t = _crop_to_pred(batch_tgt_k.surf_vars[name], p).float()
                ov = _crop_to_pred(m2d, p).bool().expand_as(t)
                mse = float(_masked_mse(p, t, (-2, -1), valid=ov).mean().item())
                mae = float(_masked_reduce(p, t, (-2, -1), valid=ov, kind="mae")[0].mean().item())
                step_accum[step][f"mse_{name}"].append(mse)
                step_accum[step][f"rmse_{name}"].append(float(np.sqrt(mse)))
                step_accum[step][f"mae_{name}"].append(mae)
                step_loss += mse
            for name in ocean_3d_names:
                p = pred.atmos_vars[name].float()
                t = _crop_to_pred(batch_tgt_k.atmos_vars[name], p).float()
                ov = _crop_to_pred(m3d, p).bool().expand_as(t)
                mse_l, denom_l = _masked_reduce(p, t, (-2, -1), valid=ov, kind="mse")
                mae_l, _ = _masked_reduce(p, t, (-2, -1), valid=ov, kind="mae")
                flat = lambda x: x.mean(dim=tuple(range(x.dim() - 1)))
                npts = denom_l.reshape(-1, denom_l.shape[-1])[0].float()
                w = npts / npts.sum().clamp_min(1)      # volume weight over depth
                mse = float((flat(mse_l) * w).sum().item())
                mae = float((flat(mae_l) * w).sum().item())
                step_accum[step][f"mse_{name}"].append(mse)
                step_accum[step][f"rmse_{name}"].append(float(np.sqrt(mse)))
                step_accum[step][f"mae_{name}"].append(mae)
                step_loss += mse
            step_accum[step]["loss"].append(step_loss)

            if capture and step in snapshot_steps:
                # Only keep the surface (depth idx 0) level for 3D vars — 26x
                # smaller than the full depth column, and that's all the map
                # plots use. Avoids the host-RAM blowup that OOM-killed a
                # previous run (was storing full-depth snapshots x every start).
                # Land -> NaN so it plots blank: the model is never trained there,
                # so its land values are arbitrary, and the target's land is just
                # the mean-fill.
                ocean2d = hygiene["ocean2d"][0, 0].cpu()          # (H, W)
                ocean_sfc = hygiene["ocean3d"][0, 0, 0].cpu()     # (H, W), top level

                def _slim(vars_dict, atmos_names):
                    out = {}
                    for k, v in vars_dict.items():
                        v = v.detach().float().cpu()
                        v = v[:, :, 0] if k in atmos_names else v
                        ocean = ocean_sfc if k in atmos_names else ocean2d
                        out[k] = v.masked_fill(~_crop_to_pred(ocean, v).bool(), float("nan"))
                    return out

                snapshots[g][step] = {
                    "pred": _slim({**pred.surf_vars, **pred.atmos_vars}, ocean_3d_names),
                    "tgt": _slim({**batch_tgt_k.surf_vars, **batch_tgt_k.atmos_vars}, ocean_3d_names),
                }

            current_in = advance(current_in, pred, batch_tgt_k, era5_2d_names, hygiene=hygiene)
            del pred, batch_tgt_k
            gc.collect()
            torch.cuda.empty_cache()

    step_metrics = {
        s: {k: float(np.mean(vals)) for k, vals in d.items() if vals}
        for s, d in step_accum.items()
    }
    return step_metrics, snapshots


def denorm_2d(x, stats_2d, name):
    return x * float(stats_2d[name]["std"]) + float(stats_2d[name]["mean"])


def denorm_3d_surface(x, stats_3d, name):
    """x: (..., H, W) normalized, ALREADY sliced to depth index 0 (surface) at
    snapshot-capture time -> physical units."""
    mean0 = float(stats_3d[name]["mean"][0])
    std0 = float(stats_3d[name]["std"][0])
    return x * std0 + mean0


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_loss_curves(step_metrics, ocean_2d_names, ocean_3d_names, out_path):
    steps = sorted(step_metrics.keys())
    fig, axes = plt.subplots(4, 3, figsize=(15, 16))
    axes = axes.flatten()

    ax = axes[0]
    ax.plot(steps, [step_metrics[s]["loss"] for s in steps], marker="o")
    ax.set_title("Overall loss (z-score MSE, ocean vars)")
    ax.set_xlabel("rollout step (days)")
    ax.set_ylabel("loss")

    all_vars = list(ocean_2d_names) + list(ocean_3d_names)
    for i, name in enumerate(all_vars, start=1):
        ax = axes[i]
        vals = [step_metrics[s].get(f"rmse_{name}", np.nan) for s in steps]
        ax.plot(steps, vals, marker="o", color="tab:orange")
        ax.set_title(f"{name} — RMSE (z-score)")
        ax.set_xlabel("rollout step (days)")
        ax.set_ylabel("RMSE (z-score)")

    for j in range(len(all_vars) + 1, len(axes)):
        axes[j].axis("off")

    fig.suptitle("Autoregressive rollout: error growth over lead time — OCEAN ONLY\n"
                  "(ERA5 forcing teacher-forced; GLORYS ocean vars self-fed)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"[plot] wrote {out_path}")


def plot_spatial_maps(spatial, out_path):
    """Where is the error? One RMSE map per variable (z-score units so the
    panels are comparable). Colour scale is clipped at the 99th percentile so a
    handful of extreme cells cannot wash the map out."""
    names = list(spatial.keys())
    ncol = 3
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 2.9 * nrow))
    axes = np.atleast_1d(axes).flatten()
    for i, name in enumerate(names):
        rmse = np.sqrt(spatial[name])
        vmax = np.nanpercentile(rmse, 99)
        im = axes[i].imshow(rmse, vmin=0, vmax=vmax, cmap="magma")
        axes[i].set_title(f"{name} — RMSE (z-score)", fontsize=10)
        axes[i].axis("off")
        fig.colorbar(im, ax=axes[i], fraction=0.025, pad=0.02)
    for j in range(len(names), len(axes)):
        axes[j].axis("off")
    fig.suptitle("Spatial distribution of validation error (ocean only, land blank)\n"
                 "3D variables are volume-averaged over depth", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"[plot] wrote {out_path}")


def plot_seasonal(monthly_df, out_path):
    """Is the error seasonal? One line per variable, normalised by its own annual
    mean so variables with different magnitudes share an axis."""
    fig, ax = plt.subplots(figsize=(10, 6))
    for name in monthly_df.columns:
        s = monthly_df[name]
        ax.plot(s.index, s / s.mean(), marker="o", label=name)
    ax.axhline(1.0, color="k", lw=0.8, ls="--", alpha=0.5)
    ax.set_xlabel("month")
    ax.set_ylabel("MSE / annual-mean MSE")
    ax.set_title("Seasonal cycle of validation error (ocean only)\n"
                 "values >1 = worse than that variable's annual mean")
    ax.set_xticks(range(1, 13))
    ax.grid(alpha=0.3)
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"[plot] wrote {out_path}")


def plot_amoc(psi_mean, psi_lat, levels, amoc_df, out_path):
    """Time-mean overturning section (truth / prediction / difference) plus the
    26.5°N index scatter. Directly comparable to the GLORYS reference section."""
    fig = plt.figure(figsize=(16, 9))
    dep = np.asarray(list(levels))
    panels = [("tgt", "GLORYS truth"), ("pred", "OASIS prediction")]
    vmax = np.nanmax(np.abs(psi_mean["tgt"]))
    for i, (key, title) in enumerate(panels):
        ax = fig.add_subplot(2, 2, i + 1)
        c = ax.contourf(psi_lat, dep, psi_mean[key], levels=21,
                        vmin=-vmax, vmax=vmax, cmap="RdBu_r")
        ax.invert_yaxis()
        ax.set_title(f"AMOC streamfunction — {title} [Sv]")
        ax.set_xlabel("latitude"); ax.set_ylabel("depth [m]")
        ax.axvline(26.5, color="k", ls=":", lw=1)
        fig.colorbar(c, ax=ax, label="Sv")

    ax = fig.add_subplot(2, 2, 3)
    diff = psi_mean["pred"] - psi_mean["tgt"]
    dmax = np.nanmax(np.abs(diff)) or 1.0
    c = ax.contourf(psi_lat, dep, diff, levels=21, vmin=-dmax, vmax=dmax, cmap="PuOr_r")
    ax.invert_yaxis()
    ax.set_title("prediction − truth [Sv]")
    ax.set_xlabel("latitude"); ax.set_ylabel("depth [m]")
    fig.colorbar(c, ax=ax, label="Sv")

    ax = fig.add_subplot(2, 2, 4)
    ax.scatter(amoc_df["amoc_26N_truth"], amoc_df["amoc_26N_pred"], s=18, alpha=0.7)
    lo = float(min(amoc_df["amoc_26N_truth"].min(), amoc_df["amoc_26N_pred"].min()))
    hi = float(max(amoc_df["amoc_26N_truth"].max(), amoc_df["amoc_26N_pred"].max()))
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    bias = (amoc_df["amoc_26N_pred"] - amoc_df["amoc_26N_truth"]).mean()
    rmse = np.sqrt(((amoc_df["amoc_26N_pred"] - amoc_df["amoc_26N_truth"]) ** 2).mean())
    ax.set_xlabel("truth [Sv]"); ax.set_ylabel("prediction [Sv]")
    ax.set_title(f"AMOC index at 26.5°N\nbias {bias:+.2f} Sv, RMSE {rmse:.2f} Sv")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"[plot] wrote {out_path}")


def plot_maps(snapshot, step, ocean_2d_names, ocean_3d_names, stats_2d, stats_3d, out_path):
    all_vars = list(ocean_2d_names) + list(ocean_3d_names)
    n = len(all_vars)
    fig, axes = plt.subplots(n, 2, figsize=(11, 3.1 * n))

    for i, name in enumerate(all_vars):
        is_3d = name in ocean_3d_names
        p = snapshot["pred"][name][0, 0]   # (H, W) — 3D vars already sliced to surface at capture
        t = snapshot["tgt"][name][0, 0]
        if is_3d:
            p_phys = denorm_3d_surface(p, stats_3d, name).numpy()
            t_phys = denorm_3d_surface(t, stats_3d, name).numpy()
            label = f"{name} (surface level)"
        else:
            p_phys = denorm_2d(p, stats_2d, name).numpy()
            t_phys = denorm_2d(t, stats_2d, name).numpy()
            label = name

        vmin = np.nanmin(t_phys)
        vmax = np.nanmax(t_phys)
        units = UNITS.get(name, "")

        ax_p, ax_t = axes[i, 0], axes[i, 1]
        im0 = ax_p.imshow(p_phys, vmin=vmin, vmax=vmax, cmap="viridis")
        ax_p.set_title(f"{label} — prediction ({units})", fontsize=10)
        ax_p.axis("off")
        im1 = ax_t.imshow(t_phys, vmin=vmin, vmax=vmax, cmap="viridis")
        ax_t.set_title(f"{label} — ground truth ({units})", fontsize=10)
        ax_t.axis("off")
        fig.colorbar(im1, ax=[ax_p, ax_t], fraction=0.02, pad=0.02)

    fig.suptitle(f"Rollout step {step} (day {step}) — raw physical values", fontsize=14)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"[plot] wrote {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/oasis_era5_glorys_config.yaml")
    ap.add_argument("--checkpoint", default="checkpoints/oasis_d26_S_run01")
    ap.add_argument("--tag", default="global_step6500")
    ap.add_argument("--output-dir", default="Agent Report/high-res")
    ap.add_argument(
        "--data-dir", default="Agent Report/Experiment data/high-res",
        help="Where CSV/NPZ go. Kept separate from --output-dir (figures) "
             "because the bulk arrays are large and git-ignored, while the "
             "PNGs are report figures that DO get committed.")
    ap.add_argument("--val-sampling-rate", type=float, default=0.1)
    ap.add_argument("--val-seed", type=int, default=4321)
    ap.add_argument("--rollout-steps", type=int, default=10)
    ap.add_argument("--rollout-starts", type=int, default=5)
    ap.add_argument(
        "--depth-indices", default="d26",
        help="Depth levels to feed the model. A checkpoint must be evaluated "
             "with the level set it was TRAINED on. 'd26' (default) is the "
             "26-level list every checkpoint up to global_step6500 used, "
             "including the dead 5727.9 m level; 'config' takes the config "
             "file's current list (now 25 levels); or pass an explicit "
             "comma-separated list.")
    ap.add_argument(
        "--residual", action="store_true",
        help="The checkpoint was trained with training.residual_prediction=true, "
             "i.e. it emits x_t + decoder_output. This is NOT inherited from the "
             "config file: configs/oasis_era5_glorys_config.yaml still carries the "
             "Arm-1 default residual_prediction=false, while Arm 3 set it on the "
             "CLI. Omitting it for a residual checkpoint silently evaluates the "
             "raw decoder output as the absolute state, which the reconstruction "
             "floor puts 22-141x above one day's change — the AMOC diagnostic then "
             "reads as dead for reasons that have nothing to do with the model.")
    ap.add_argument(
        "--per-level-gain", action="store_true",
        help="The checkpoint was trained with oasis_arch.per_level_gain=true, i.e. "
             "the decoder carries a per-(3D variable, level) output gain. Like "
             "--residual this is NOT inherited from the config: without it the "
             "gains are dropped on load and every level is scored at gain 1.",
    )
    args = ap.parse_args()

    cfg = OmegaConf.load(args.config)
    xcfg = cfg.xarray
    model_cfg = cfg.model_stages[cfg.aurora_model.stage]
    patch_size = int(model_cfg.patch_size)

    # --- Pin the input geometry to what the checkpoint was trained with ---
    LEGACY_D26 = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
                  32, 34, 36, 38, 40, 42, 44, 46, 48, 49]
    if args.depth_indices == "d26":
        xcfg.depth_indices = LEGACY_D26
    elif args.depth_indices != "config":
        xcfg.depth_indices = [int(v) for v in args.depth_indices.split(",")]
    print(f"Depth levels: {len(xcfg.depth_indices)} (--depth-indices={args.depth_indices})")

    # This script derives ocean-only numbers itself, by masking at reduction
    # time, AND reports the all-grid number for comparison — so it needs the
    # targets finite (land filled). Forcing this off keeps the evaluation
    # independent of however the config has `mask_land_in_targets` set for
    # training, and is what makes the land-is-exactly-zero self-check possible.
    xcfg.mask_land_in_targets = False

    # Same reason, for the two other knobs that were flipped on for FUTURE
    # training: they change what the dataset emits, so leaving them at the
    # config's new values would silently re-scale the targets under a checkpoint
    # trained without them and quietly break comparability with the numbers
    # already recorded in Agent Report/log.md. Pin them to the as-trained state
    # whenever the legacy level set is in use.
    if args.depth_indices == "d26":
        xcfg.single_depth_stat = False
        xcfg.mask_ice_velocity = False
        print("[as-trained] single_depth_stat=False, mask_ice_velocity=False "
              "(pinned to match global_step6500's training config)")

    exclude_vars = list(xcfg.get("exclude_vars_from_loss", []) or [])
    era5_2d_names = set(exclude_vars)
    ocean_2d_names = [v for v in xcfg.var_2d_names if v not in era5_2d_names]
    ocean_3d_names = list(xcfg.var_3d_names)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint} [tag={args.tag}]")
    print(f"Ocean 2D vars: {ocean_2d_names}")
    print(f"Ocean 3D vars: {ocean_3d_names}")
    print(f"ERA5 forcing (teacher-forced, excluded from loss): {sorted(era5_2d_names)}")

    patch_oasis_batch()

    print("\nBuilding val dataset (years:", list(xcfg.val_years), ") ...")
    val_paths = [str(Path(xcfg.zarr_dir) / xcfg.zarr_pattern.format(year=y))
                 for y in sorted(xcfg.val_years)]
    val_ds = Era5GlorysZarrDataset(
        val_paths, cfg=xcfg,
        external_stats_path=str(xcfg.external_stats_path),
        ocean_mask_2d_path=str(xcfg.ocean_mask_2d_path),
        ocean_mask_3d_path=str(xcfg.ocean_mask_3d_path),
        normalise_inputs=True, normalise_targets=True,
    )
    print(f"val_ds size: {len(val_ds)}")

    print("\nBuilding model...")
    print(f"[eval] residual_prediction={args.residual}  "
          f"per_level_gain={args.per_level_gain}  "
          f"single_depth_stat={xcfg.single_depth_stat}  "
          f"depth_indices={len(xcfg.depth_indices)} levels")
    model = build_oasis_model(xcfg, model_cfg, use_small_model=False,
                              levels=tuple(val_ds.levels),
                              per_level_gain=bool(args.per_level_gain),
                              residual_prediction=bool(args.residual))
    load_checkpoint(model, args.checkpoint, args.tag)
    model = model.to(device).to(torch.bfloat16)
    model.eval()

    # -----------------------------------------------------------------
    # Task 1: per-variable validation metrics (same fixed subset as training)
    # -----------------------------------------------------------------
    print("\n=== Task 1: per-variable validation metrics ===")
    val_indices = subsample_indices(len(val_ds), args.val_sampling_rate, args.val_seed)
    print(f"Evaluating on {len(val_indices)} samples (val_sampling_rate="
          f"{args.val_sampling_rate}, seed={args.val_seed})")
    val_metrics, n_val, vstats = run_val_metrics(
        model, val_ds, val_indices, exclude_vars, device,
        ocean_2d_names=ocean_2d_names, ocean_3d_names=ocean_3d_names,
    )
    tot_all = sum(vstats["mse_all"].values())
    tot_oc = sum(vstats["mse_ocean"].values())
    print(f"\nOverall val loss reported by next_step_loss: {val_metrics['loss']:.4f} (n={n_val})")
    print(f"  sum of per-variable MSE, ALL-GRID   : {tot_all:.4f}   <- matches the line above")
    print(f"  sum of per-variable MSE, OCEAN-ONLY : {tot_oc:.4f}   "
          f"({tot_oc / tot_all:.2f}x)")

    val_table = build_val_table(vstats, ocean_2d_names, ocean_3d_names,
                                 val_ds.stats_2d, val_ds.stats_3d)
    val_csv = data_dir / f"val_metrics_per_variable_{args.tag}.csv"
    val_table.to_csv(val_csv, index=False)
    print(f"\n{val_table.to_string(index=False)}")
    print(f"[table] wrote {val_csv}")

    # Per-depth breakdown for the 3D vars (ocean-only; no cross-depth aggregate)
    print("\n=== Task 1b: per-depth ocean-only error (3D vars) ===")
    depth_df = build_depth_table(vstats, val_ds.levels, val_ds.stats_3d)
    depth_csv = data_dir / f"val_metrics_per_depth_{args.tag}.csv"
    depth_df.to_csv(depth_csv, index=False)
    for col in ("rmse_physical", "mae_physical"):
        print(f"\n-- {col} (ocean-only) --")
        print(depth_df.pivot(index="depth_m", columns="variable", values=col).round(4).to_string())
    print(f"\n[table] wrote {depth_csv}")
    plot_depth_profiles(depth_df, out_dir / f"val_per_depth_profiles_{args.tag}.png")

    # ---- Task 1c: spatial error maps ----
    print("\n=== Task 1c: spatial distribution of error ===")
    np.savez_compressed(data_dir / f"val_spatial_mse_{args.tag}.npz", **vstats["spatial_mse"])
    plot_spatial_maps(vstats["spatial_mse"], out_dir / f"val_spatial_error_{args.tag}.png")

    # ---- Task 1d: seasonal cycle ----
    print("\n=== Task 1d: seasonal cycle of error ===")
    monthly_df = pd.DataFrame(vstats["monthly_mse"]).T.sort_index()
    monthly_df.index.name = "month"
    monthly_df["n_samples"] = pd.Series(vstats["monthly_n"])
    monthly_csv = data_dir / f"val_monthly_mse_{args.tag}.csv"
    monthly_df.to_csv(monthly_csv)
    print(monthly_df.round(4).to_string())
    print(f"[table] wrote {monthly_csv}")
    if len(monthly_df) > 1:
        plot_seasonal(monthly_df.drop(columns=["n_samples"]),
                      out_dir / f"val_seasonal_error_{args.tag}.png")

    # ---- Task 1e: AMOC ----
    print("\n=== Task 1e: AMOC overturning streamfunction ===")
    if vstats["amoc"] and vstats["psi_mean"]["tgt"] is not None:
        amoc_df = pd.DataFrame(vstats["amoc"])
        amoc_csv = data_dir / f"val_amoc_index_{args.tag}.csv"
        amoc_df.to_csv(amoc_csv, index=False)
        d = amoc_df["amoc_26N_pred"] - amoc_df["amoc_26N_truth"]
        print(f"AMOC index @26.5N  truth {amoc_df['amoc_26N_truth'].mean():6.2f} Sv | "
              f"pred {amoc_df['amoc_26N_pred'].mean():6.2f} Sv | "
              f"bias {d.mean():+.2f} Sv | RMSE {np.sqrt((d**2).mean()):.2f} Sv "
              f"(observed RAPID ~17 Sv)")
        print(f"[table] wrote {amoc_csv}")
        np.savez_compressed(data_dir / f"val_amoc_psi_{args.tag}.npz",
                            psi_pred=vstats["psi_mean"]["pred"],
                            psi_truth=vstats["psi_mean"]["tgt"],
                            lat=vstats["psi_lat"],
                            depth=np.asarray(list(val_ds.levels)))
        plot_amoc(vstats["psi_mean"], vstats["psi_lat"], val_ds.levels, amoc_df,
                  out_dir / f"val_amoc_{args.tag}.png")
    else:
        print("[warn] no AMOC diagnostic (vo missing from the batch?)")

    # -----------------------------------------------------------------
    # Task 2: autoregressive rollout, ERA5 teacher-forced, GLORYS self-fed
    # -----------------------------------------------------------------
    print("\n=== Task 2: autoregressive rollout ===")
    n = len(val_ds)
    window = args.rollout_steps
    # Evenly spaced starting points across the val set, each with room for the
    # full rollout window.
    candidate_starts = np.linspace(0, n - window - 1, args.rollout_starts * 3).astype(int)
    start_indices = []
    for g in candidate_starts:
        s0, _ = val_ds._index[g]
        s1, _ = val_ds._index[min(g + window - 1, n - 1)]
        if s0 == s1:
            start_indices.append(int(g))
        if len(start_indices) >= args.rollout_starts:
            break
    print(f"Rollout starts (global indices): {start_indices}  "
          f"({args.rollout_steps} steps each)")

    step_metrics, snapshots = run_rollout(
        model, val_ds, start_indices, args.rollout_steps, patch_size,
        era5_2d_names, exclude_vars, ocean_2d_names, ocean_3d_names, device,
    )

    rollout_rows = []
    for step, d in sorted(step_metrics.items()):
        row = {"step": step}
        row.update(d)
        rollout_rows.append(row)
    rollout_df = pd.DataFrame(rollout_rows).set_index("step")
    rollout_csv = data_dir / f"rollout_metrics_{args.tag}.csv"
    rollout_df.to_csv(rollout_csv)
    print(f"\n{rollout_df.to_string()}")
    print(f"[table] wrote {rollout_csv}")

    plot_loss_curves(step_metrics, ocean_2d_names, ocean_3d_names,
                      out_dir / f"rollout_loss_curves_{args.tag}.png")

    if snapshots:
        snap_start = next(iter(snapshots))
        for step in sorted(snapshots[snap_start].keys()):
            plot_maps(snapshots[snap_start][step], step, ocean_2d_names, ocean_3d_names,
                       val_ds.stats_2d, val_ds.stats_3d,
                       out_dir / f"rollout_maps_step{step:02d}_{args.tag}.png")
    else:
        print("[warn] no rollout snapshots captured (all starts skipped?) — no maps written.")

    print("\nDone.")


if __name__ == "__main__":
    main()
