"""
Model vs persistence for the 3D ocean variables, in physical units, resolved in
depth and in space.

Two figure sets, both at lead day 1 and lead day N (default 10) of the same
autoregressive rollout the benchmark table uses:

  1. Per-depth MAE profiles — model and persistence on the same axes, plus the
     model/persistence ratio. One point per trained level; nothing is averaged
     across depth.
  2. Spatial MAE maps at a few depths (default: surface, 100 m, 1000 m -> the
     nearest trained level) — model MAE, persistence MAE, and their ratio.

Everything that decides WHICH points are scored and HOW the state is rolled
forward is imported from `scripts/eval_oasis_mae_table.py` (dataset setup,
normalisation pinning, persistence definition, `advance` + `build_hygiene`), so
these numbers are the depth/space breakdown of the benchmark table, not a
separately-defined metric:

  * physical units, MAE_phys = |pred - tgt|_z * std_level
  * land excluded via `mask_land_in_targets` (target NaN)
  * cos(lat) cell-area weighting on the per-depth means (`cos_lat_weight`)
  * persistence = the last input frame, unchanged, at every lead time

Maps are the time-mean |error| per grid cell over the rollout starts (no
cos(lat) term — a per-cell quantity has none). The ratio is mean|e_model| /
mean|e_persistence|; < 1 means the model beats persistence at that cell.

Usage:
    python scripts/eval_oasis_depth_persistence.py \
        --checkpoint checkpoints/_probe_arm3 --tag global_step24750 \
        --residual --depth-indices config
"""

import argparse
import gc
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
sys.path.append(str(repo_root))

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from src.models.oasis_wrappers import build_oasis_model
from src.data.era5_glorys_dataset import Era5GlorysZarrDataset
from src.data.loaders import collate_xarray_aurora
from src.train.loss import _crop_to_pred, layer_thickness, cos_lat_weight
from scripts.eval_oasis_mae_table import (
    LEGACY_D26, UNITS, patch_oasis_batch, load_checkpoint, persistence_pred,
    build_hygiene, advance,
)


def pick_starts(ds, n_starts: int, window: int) -> list[int]:
    """Same start selection as eval_oasis_mae_table.py: evenly spread, each with
    room for the full window, never crossing a year boundary."""
    n = len(ds)
    starts = []
    for g in np.linspace(0, n - window - 1, n_starts * 3).astype(int):
        if ds._index[g][0] == ds._index[min(g + window - 1, n - 1)][0]:
            starts.append(int(g))
        if len(starts) >= n_starts:
            break
    return starts


def nearest_levels(levels: tuple, targets: list[float]) -> list[int]:
    lv = np.asarray(levels, dtype=np.float64)
    return [int(np.argmin(np.abs(lv - t))) for t in targets]


@torch.no_grad()
def run(args) -> None:
    cfg = OmegaConf.load(args.config)
    xcfg = cfg.xarray
    model_cfg = cfg.model_stages[cfg.aurora_model.stage]
    patch = int(model_cfg.patch_size)

    # Same pinning as the benchmark table (see its comments for why each matters).
    if args.depth_indices != ["config"]:
        xcfg.depth_indices = ([int(i) for i in args.depth_indices]
                              if args.depth_indices else LEGACY_D26)
    xcfg.mask_land_in_targets = True
    xcfg.mask_ice_velocity = True
    xcfg.single_depth_stat = bool(args.single_depth_stat)

    era5 = set(xcfg.get("exclude_vars_from_loss", []) or [])
    v3d = list(xcfg.var_3d_names)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    patch_oasis_batch()

    val_paths = [str(Path(xcfg.zarr_dir) / xcfg.zarr_pattern.format(year=y))
                 for y in sorted(xcfg.val_years)]
    ds = Era5GlorysZarrDataset(
        val_paths, cfg=xcfg,
        external_stats_path=str(xcfg.external_stats_path),
        ocean_mask_2d_path=str(xcfg.ocean_mask_2d_path),
        ocean_mask_3d_path=str(xcfg.ocean_mask_3d_path),
        normalise_inputs=True, normalise_targets=True)
    levels = tuple(float(d) for d in ds.levels)
    L = len(levels)
    map_lv = nearest_levels(levels, args.map_depths)
    leads = sorted(set(args.leads))
    n_steps = max(leads)
    print(f"[eval] residual={args.residual} single_depth_stat={xcfg.single_depth_stat} "
          f"levels={L} stats={Path(str(xcfg.external_stats_path)).name}")
    print(f"[eval] map depths {args.map_depths} -> levels "
          f"{[f'{levels[i]:.1f} m' for i in map_lv]}; leads {leads}")

    model = build_oasis_model(xcfg, model_cfg, use_small_model=False,
                              residual_prediction=bool(args.residual))
    load_checkpoint(model, args.checkpoint, args.tag)
    model = model.to(device).to(torch.bfloat16).eval()

    std3d = {v: torch.as_tensor(np.asarray(ds.stats_3d[v]["std"], dtype=np.float32),
                                device=device) for v in v3d}
    ds_lat = torch.from_numpy(ds.lat_np)

    # Accumulators. Per-depth: cos(lat)-weighted sum of |e| and of the weight,
    # pooled over starts. Maps: per-cell sum of |e| and a valid count.
    prof = {(k, v, s): torch.zeros(L, dtype=torch.float64, device=device)
            for k in ("model", "pers", "w") for v in v3d for s in leads}
    maps = {}

    starts = pick_starts(ds, args.rollout_starts, n_steps)
    print(f"rollout starts: {starts} x {n_steps} steps")
    hygiene = None
    for si, g in enumerate(starts, 1):
        inp_d, _ = ds[g]
        cur, _ = collate_xarray_aurora([(inp_d, inp_d)])
        cur = cur.crop(patch).to(device)
        # Persistence: the last input frame of the START, at every lead. Kept on
        # the host: 4 full-depth 3D frames are ~3.5 GB, and the forward pass runs
        # within ~4 GiB of the 40 GiB card (a GPU-resident copy OOM'd job 58540073).
        pers = {v: persistence_pred(cur, patch).atmos_vars[v].float().cpu() for v in v3d}
        for step in range(1, n_steps + 1):
            _, tgt_d = ds[g + step - 1]
            _, btgt = collate_xarray_aurora([(inp_d, tgt_d)])
            btgt = btgt.crop(patch).to(device)
            pred = model(cur)
            n_lat = pred.atmos_vars[v3d[0]].shape[-2]
            if hygiene is None:
                hygiene = build_hygiene(ds, n_lat, device, torch.float32)

            if step in leads:
                wlat = cos_lat_weight(ds_lat, n_lat, device, torch.float32).view(-1, 1)
                for v in v3d:
                    p = pred.atmos_vars[v].float()[0, 0]                 # (L, H, W)
                    q = pers[v].to(device)[0, 0]
                    t = _crop_to_pred(btgt.atmos_vars[v], p).float()[0, 0]
                    valid = torch.isfinite(t)
                    t0 = torch.nan_to_num(t)
                    sd = std3d[v].view(-1, 1, 1)
                    em = (p - t0).abs() * sd                              # physical
                    ep = (q - t0).abs() * sd
                    w = wlat * valid
                    prof[("model", v, step)] += (em * w).sum(dim=(-2, -1)).double()
                    prof[("pers", v, step)] += (ep * w).sum(dim=(-2, -1)).double()
                    prof[("w", v, step)] += w.sum(dim=(-2, -1)).double()
                    for li in map_lv:
                        key = (v, step, li)
                        vm = valid[li]
                        add_m = torch.where(vm, em[li], 0.0).cpu()
                        add_p = torch.where(vm, ep[li], 0.0).cpu()
                        add_n = vm.float().cpu()
                        if key not in maps:
                            maps[key] = [add_m, add_p, add_n]
                        else:
                            maps[key][0] += add_m
                            maps[key][1] += add_p
                            maps[key][2] += add_n
                    # Free the full-depth intermediates before the next forward.
                    del p, q, t, t0, valid, vm, em, ep, w

            cur = advance(cur, pred, btgt, era5, hygiene=hygiene)
            del pred, btgt
            gc.collect()
            torch.cuda.empty_cache()
        print(f"  [{si}/{len(starts)}] start {g} done", flush=True)

    # ---- per-depth table ----
    rows = []
    dz = layer_thickness(levels, device, torch.float64)
    for v in v3d:
        for s in leads:
            w = prof[("w", v, s)]
            mm = (prof[("model", v, s)] / w.clamp_min(1e-12)).cpu().numpy()
            pm = (prof[("pers", v, s)] / w.clamp_min(1e-12)).cpu().numpy()
            for li in range(L):
                rows.append({"var": v, "lead_day": s, "level_idx": li,
                             "depth_m": levels[li], "model_mae": mm[li],
                             "persistence_mae": pm[li],
                             "ratio": mm[li] / pm[li] if pm[li] > 0 else np.nan,
                             "ocean_area_w": float(w[li])})
            # Cross-check against the benchmark table: volume-weighted totals.
            vw = dz * w
            tot_m = float((prof[("model", v, s)] / w.clamp_min(1e-12) * vw).sum() / vw.sum())
            tot_p = float((prof[("pers", v, s)] / w.clamp_min(1e-12) * vw).sum() / vw.sum())
            print(f"[check] {v} lead {s}: volume-weighted MAE model {tot_m:.5g} "
                  f"persistence {tot_p:.5g} ratio {tot_m / tot_p:.3f}")
    df = pd.DataFrame(rows)
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    out_csv = data_dir / f"depth_persistence_{args.tag}.csv"
    df.to_csv(out_csv, index=False, float_format="%.6g")
    print(f"[table] wrote {out_csv}")

    # Maps -> time-mean |error| per cell, NaN where never valid (land).
    mean_maps = {}
    for (v, s, li), (sm, sp, n) in maps.items():
        n = n.numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            mm = np.where(n > 0, sm.numpy() / n, np.nan)
            pm = np.where(n > 0, sp.numpy() / n, np.nan)
        mean_maps[(v, s, li)] = (mm.astype(np.float32), pm.astype(np.float32))
    np.savez_compressed(
        data_dir / f"depth_persistence_maps_{args.tag}.npz",
        **{f"{k}_{v}_lead{s}_lev{li}": arr
           for (v, s, li), (mm, pm) in mean_maps.items()
           for k, arr in (("model", mm), ("persistence", pm))})

    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_profiles(df, v3d, leads, fig_dir / f"depth_persistence_profiles_{args.tag}.png",
                  n_starts=len(starts))
    for v in v3d:
        plot_maps(mean_maps, v, leads, map_lv, levels,
                  fig_dir / f"depth_persistence_maps_{v}_{args.tag}.png",
                  n_starts=len(starts))


def plot_profiles(df: pd.DataFrame, v3d: list, leads: list, out_path: Path,
                  n_starts: int) -> None:
    colors = {leads[0]: "tab:blue", leads[-1]: "tab:red"}
    fig, axes = plt.subplots(2, len(v3d), figsize=(4.2 * len(v3d), 9), sharey=True)
    for j, v in enumerate(v3d):
        a0, a1 = axes[0, j], axes[1, j]
        for s in leads:
            d = df[(df["var"] == v) & (df["lead_day"] == s)]
            c = colors.get(s, None)
            a0.plot(d["model_mae"], d["depth_m"], "-o", ms=3, color=c,
                    label=f"model, day {s}")
            a0.plot(d["persistence_mae"], d["depth_m"], "--", color=c,
                    label=f"persistence, day {s}")
            a1.plot(d["ratio"], d["depth_m"], "-o", ms=3, color=c, label=f"day {s}")
        a0.set_xscale("log")
        a0.set_title(f"{v} — MAE ({UNITS.get(v, '')})")
        a0.set_xlabel(f"MAE ({UNITS.get(v, '')})")
        a1.axvline(1.0, color="k", lw=0.8, ls=":")
        a1.set_title(f"{v} — model / persistence")
        a1.set_xlabel("MAE ratio (<1 = model wins)")
        for a in (a0, a1):
            a.set_yscale("log")
            a.grid(alpha=0.3, which="both")
        if j == 0:
            a0.set_ylabel("depth (m)")
            a1.set_ylabel("depth (m)")
            a0.legend(fontsize=8)
            a1.legend(fontsize=8)
    axes[0, 0].invert_yaxis()
    fig.suptitle("3D variables: model vs persistence, per-depth MAE in physical units\n"
                 f"(ocean only, cos(lat)-weighted; {n_starts} rollout starts in val years)",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"[plot] wrote {out_path}")


def plot_maps(mean_maps: dict, v: str, leads: list, map_lv: list, levels: tuple,
              out_path: Path, n_starts: int) -> None:
    rows = [(s, li) for s in leads for li in map_lv]
    fig, axes = plt.subplots(len(rows), 3, figsize=(16, 3.0 * len(rows)),
                             layout="constrained")
    unit = UNITS.get(v, "")
    for r, (s, li) in enumerate(rows):
        mm, pm = mean_maps[(v, s, li)]
        # Shared colour scale for model and persistence at this (lead, depth).
        vmax = float(np.nanpercentile(np.concatenate([mm.ravel(), pm.ravel()]), 99))
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.where(pm > 0, mm / pm, np.nan)
        tag = f"day {s}, {levels[li]:.1f} m"
        im0 = axes[r, 0].imshow(mm, vmin=0, vmax=vmax, cmap="magma")
        axes[r, 0].set_title(f"model MAE — {tag}", fontsize=10)
        axes[r, 1].imshow(pm, vmin=0, vmax=vmax, cmap="magma")
        axes[r, 1].set_title(f"persistence MAE — {tag}", fontsize=10)
        fig.colorbar(im0, ax=axes[r, :2].tolist(), fraction=0.015, pad=0.01,
                     label=unit)
        im2 = axes[r, 2].imshow(ratio, norm=LogNorm(vmin=0.25, vmax=4), cmap="RdBu_r")
        axes[r, 2].set_title(f"model / persistence — {tag}", fontsize=10)
        cb = fig.colorbar(im2, ax=axes[r, 2], fraction=0.03, pad=0.01,
                          label="ratio (<1 blue = model wins)")
        cb.set_ticks([0.25, 0.5, 1, 2, 4])
        cb.set_ticklabels(["0.25", "0.5", "1", "2", "4"])
        cb.minorticks_off()
        for a in axes[r]:
            a.axis("off")
    fig.suptitle(f"{v}: time-mean |error| per cell ({unit}), {n_starts} rollout starts; "
                 "land blank", fontsize=13)
    fig.savefig(out_path, dpi=100)
    plt.close(fig)
    print(f"[plot] wrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/oasis_era5_glorys_config.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--residual", action="store_true",
                    help="Checkpoint was trained with residual prediction. MUST match.")
    ap.add_argument("--single-depth-stat", action="store_true",
                    help="Pooled normalisation. OMIT for per-depth (runs from 2026-08-22).")
    ap.add_argument("--depth-indices", nargs="+", default=None,
                    help="'config' = the config's list (25 levels); explicit ints; "
                         "default = legacy d26.")
    ap.add_argument("--leads", type=int, nargs="+", default=[1, 10])
    ap.add_argument("--rollout-starts", type=int, default=5)
    ap.add_argument("--map-depths", type=float, nargs="+", default=[0.0, 100.0, 1000.0],
                    help="Target depths (m); each maps to the nearest trained level.")
    ap.add_argument("--data-dir", default="Agent Report/Experiment data/high-res")
    ap.add_argument("--fig-dir", default="Agent Report/high-res")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
