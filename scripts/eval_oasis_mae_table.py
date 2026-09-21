"""
Physical-unit MAE table over a 10-day autoregressive rollout — the cross-run
baseline.

This exists to be COMPARABLE ACROSS TRAINING CHANGES. The training procedure is
about to change substantially (ocean-only loss, volume weighting, ice masking,
different LR schedule), and z-score metrics will not survive that: the moment
normalisation or the loss definition changes, z-score numbers stop meaning the
same thing. Physical units (degC, psu, m/s, m) do not move.

Conventions — pinned deliberately, do not change without re-running the baseline:

  * MAE, not RMSE: less sensitive to a handful of extreme cells, so the table
    stays readable across runs of differing stability.
  * Physical units throughout: MAE_phys = MAE_zscore * std.
  * Land excluded everywhere (`mask_land_in_targets`), via the target's own NaN.
  * SEA-ICE VARIABLES ARE SCORED ONLY WHERE THERE IS ICE (`mask_ice_velocity`).
    The ice footprint is siconc's NaN pattern at the target step, so it follows
    the ice edge and all four ice variables share one mask. Without this, ~84%
    of the "ocean" points for usi/vsi are ice-free water where GLORYS stores
    NaN -> filled to a constant 0, and the score is dominated by reproducing a
    structural zero rather than by ice dynamics.
  * 3D variables are averaged over depth weighted by LAYER THICKNESS x ocean
    area of the level (i.e. ocean volume), so the depth integral is physical and
    near-empty deep levels cannot skew the mean.
  * cos(latitude) cell-area weighting on every spatial mean, via the same
    `cos_lat_weight` the loss uses. Without it the tiny polar cells of a regular
    lat-lon grid are counted equal to equatorial ones and the global mean leans
    polar. NB this differs from the other figures in the report, which predate
    the change and carry no cos(lat) term — do not compare across the two.

Usage:
    python scripts/eval_oasis_mae_table.py \
        --checkpoint checkpoints/oasis_d26_S_run01 --tag global_step6500
"""
import argparse
import gc
import sys
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
sys.path.append(str(repo_root))

import dataclasses
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint

from src.models.oasis_wrappers import build_oasis_model
from src.models.oasis import Batch as OASISBatch, Metadata as OASISMetadata
from src.data.era5_glorys_dataset import Era5GlorysZarrDataset
from src.data.loaders import collate_xarray_aurora
from src.train.loss import _crop_to_pred, layer_thickness, cos_lat_weight

LEGACY_D26 = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
              32, 34, 36, 38, 40, 42, 44, 46, 48, 49]

UNITS = {"zos": "m", "mlotst": "m", "bottomT": "degC", "sithick": "m",
         "siconc": "fraction", "usi": "m/s", "vsi": "m/s",
         "thetao": "degC", "so": "psu", "uo": "m/s", "vo": "m/s"}


def patch_oasis_batch():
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

    missing, unexpected = model.load_state_dict({_fix(k): v for k, v in sd.items()},
                                                strict=False)
    print(f"[ckpt] {ckpt_dir}/{tag}: {len(missing)} missing, {len(unexpected)} unexpected")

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
    unfilled = [k for k in missing if "atmos_gain" in k]
    if unfilled:
        print(f"[ckpt] NOTE: --per-level-gain is on but the checkpoint has no gain "
              f"({len(unfilled)} tensors); they stay at their initialisation of 1, "
              f"which is equivalent to not using the gain at all.")
    return model


def masked_mae(pred, tgt, dim, wlat):
    """cos(lat)-weighted MAE over `dim`, counting only finite target points.

    With mask_land_in_targets on, non-finite marks land and — for the ice
    variables — ice-free water, so this single rule implements both exclusions.

    `wlat` is the cos(latitude) cell-area weight, shaped to broadcast over the
    trailing (H, W) dims. Returns (mae, weighted_area) — the second value is the
    cos-weighted valid area, which is what the depth aggregation must weight by
    so that the level term is a true area, not a raw grid-cell count.
    """
    valid = torch.isfinite(tgt)
    w = wlat * valid                                   # zero where invalid
    diff = (pred - torch.nan_to_num(tgt)).abs() * w
    wsum = w.sum(dim=dim)
    return diff.sum(dim=dim) / wsum.clamp_min(1e-12), wsum


def persistence_pred(cur, patch):
    """A persistence 'forecast': the last input frame, unchanged.

    Produced through the SAME code path as a model prediction — same masks, same
    cos(lat)/dz weighting, same z-to-physical conversion — so the baseline row of
    the benchmark table cannot drift away from the model rows. Feeding it back
    keeps the state pinned at x_t, which is exactly what persistence means at
    every lead time.

    (Equivalently: a residual model with zeroed decoder heads. That equivalence is
    the analytic gate on the residual implementation — see Agent Report/todo.md.)
    """
    return dataclasses.replace(
        cur,
        surf_vars={k: v[:, -1:].float() for k, v in cur.surf_vars.items()},
        atmos_vars={k: v[:, -1:].float() for k, v in cur.atmos_vars.items()},
    )


def build_hygiene(ds, n_lat, device, dtype):
    """Masks + fill values for `advance`, taken from the dataset itself so the
    fed-back frames match what the loader would have produced.

    `n_lat` is the PREDICTION's latitude extent — `Batch.crop` drops the last row
    when H % patch == 1 (2041 -> 2040 at patch 40), so the masks must be cropped
    the same way.
    """
    ice_vars = tuple(getattr(ds.cfg, "ice_velocity_vars", ("usi", "vsi")))
    ice_ref = str(getattr(ds.cfg, "ice_ref_var", "siconc"))
    m2 = ds.ocean_mask_2d[:, :n_lat, :].to(device=device).bool().unsqueeze(0)
    m3 = ds.ocean_mask_3d[:, :n_lat, :].to(device=device).bool()[None, None]
    # z-score of a physical zero: what the loader writes for ice-free water.
    zero_z = {v: (0.0 - float(ds.stats_2d[v]["mean"])) / max(float(ds.stats_2d[v]["std"]), 1e-8)
              for v in ice_vars}
    # z-score of the 0.15 sea-ice extent threshold (a standard definition, not a
    # tuned number).
    rm, rs = float(ds.stats_2d[ice_ref]["mean"]), max(float(ds.stats_2d[ice_ref]["std"]), 1e-8)
    hyg = {"ocean2d": m2, "ocean3d": m3, "ice_vars": ice_vars, "ice_ref": ice_ref,
           "ice_z_thresh": (0.15 - rm) / rs, "zero_z": zero_z}
    print(f"[hygiene] land->0; {list(ice_vars)} gated by {ice_ref}>=0.15 "
          f"(z {hyg['ice_z_thresh']:+.4f}) -> z {[round(v,4) for v in zero_z.values()]}")
    return hyg


def advance(current_in, pred, tgt_batch, era5_names, hygiene=None):
    """Roll the history window forward one day.

    ERA5 forcings come from ground truth (teacher forced), ocean variables from
    the model's own prediction. Ground-truth frames carry NaN on land now that
    targets are masked, and feeding a NaN in would poison the whole forward pass,
    so they are refilled with 0 — exactly what land is in z-score space.

    `hygiene` re-imposes the input pipeline's own conventions on the fed-back
    frames. Without it the loop feeds the model states it was never trained on,
    in two places where the prediction carries NO gradient and is therefore
    arbitrary:

      * **Land.** `nan_to_num` above is a no-op for the ocean variables (a model
        prediction has no NaNs), so land cells of the prediction went straight
        back in. That is bounded while the model predicts absolute state, but
        with residual prediction it becomes `land_k = sum_i delta_i` — an
        unconstrained random walk, and land and ocean are mixed together by the
        patch-embedding convolution and by Swin attention.
      * **Ice velocity off the ice.** `usi`/`vsi` are masked out of the loss over
        the ~82% of the ocean with no ice, so the model is untrained there. The
        gate uses the model's OWN predicted `siconc` (there is no ground truth at
        forecast time) at the standard 0.15 sea-ice extent threshold.

    Expects `hygiene` = {"ocean2d", "ocean3d", "ice_vars", "ice_ref",
    "ice_z_thresh", "zero_z"} — see `build_hygiene`.
    """
    def _clean_surf(k, frame):
        if hygiene is None or k in era5_names:
            return frame
        if k in hygiene["ice_vars"]:
            ice = pred.surf_vars[hygiene["ice_ref"]] >= hygiene["ice_z_thresh"]
            frame = torch.where(ice, frame, frame.new_tensor(hygiene["zero_z"][k]))
        return torch.where(hygiene["ocean2d"], frame, frame.new_zeros(()))

    new_surf = {}
    for k, v in current_in.surf_vars.items():
        src = tgt_batch.surf_vars[k] if k in era5_names else pred.surf_vars[k]
        frame = torch.nan_to_num(src, nan=0.0).to(device=v.device, dtype=v.dtype)
        frame = _clean_surf(k, frame)
        new_surf[k] = torch.cat([v[:, 1:], frame], dim=1)
    new_atmos = {}
    for k, v in current_in.atmos_vars.items():
        frame = torch.nan_to_num(pred.atmos_vars[k], nan=0.0).to(
            device=v.device, dtype=v.dtype)
        if hygiene is not None:
            frame = torch.where(hygiene["ocean3d"], frame, frame.new_zeros(()))
        new_atmos[k] = torch.cat([v[:, 1:], frame], dim=1)
    meta = OASISMetadata(
        lat=current_in.metadata.lat, lon=current_in.metadata.lon,
        time=tuple(t + timedelta(days=1) for t in current_in.metadata.time),
        atmos_levels=current_in.metadata.atmos_levels,
        rollout_step=int(pred.metadata.rollout_step),
    )
    return OASISBatch(surf_vars=new_surf, static_vars=current_in.static_vars,
                      atmos_vars=new_atmos, metadata=meta)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/oasis_era5_glorys_config.yaml")
    ap.add_argument("--checkpoint", default="checkpoints/oasis_d26_S_run01")
    ap.add_argument("--tag", default="global_step6500")
    ap.add_argument("--rollout-steps", type=int, default=10)
    ap.add_argument("--rollout-starts", type=int, default=5)
    ap.add_argument("--data-dir", default="Agent Report/Experiment data/high-res")
    ap.add_argument("--persistence", action="store_true",
                    help="Score the PERSISTENCE baseline instead of a model: the "
                         "forecast is the last input frame at every lead time. "
                         "Uses the identical masking/weighting/unit path, so the "
                         "baseline row is guaranteed comparable. No checkpoint is "
                         "loaded; pass any string for <ckpt>.")
    ap.add_argument("--single-depth-stat", action="store_true",
                    help="Pooled (one sigma per variable) normalisation. OMIT for "
                         "per-depth, which is what runs from 2026-08-22 use. MUST "
                         "match how the checkpoint was trained.")
    ap.add_argument("--residual", action="store_true",
                    help="The checkpoint was trained with residual prediction "
                         "(prediction = x_t + decoder_output).")
    ap.add_argument("--per-level-gain", action="store_true",
                    help="The checkpoint was trained with oasis_arch.per_level_gain=true, i.e. the decoder carries a per-(3D variable, level) output gain. Like --residual this is NOT inherited from the config: without it the gains are dropped on load and every level is scored at gain 1.")
    ap.add_argument("--depth-indices", type=int, nargs="+", default=None,
                    help="Override the level set; defaults to the legacy d26 list.")
    args = ap.parse_args()

    cfg = OmegaConf.load(args.config)
    xcfg = cfg.xarray
    model_cfg = cfg.model_stages[cfg.aurora_model.stage]
    patch = int(model_cfg.patch_size)

    # As-trained input geometry, but evaluation-time masking turned ON: the
    # masks decide which points are SCORED, not what the model is fed.
    xcfg.depth_indices = args.depth_indices or LEGACY_D26
    xcfg.mask_land_in_targets = True
    xcfg.mask_ice_velocity = True
    # PIN THE NORMALISATION SCHEME. This is not cosmetic: a checkpoint trained
    # with per-depth stats but evaluated with pooled stats (or vice versa) is fed
    # inputs at the wrong scale AND has its z-scores converted to physical units
    # with the wrong sigma. That silently happened once -- the numbers in the old
    # CLAUDE.md benchmark table came out ~4.6x too large for exactly this reason,
    # because the script inherited whatever the working-tree config happened to
    # say. Always state it explicitly for the checkpoint under test.
    xcfg.single_depth_stat = bool(args.single_depth_stat)

    era5 = set(xcfg.get("exclude_vars_from_loss", []) or [])
    v2d = [v for v in xcfg.var_2d_names if v not in era5]
    v3d = list(xcfg.var_3d_names)
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    patch_oasis_batch()
    print(f"2D: {v2d}\n3D: {v3d}\nice-masked: {list(getattr(xcfg,'ice_velocity_vars',('usi','vsi')))}")

    val_paths = [str(Path(xcfg.zarr_dir) / xcfg.zarr_pattern.format(year=y))
                 for y in sorted(xcfg.val_years)]
    ds = Era5GlorysZarrDataset(
        val_paths, cfg=xcfg,
        external_stats_path=str(xcfg.external_stats_path),
        ocean_mask_2d_path=str(xcfg.ocean_mask_2d_path),
        ocean_mask_3d_path=str(xcfg.ocean_mask_3d_path),
        normalise_inputs=True, normalise_targets=True)
    print(f"val windows: {len(ds)}")

    print(f"[eval] single_depth_stat={xcfg.single_depth_stat}  "
          f"residual_prediction={args.residual}  "
          f"per_level_gain={args.per_level_gain}  "
          f"depth_indices={len(xcfg.depth_indices)} levels  "
          f"stats={Path(str(xcfg.external_stats_path)).name}")

    if args.persistence:
        model = None
        print("[eval] PERSISTENCE baseline — no checkpoint loaded.")
    else:
        model = build_oasis_model(xcfg, model_cfg, use_small_model=False,
                                  residual_prediction=bool(args.residual),
                                  levels=tuple(ds.levels),
                                  per_level_gain=bool(args.per_level_gain))
        load_checkpoint(model, args.checkpoint, args.tag)
        model = model.to(device).to(torch.bfloat16).eval()

    std2d = {v: float(ds.stats_2d[v]["std"]) for v in v2d}
    std3d = {v: torch.as_tensor(np.asarray(ds.stats_3d[v]["std"], dtype=np.float32),
                                device=device) for v in v3d}
    dz = layer_thickness(ds.levels, device, torch.float32)
    ds_lat = torch.from_numpy(ds.lat_np)

    # Rollout starts, evenly spread, each with room for the full window and not
    # crossing a year boundary (windows never span years).
    n, w = len(ds), args.rollout_steps
    starts = []
    for g in np.linspace(0, n - w - 1, args.rollout_starts * 3).astype(int):
        if ds._index[g][0] == ds._index[min(g + w - 1, n - 1)][0]:
            starts.append(int(g))
        if len(starts) >= args.rollout_starts:
            break
    print(f"rollout starts: {starts}  x {w} steps")

    acc = {s: defaultdict(list) for s in range(1, w + 1)}
    hygiene = None  # built lazily once the prediction's lat extent is known
    for si, g in enumerate(starts, 1):
        inp_d, _ = ds[g]
        cur, _ = collate_xarray_aurora([(inp_d, inp_d)])
        cur = cur.crop(patch).to(device)
        for step in range(1, w + 1):
            _, tgt_d = ds[g + step - 1]
            _, btgt = collate_xarray_aurora([(inp_d, tgt_d)])
            btgt = btgt.crop(patch).to(device)
            pred = persistence_pred(cur, patch) if args.persistence else model(cur)

            # cos(lat) cell-area weight, sliced to the prediction's lat extent
            # (Batch.crop drops the last row), shaped to broadcast over (H, W).
            n_lat = pred.surf_vars[v2d[0]].shape[-2]
            wlat = cos_lat_weight(ds_lat, n_lat, device, torch.float32).view(-1, 1)
            if hygiene is None:
                hygiene = build_hygiene(ds, n_lat, device, torch.float32)

            for name in v2d:
                p = pred.surf_vars[name].float()
                t = _crop_to_pred(btgt.surf_vars[name], p).float()
                mae, area = masked_mae(p, t, dim=(-2, -1), wlat=wlat)
                if float(area.sum()) > 0:
                    acc[step][name].append(float(mae.mean()) * std2d[name])
            for name in v3d:
                p = pred.atmos_vars[name].float()
                t = _crop_to_pred(btgt.atmos_vars[name], p).float()
                mae_l, area_l = masked_mae(p, t, dim=(-2, -1), wlat=wlat)   # (B,T,L)
                mae_l = mae_l.mean(dim=tuple(range(mae_l.dim() - 1)))       # (L,)
                area = area_l.reshape(-1, area_l.shape[-1])[0]              # (L,)
                # physical per level, then volume-weighted:
                # thickness x cos(lat)-weighted ocean area of that level.
                phys_l = mae_l * std3d[name]
                wt = dz * area
                if float(wt.sum()) > 0:
                    acc[step][name].append(float((phys_l * wt).sum() / wt.sum()))
                # Regional `so` columns (added 2026-09-14). Salinity's error is
                # over-represented 3.2x north of 60N while thetao's is not, traced to
                # missing freshwater forcing (no evaporation; ERA5 `ro` is ~0 over
                # 97% of ocean points) -- log.md 2026-09-05. These ADD columns only;
                # the pinned global columns above are computed exactly as before.
                # The mask uses the same `ds_lat[:n_lat]` slice cos_lat_weight takes,
                # so it is aligned with the prediction rows whatever the orientation.
                if name == "so":
                    lat_rows = ds_lat[:n_lat].to(device=device, dtype=torch.float32).view(-1, 1)
                    for col, keep in (("so_ex60N", lat_rows <= 60.0),
                                      ("so_ex66N", lat_rows <= 66.5),
                                      ("so_arctic60N", lat_rows > 60.0)):
                        m_l, a_l = masked_mae(p, t, dim=(-2, -1), wlat=wlat * keep)
                        m_l = m_l.mean(dim=tuple(range(m_l.dim() - 1)))
                        a_l = a_l.reshape(-1, a_l.shape[-1])[0]
                        wt_r = dz * a_l
                        if float(wt_r.sum()) > 0:
                            acc[step][col].append(float((m_l * std3d[name] * wt_r).sum() / wt_r.sum()))

            cur = advance(cur, pred, btgt, era5, hygiene=hygiene)
            del pred, btgt
            gc.collect()
            torch.cuda.empty_cache()
        print(f"  [{si}/{len(starts)}] start {g} done", flush=True)

    rows = []
    for s in range(1, w + 1):
        row = {"lead_day": s}
        for name in v2d + v3d + ["so_ex60N", "so_ex66N", "so_arctic60N"]:
            row[name] = float(np.mean(acc[s][name])) if acc[s][name] else np.nan
        rows.append(row)
    df = pd.DataFrame(rows).set_index("lead_day")

    out = data_dir / f"rollout_mae_physical_{args.tag}.csv"
    df.to_csv(out, float_format="%.6g")
    hdr = " | ".join(f"{v} [{UNITS.get(v,'')}]" for v in v2d + v3d)
    print(f"\nMAE in physical units — {hdr}\n")
    print(df.to_string(float_format=lambda x: f"{x:.4g}"))
    print(f"\n[table] wrote {out}")
    print("\nConventions: land excluded; sea-ice vars scored only where ice exists "
          "(siconc NaN footprint at target step); 3D depth-averaged by layer "
          "thickness x cos(lat)-weighted level ocean area.")


if __name__ == "__main__":
    main()
