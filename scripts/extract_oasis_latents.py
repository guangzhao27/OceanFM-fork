"""Extract frozen OASIS latents (+ AMOC streamfunctions) for linear probing.

This is the one piece of infrastructure the downstream probe plan needs that the
repo did not already have; see `Agent Report/downstream_probe_design.md`.

What it writes, per sampled date `t`:
  * `z_backbone`  (n_tokens, 512)  -- the backbone output, i.e. what the decoder
                                      is handed. The default probe input.
  * `z_encoder`   (n_tokens, 256)  -- optional (`--save-encoder`). Nearly free
                                      from the same forward, and it answers the
                                      question a reviewer will ask: does the gain
                                      come from pretraining or from the Swin
                                      backbone architecture?
  * `psi_truth`   (L, n_lat)       -- overturning streamfunction from the TRUE
                                      `vo` at time `t`, physical units (Sv).
  * `psi_pred`    (L, n_lat)       -- same from the model's own one-step
                                      prediction. Free here, and it is the
                                      zero-shot floor the probe must beat.
  * `times`       (n,)             -- so the probe can shift labels in time.

Why sampling on a regular stride matters
----------------------------------------
With `--stride 5`, `psi` is stored on a regular 5-day grid, so a probe target at
lead `Delta` is just an index shift in the SAME series for every Delta that is a
multiple of the stride: 5, 10, 30, 90, 180, 365 days all come free from one pass.
Reading is chunk-bound (the zarr chunk is one full global 3D volume per day,
~1.76 GB per variable), so recomputing `psi` per lead would otherwise cost a full
re-read each time.

Why the whole model runs even though only the encoder+backbone are needed
------------------------------------------------------------------------
The latents are captured with forward hooks and `model(batch)` is called
normally, rather than by reimplementing `OASIS.forward` up to the backbone. The
forward does a lot before the encoder -- `batch_transform_hook`, dtype cast,
`normalise` (a no-op here by monkeypatch), `crop`, device move, static-var
expansion, positive-variable clamps, `_pre_encoder_hook` -- and any drift between
a reimplementation and the real path would silently change what the latent
represents. The wasted decoder compute is irrelevant because the loop is
loader-bound (~5.5 s/sample), and under `no_grad` the decoder stores no
activations.

Usage (isolate the checkpoint first -- never point this at a live training dir):
    python scripts/extract_oasis_latents.py \
        --checkpoint checkpoints/_probe_arm3 --tag global_step20000 \
        --years 2017 2018 2019 --stride 5 --residual --depth-indices config \
        --out-dir "Agent Report/Experiment data/latents"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.oasis_wrappers import build_oasis_model          # noqa: E402
from src.data.era5_glorys_dataset import Era5GlorysZarrDataset   # noqa: E402
from src.data.loaders import collate_xarray_aurora               # noqa: E402
from src.train.amoc import overturning_streamfunction            # noqa: E402

# Reuse the eval script's checkpoint loader and Batch monkeypatches verbatim so
# the two paths cannot drift.
from scripts.eval_oasis_rollout import (                          # noqa: E402
    load_checkpoint, patch_oasis_batch, _denorm_vo,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/oasis_era5_glorys_config.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--years", type=int, nargs="+", required=True)
    ap.add_argument("--stride", type=int, default=5,
                    help="Sample every Nth window. Targets at any lead that is a "
                         "multiple of this stride are then free index shifts.")
    ap.add_argument("--out-dir", default="Agent Report/Experiment data/latents")
    ap.add_argument("--save-encoder", action="store_true")
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"],
                    help="Latent storage dtype. float16 halves the footprint and "
                         "is ample for a linear probe; the run aborts if any value "
                         "would overflow it.")
    ap.add_argument("--residual", action="store_true",
                    help="REQUIRED for an Arm-3 checkpoint. The config still "
                         "carries the Arm-1 default residual_prediction=false.")
    ap.add_argument("--depth-indices", default="config",
                    help="'config' (25 levels, current checkpoints) or a "
                         "comma-separated list.")
    ap.add_argument("--lat-min", type=float, default=-34.0)
    ap.add_argument("--lat-max", type=float, default=70.0)
    args = ap.parse_args()

    cfg = OmegaConf.load(args.config)
    xcfg = cfg.xarray
    model_cfg = cfg.model_stages[cfg.aurora_model.stage]
    if args.depth_indices != "config":
        xcfg.depth_indices = [int(v) for v in args.depth_indices.split(",")]
    # psi must be integrated over the real field, so land stays NaN-free here for
    # the same reason eval_oasis_rollout pins it: keep the dataset's behaviour
    # independent of whatever training has toggled.
    xcfg.mask_land_in_targets = False

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"device={device}  ckpt={args.checkpoint}[{args.tag}]  years={args.years}")
    print(f"[extract] residual_prediction={args.residual}  "
          f"single_depth_stat={xcfg.single_depth_stat}  "
          f"depth_indices={len(xcfg.depth_indices)} levels")

    patch_oasis_batch()

    paths = [str(Path(xcfg.zarr_dir) / xcfg.zarr_pattern.format(year=y))
             for y in sorted(args.years)]
    ds = Era5GlorysZarrDataset(
        paths, cfg=xcfg,
        external_stats_path=str(xcfg.external_stats_path),
        ocean_mask_2d_path=str(xcfg.ocean_mask_2d_path),
        ocean_mask_3d_path=str(xcfg.ocean_mask_3d_path),
        normalise_inputs=True, normalise_targets=True,
    )
    idxs = list(range(0, len(ds), args.stride))
    print(f"dataset {len(ds)} windows -> {len(idxs)} samples at stride {args.stride}")

    model = build_oasis_model(xcfg, model_cfg, use_small_model=False,
                              residual_prediction=bool(args.residual))
    load_checkpoint(model, args.checkpoint, args.tag)
    model = model.to(device).to(torch.bfloat16).eval()

    # --- capture encoder / backbone outputs without touching OASIS.forward ---
    cap: dict[str, torch.Tensor] = {}
    h1 = model.encoder.register_forward_hook(
        lambda m, i, o: cap.__setitem__("enc", o.detach()))
    h2 = model.backbone.register_forward_hook(
        lambda m, i, o: cap.__setitem__("bb", o.detach()))

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    store = None
    times, psis_t, psis_p = [], [], []
    lat_sel_np = depth_np = lat_grid_np = lon_grid_np = None
    np_dtype = np.dtype(args.dtype)
    FP16_MAX = 65504.0

    for n, idx in enumerate(idxs):
        inp, tgt = ds[idx]
        batch_in, _ = collate_xarray_aurora([(inp, tgt)])
        with torch.no_grad():
            pred = model(batch_in)

        bb = cap["bb"].float().cpu().numpy()[0]          # (tokens, 512)
        if np_dtype == np.float16 and np.abs(bb).max() > FP16_MAX:
            raise SystemExit(f"latent overflows float16 at sample {idx}; rerun with "
                             f"--dtype float32")
        if store is None:
            store = {"bb": np.lib.format.open_memmap(
                out / f"z_backbone_{args.tag}.npy", mode="w+",
                dtype=np_dtype, shape=(len(idxs), *bb.shape))}
            print(f"  z_backbone shape {(len(idxs), *bb.shape)} dtype {np_dtype}")
            if args.save_encoder:
                e = cap["enc"].float().cpu().numpy()[0]
                store["enc"] = np.lib.format.open_memmap(
                    out / f"z_encoder_{args.tag}.npy", mode="w+",
                    dtype=np_dtype, shape=(len(idxs), *e.shape))
        store["bb"][n] = bb.astype(np_dtype)
        if args.save_encoder:
            store["enc"][n] = cap["enc"].float().cpu().numpy()[0].astype(np_dtype)

        # ---- psi in PHYSICAL units, truth at time t and the model's t+1 ----
        # `amoc_from_batch` is NOT used for the input: it takes element [0, 0],
        # which for a T=2 history batch is x_{t-1}, not x_t.
        p_dn = _denorm_vo(pred, ds)
        i_dn = _denorm_vo(batch_in, ds)
        vo_p = p_dn.atmos_vars["vo"][0, 0]               # (L, H, W), already t+1
        n_lat = vo_p.shape[-2]
        vo_t = i_dn.atmos_vars["vo"][0, -1][:, :n_lat, :]  # LAST history frame
        lat = batch_in.metadata.lat[:n_lat]
        lon = batch_in.metadata.lon
        lev = batch_in.metadata.atmos_levels
        psi_t, lat_sel = overturning_streamfunction(
            vo_t, lat, lon, lev, lat_min=args.lat_min, lat_max=args.lat_max)
        psi_p, _ = overturning_streamfunction(
            vo_p, lat, lon, lev, lat_min=args.lat_min, lat_max=args.lat_max)
        psis_t.append(psi_t.cpu().numpy().astype(np.float32))
        psis_p.append(psi_p.cpu().numpy().astype(np.float32))
        times.append(np.datetime64(batch_in.metadata.time[-1]))
        if lat_sel_np is None:
            lat_sel_np = lat_sel.cpu().numpy()
            depth_np = np.asarray(lev, dtype=np.float64)
            # The FULL cropped grid, needed to map latent tokens back to
            # coordinates: token (j, k) covers grid rows [40j, 40j+patch) and
            # columns [40k, 40k+patch). Saving it beats reconstructing it
            # analytically downstream, where an off-by-one silently mislocates
            # every probe feature.
            lat_grid_np = lat.cpu().numpy()
            lon_grid_np = lon.cpu().numpy()

        del pred, p_dn, i_dn, vo_p, vo_t
        cap.clear()
        if n % 20 == 0:
            print(f"  [{n+1}/{len(idxs)}] idx={idx} t={times[-1]}", flush=True)

    h1.remove(); h2.remove()
    np.savez(out / f"amoc_series_{args.tag}.npz",
             psi_truth=np.stack(psis_t), psi_pred=np.stack(psis_p),
             lat=lat_sel_np, depth=depth_np,
             lat_grid=lat_grid_np, lon_grid=lon_grid_np,
             patch_size=int(model_cfg.patch_size),
             times=np.array(times), stride=args.stride,
             years=np.array(sorted(args.years)))
    print(f"\n[out] {out}/z_backbone_{args.tag}.npy")
    print(f"[out] {out}/amoc_series_{args.tag}.npz  "
          f"psi {np.stack(psis_t).shape} on a {args.stride}-day grid")


if __name__ == "__main__":
    main()
