"""Smoke test: verify the 3D ocean mask flows through OASIS as a 5D static input.

The configured OMIP zarr stores were purged on pscratch, so this test builds a
tiny synthetic dataset (grid-matched to the real mask files: 180x360, 33 levels)
and drives the real dataset/collate/model code with it. Normalisation is disabled
(synthetic data is all-finite) so no external stats file is needed.

Checks, end to end on one sample:
  1. Dataset __getitem__ emits static_vars['ocean_mask_3d'] with shape (L, H, W)
     and static_vars['ocean_mask_2d'] with shape (H, W).
  2. model.forward's (B, T) insertion turns the 3D mask into 5D (B, T, L, H, W)
     and the 2D mask into 4D (B, T, H, W)  -> routes to static3d / static2d.
  3. The encoder registers 'ocean_mask_3d' as a 3D static var; a real encoder
     forward runs without shape errors.

Run:
  /pscratch/sd/g/gzhao27/conda/OFM_ds_train_clean/bin/python scripts/smoke_test_3d_mask.py
"""
import dataclasses
import sys
from pathlib import Path

import numpy as np
import torch
import xarray as xr
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import XarrayNextStep
from src.data.loaders import collate_xarray_aurora
from src.models.oasis_wrappers import build_oasis_model

H, W, L, NT = 180, 360, 33, 6


def build_synth_ds(xcfg) -> xr.Dataset:
    lat = np.linspace(89.5, -89.5, H).astype("float32")
    lon = np.linspace(0.5, 359.5, W).astype("float32")
    lev = np.arange(L).astype("float32")
    time = np.arange(NT).astype("float64")  # "days" -> read directly in collate

    data = {}
    for v in xcfg.var_2d_names:
        data[v] = (("time", "lat", "lon"), np.random.rand(NT, H, W).astype("float32"))
    for v in xcfg.var_3d_names:
        data[v] = (("time", "lev", "lat", "lon"),
                   np.random.rand(NT, L, H, W).astype("float32"))
    return xr.Dataset(data, coords=dict(lat=lat, lon=lon, lev=lev, time=time))


def main() -> int:
    cfg = OmegaConf.load("configs/deepspeed_config.yaml")
    xcfg = cfg.xarray
    stage = cfg.aurora_model.stage
    model_cfg = cfg.model_stages[stage]

    print(f"[cfg] stage={stage}  static_names={list(xcfg.static_names)}  "
          f"static3d_names={list(xcfg.static3d_names)}")
    assert "ocean_mask_3d" in list(xcfg.static3d_names)

    ds_xr = build_synth_ds(xcfg)
    print(f"[data] synthetic ds: 2d={list(xcfg.var_2d_names)} 3d={list(xcfg.var_3d_names)} "
          f"grid={H}x{W} L={L} NT={NT}")

    # Identity stats (unused because normalise is off, but required non-None).
    stats_2d = {v: {"mean": 0.0, "std": 1.0} for v in xcfg.var_2d_names}
    stats_3d = {v: {"mean": np.zeros(L, "float32"), "std": np.ones(L, "float32")}
                for v in xcfg.var_3d_names}

    ds = XarrayNextStep(
        ds=ds_xr,
        cfg=xcfg,
        external_stats_2d=stats_2d,
        external_stats_3d=stats_3d,
        ocean_mask_2d_path=xcfg.ocean_mask_2d_path,
        ocean_mask_3d_path=xcfg.ocean_mask_3d_path,
        # Enable input normalise so the real fill(NaN->mean) path runs on masked
        # land points; identity stats (mean 0, std 1) keep values otherwise unchanged.
        normalise_inputs=True,
        normalise_targets=False,
    )

    inp, tgt = ds[0]
    static = inp["static_vars"]
    print(f"[sample] static keys: {list(static.keys())}")
    for k, v in static.items():
        print(f"         {k}: shape={tuple(v.shape)} dtype={v.dtype}")

    # --- Check 1: dataset-level shapes ---
    assert "ocean_mask_3d" in static, "ocean_mask_3d missing from static_vars"
    m3, m2 = static["ocean_mask_3d"], static["ocean_mask_2d"]
    assert m3.dim() == 3 and m2.dim() == 2, (tuple(m3.shape), tuple(m2.shape))
    lL, lH, lW = m3.shape
    assert m2.shape == (lH, lW) == (H, W) and lL == L
    print(f"[check 1] PASS  ocean_mask_3d=(L={lL},H={lH},W={lW})  ocean_mask_2d=(H={lH},W={lW})")

    # --- collate, then replicate model.forward's (B,T) insertion ---
    inp_batch, _ = collate_xarray_aurora([(inp, tgt)])
    ref = next(iter(inp_batch.surf_vars.values()))
    B, T = ref.shape[0], ref.shape[1]
    inserted = dataclasses.replace(
        inp_batch,
        static_vars={
            k: v[None, None].repeat(B, T, *([1] * v.dim()))
            for k, v in inp_batch.static_vars.items()
        },
    )
    s3, s2 = inserted.static_vars["ocean_mask_3d"], inserted.static_vars["ocean_mask_2d"]
    print(f"[insert] ocean_mask_3d -> {tuple(s3.shape)} (dim={s3.dim()})  "
          f"ocean_mask_2d -> {tuple(s2.shape)} (dim={s2.dim()})")

    # --- Check 2: post-insertion ranks (encoder splits 4D->2D, 5D->3D) ---
    assert s3.dim() == 5 and tuple(s3.shape) == (B, T, L, H, W), tuple(s3.shape)
    assert s2.dim() == 4 and tuple(s2.shape) == (B, T, H, W), tuple(s2.shape)
    print("[check 2] PASS  3D mask is 5D (-> static3d), 2D mask is 4D (-> static2d)")

    # --- build model, confirm encoder registered the 3D static var ---
    model = build_oasis_model(xcfg, model_cfg, use_small_model=False).eval()
    enc = model.encoder
    print(f"[model] encoder.static3d_vars={enc.static3d_vars}")
    assert "ocean_mask_3d" in enc.static3d_vars
    print("[check 3a] PASS  encoder registered ocean_mask_3d in static3d_vars")

    # --- Check 3b: real encoder forward with the 3D mask present ---
    with torch.no_grad():
        x = enc(inserted, lead_time=model.timestep)
    print(f"[encoder] output shape={tuple(x.shape)}  dtype={x.dtype}")
    assert x.dim() == 3 and x.shape[0] == B and torch.isfinite(x).all()
    print(f"[check 3b] PASS  encoder forward ran with 3D mask; output (B,L,D)={tuple(x.shape)}")

    print("\nSMOKE TEST PASSED: 3D ocean mask flows as a 5D static input into OASIS.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
