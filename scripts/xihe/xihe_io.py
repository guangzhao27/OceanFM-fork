"""Build XiHe inputs from our ERA5+GLORYS zarr and unpack its outputs.

Layout pinned against XiHe's own 2019-01-01 sample (2026-09-18): every GLORYS
channel of the sample equals our zarr to fp16 rounding, with identical grid
(lat -80 -> 90 ascending, lon -180 -> 180), identical land mask, and land
stored as -32767. Two channels are NOT GLORYS in XiHe's pipeline and cannot be
reproduced from our zarr:
  * sst     -- OSTIA (GHRSST L4), MAE 0.41 degC vs GLORYS thetao level 0;
               we substitute thetao level 0.
  * u, v    -- ERA5 10 m wind daily mean, regridded by XiHe (corr 0.995,
               RMSE ~0.5 m/s vs our remap); we substitute our u10/v10.

Channel orders (external/xihe/src/data.yaml):
  surface file (52): zos, u, v, sst, then (thetao, so, uo, vo) at SURF_LV
  deep file    (48): zos, u, v, sst, then (thetao, so, uo, vo) at DEEP_LV
  surface output (50): zos, sst, then 4 vars at SURF_LV
  deep output    (44): 4 vars at DEEP_LV
"""
from __future__ import annotations

import numpy as np
import xarray as xr

# GLORYS native depth indices XiHe uses (23 levels, 0.494-643.57 m).
SURF_LV: list[int] = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 21]
DEEP_LV: list[int] = list(range(22, 33))
XIHE_LV: list[int] = SURF_LV + DEEP_LV
OCEAN_3D: tuple[str, ...] = ("thetao", "so", "uo", "vo")
LAND_FILL: float = -32767.0


def build_inputs(ds: xr.Dataset, t: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (surface (1,52,H,W), deep (1,48,H,W)) float32 for day index t."""
    d = ds.isel(time=t)
    fill = lambda a: np.where(np.isfinite(a), a, LAND_FILL).astype(np.float32)
    lv3 = {v: d[v].isel(depth=slice(0, 33)).values for v in OCEAN_3D}  # (33,H,W)
    head = [fill(d.zos.values),
            np.nan_to_num(d.u10.values, nan=0.0).astype(np.float32),
            np.nan_to_num(d.v10.values, nan=0.0).astype(np.float32),
            fill(lv3["thetao"][0])]  # sst := GLORYS thetao level 0

    def stack(levels: list[int]) -> np.ndarray:
        chans = head + [fill(lv3[v][l]) for l in levels for v in OCEAN_3D]
        return np.stack(chans)[None]

    return stack(SURF_LV), stack(DEEP_LV)


def split_output(ys: np.ndarray, yd: np.ndarray) -> dict[str, np.ndarray]:
    """Denormalised outputs ys (50,H,W), yd (44,H,W) -> {var: field}.

    3D vars come back as (23, H, W) on XIHE_LV; zos/sst as (H, W).
    """
    out = {"zos": ys[0], "sst": ys[1]}
    for j, v in enumerate(OCEAN_3D):
        out[v] = np.concatenate([ys[2 + j::4], yd[j::4]])
    return out
