from typing import Dict, Tuple, List, Optional
from dataclasses import dataclass
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

import xarray as xr

from datetime import datetime, timedelta, timezone

from configs.xarray_config import XarrayConfig

def _find_dim(ds: xr.Dataset, candidates: Tuple[str, ...]) -> str:
    for c in candidates:
        if c in ds.dims or c in ds.coords:
            return c
    raise KeyError(f"None of {candidates} found. Dims={tuple(ds.dims)}, Coords={tuple(ds.coords)}")

def _to_f32_numpy(da: xr.DataArray) -> np.ndarray:
    arr = da.to_numpy()
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32, copy=False)
    return arr

def _partition_vars(ds, wanted: Tuple[str, ...]):
    present = tuple(v for v in wanted if v in ds.data_vars)
    missing = tuple(v for v in wanted if v not in ds.data_vars)
    return present, missing


EPS = 1e-6  # to avoid zero std
class XarrayNextStep(Dataset):
    """
    Each __getitem__ returns a pair of dicts (inp, tgt).
    dict has four keys: var_2d, var_3d, static_vars, metadata.
    - var_2d: dict of 2d variables (name -> tensor)
    - var_3d: dict of 3d variables (name -> tensor)
    - static_vars: dict of static variables (name -> tensor)
    - metadata: dict with keys lat, lon, time, levels (all tensors)
    
    Shapes:
      var_2d:  (B=1, T, H, W)   with T=history for inp, T=1 for tgt
      var_3d: (B=1, T, L, H, W)
    """
    def __init__(
        self,
        ds: xr.Dataset,
        cfg: "XarrayConfig",
        fill_value: float = 0.0,
        normalise_inputs: bool = True,
        normalise_targets: bool = False, 
        external_stats_2d: Optional[Dict[str, Dict[str, float]]] = None,
        external_stats_3d: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
    ):
        self.ds = ds
        self.cfg = cfg
        self.fill_value = fill_value
        self.normalise_inputs = normalise_inputs
        self.normalise_targets = normalise_targets

        # --- dims
        self.time_name = _find_dim(ds, cfg.time_dim_candidates)
        self.lat_name  = _find_dim(ds, cfg.lat_dim_candidates)
        self.lon_name  = _find_dim(ds, cfg.lon_dim_candidates)
        self.level_name = None
        for cand in cfg.level_dim_candidates:
            if cand in ds.dims or cand in ds.coords:
                self.level_name = cand
                break

        # --- vars present
        var_2d_present, var_2d_missing = _partition_vars(ds, cfg.var_2d_names)
        var_3d_present, var_3d_missing = _partition_vars(ds, cfg.var_3d_names)
        self.var_2d_names = var_2d_present
        self.var_3d_names = var_3d_present
        if var_3d_missing or var_2d_missing:
            import warnings
            warnings.warn(
                f"[XarrayAuroraNextStep] Missing variables — "
                f"2d: {var_2d_missing or 'none'}, 3d: {var_3d_missing or 'none'}. "
                f"Continuing with existing variables only."
            )

        # --- time window (center-index convention)
        self.nt = ds.sizes[self.time_name]
        self.start = self.cfg.history - 1
        self.end   = self.nt - self.cfg.horizon - 1
        if self.end < self.start:
            raise ValueError("Not enough time steps for history/horizon settings.")

        # --- levels for slicing
        if self.level_name is not None:
            levels_all = ds[self.level_name].to_numpy().tolist()
            if cfg.select_levels is None:
                self.levels = tuple(int(x) for x in levels_all)
                self.level_isel = slice(None)
            else:
                idxs = [int(levels_all.index(l)) for l in cfg.select_levels]
                self.levels = tuple(int(l) for l in cfg.select_levels)
                self.level_isel = idxs
        else:
            self.levels = tuple()
            self.level_isel = slice(None)

        # --- cache coords
        self.lat_np = _to_f32_numpy(ds[self.lat_name])
        self.lon_np = _to_f32_numpy(ds[self.lon_name])

        self.static_vars_np: Dict[str, np.ndarray] = {}
        if "tos" in ds:
            tos0 = ds["tos"].isel({self.time_name: 0}).to_numpy()
            sea_mask = ~np.isnan(tos0)
            self.static_vars_np["sea_mask"] = sea_mask.astype(np.float32)
        else:
            raise KeyError("[XarrayAuroraNextStep] 'tos' not found, cannot build sea_mask.")

        # --- stats (compute if not provided)
        self.stats_2d: Dict[str, Dict[str, float]] = external_stats_2d or {}
        self.stats_3d: Dict[str, Dict[str, np.ndarray]] = external_stats_3d or {}

        if not external_stats_2d or not external_stats_3d:
            self._compute_stats_from_xarray()

    # ---------- stats computation ----------
    def _compute_stats_from_xarray(self):
        # 2D vars: mean/std over (time, lat, lon)
        for v in self.var_2d_names:
            if v in self.stats_2d:
                continue
            da = self.ds[v]
            mean = float(da.mean(dim=(self.time_name, self.lat_name, self.lon_name), skipna=True).to_numpy())
            std  = float(da.std (dim=(self.time_name, self.lat_name, self.lon_name), skipna=True).to_numpy())
            std = max(std, EPS)
            self.stats_2d[v] = {"mean": mean, "std": std}

        # 3D vars: per-level mean/std over (time, lat, lon)
        for v in self.var_3d_names:
            if v in self.stats_3d:
                continue
            da = self.ds[v]
            if self.level_name is not None and self.level_isel != slice(None):
                da = da.isel({self.level_name: self.level_isel})
            # reduce over time/space but keep level
            mean_da = da.mean(dim=(self.time_name, self.lat_name, self.lon_name), skipna=True)
            std_da  = da.std (dim=(self.time_name, self.lat_name, self.lon_name), skipna=True)
            mean = mean_da.to_numpy().astype(np.float32).reshape(-1)  # shape [L]
            std  = std_da .to_numpy().astype(np.float32).reshape(-1)
            std  = np.maximum(std, EPS)
            self.stats_3d[v] = {"mean": mean, "std": std}

    # ---------- slicing ----------
    def __len__(self):
        return self.end - self.start + 1

    def _slice_2d(self, name: str, t_idx: List[int]) -> np.ndarray:
        da = self.ds[name].isel({self.time_name: t_idx})
        da = da.transpose(self.time_name, self.lat_name, self.lon_name)
        return _to_f32_numpy(da)  # (T,H,W)

    def _slice_3d(self, name: str, t_idx: List[int]) -> np.ndarray:
        da = self.ds[name].isel({self.time_name: t_idx})
        if self.level_name is not None and self.level_isel != slice(None):
            da = da.isel({self.level_name: self.level_isel})
        order = (self.time_name, self.level_name, self.lat_name, self.lon_name) if self.level_name else (self.time_name, self.lat_name, self.lon_name)
        da = da.transpose(*order)
        arr = _to_f32_numpy(da)
        if self.level_name is None:
            arr = arr[:, None, ...]  # (T,1,H,W)
        return arr  # (T,L,H,W)

    @staticmethod
    def _fill_and_norm_2d(x: torch.Tensor, mean: float, std: float) -> torch.Tensor:
        # x: (1,T,H,W)
        m = torch.as_tensor(mean, dtype=x.dtype, device=x.device).view(1, 1, 1, 1)
        s = torch.as_tensor(std,  dtype=x.dtype, device=x.device).view(1, 1, 1, 1)
        x = torch.where(torch.isfinite(x), x, m)  # fill NaNs with mean
        return (x - m) / s

    @staticmethod
    def _fill_and_norm_3d(x: torch.Tensor, meanL: np.ndarray, stdL: np.ndarray) -> torch.Tensor:
        # x: (1,T,L,H,W), meanL/stdL: np.ndarray[L]
        m = torch.from_numpy(meanL).to(x.dtype).to(x.device).view(1, 1, -1, 1, 1)
        s = torch.from_numpy(stdL ).to(x.dtype).to(x.device).view(1, 1, -1, 1, 1)
        x = torch.where(torch.isfinite(x), x, m)
        return (x - m) / s

    def __getitem__(self, i):
        center = i + self.start
        t_in   = list(range(center - (self.cfg.history - 1), center + 1, self.cfg.step))
        t_tgt  = center + self.cfg.horizon

        # tensors
        var_2d_in  = {k: torch.from_numpy(self._slice_2d(k, t_in)).unsqueeze(0)   for k in self.var_2d_names}
        var_3d_in  = {k: torch.from_numpy(self._slice_3d(k, t_in)).unsqueeze(0)   for k in self.var_3d_names}
        var_2d_tgt = {k: torch.from_numpy(self._slice_2d(k, [t_tgt])).unsqueeze(0) for k in self.var_2d_names}
        var_3d_tgt = {k: torch.from_numpy(self._slice_3d(k, [t_tgt])).unsqueeze(0) for k in self.var_3d_names}
        static_in  = {k: torch.from_numpy(v) for k, v in self.static_vars_np.items()}

        # ---- fill + normalise ----
        if self.normalise_inputs:
            for k, x in var_2d_in.items():
                stats = self.stats_2d[k] 
                var_2d_in[k] = self._fill_and_norm_2d(x, stats["mean"], stats["std"])
            for k, x in var_3d_in.items():
                stats = self.stats_3d[k]  # per-level arrays
                var_3d_in[k] = self._fill_and_norm_3d(x, stats["mean"], stats["std"])

        if self.normalise_targets:
            for k, x in var_2d_tgt.items():
                stats = self.stats_2d[k]
                var_2d_tgt[k] = self._fill_and_norm_2d(x, stats["mean"], stats["std"])
            for k, x in var_3d_tgt.items():
                stats = self.stats_3d[k]
                var_3d_tgt[k] = self._fill_and_norm_3d(x, stats["mean"], stats["std"])
        else:
            # even if we don't normalise targets, still fill NaNs with the mean to keep the loss finite if needed.
            for k, x in var_2d_tgt.items():
                m = self.stats_2d[k]["mean"]
                var_2d_tgt[k] = torch.where(torch.isfinite(x), x, torch.as_tensor(m, dtype=x.dtype, device=x.device))
            for k, x in var_3d_tgt.items():
                mL = torch.from_numpy(self.stats_3d[k]["mean"]).to(x.dtype).to(x.device).view(1, 1, -1, 1, 1)
                var_3d_tgt[k] = torch.where(torch.isfinite(x), x, mL)

        # metadata (single datetime in a 1-tuple)
        time_center = self.ds[self.time_name].isel({self.time_name: center}).item()
        time_target = self.ds[self.time_name].isel({self.time_name: t_tgt}).item()
        meta_in = dict(lat=torch.from_numpy(self.lat_np),
                       lon=torch.from_numpy(self.lon_np),
                       time=(time_center,),
                       levels=self.levels)
        meta_tg = dict(lat=torch.from_numpy(self.lat_np),
                       lon=torch.from_numpy(self.lon_np),
                       time=(time_target,),
                       levels=self.levels)

        inp = dict(var_2ds=var_2d_in, var_3ds=var_3d_in, static_vars=static_in, metadata=meta_in)
        tgt = dict(var_2ds=var_2d_tgt, var_3ds=var_3d_tgt, static_vars=static_in, metadata=meta_tg)
        return inp, tgt

def main():
    cfg = XarrayConfig()
    data_path = '/pscratch/sd/g/gzhao27/OFM/data/combined_omip2_Omon_gr_v20190802_006201-012212.nc'
    ds = ds = xr.open_dataset(data_path, decode_times=False)
    xarraydata = XarrayNextStep(ds, cfg)
    print(f"Dataset length: {len(xarraydata)}")
    
if __name__ == "__main__":
    main()