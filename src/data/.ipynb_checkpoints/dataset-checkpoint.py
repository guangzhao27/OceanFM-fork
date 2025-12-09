from typing import Dict, Tuple, List, Optional
from dataclasses import dataclass
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from aurora.normalisation import locations, scales
import random
import os

import cftime
from cftime import date2num

import xarray as xr
import dask.array as da  # used implicitly via xarray chunking

from datetime import datetime, timedelta, timezone

from configs.xarray_config import XarrayConfig

#TODO: include zarr support

def _find_dim(ds: xr.Dataset, candidates: Tuple[str, ...]) -> str:
    for c in candidates:
        if c in ds.dims or c in ds.coords:
            return c
    raise KeyError(f"None of {candidates} found. Dims={tuple(ds.dims)}, Coords={tuple(ds.coords)}")

def _to_f32_numpy(da_like) -> np.ndarray:
    """
    Accepts xarray.DataArray or dask/ndarray.
    Triggers computation for the given slice only.
    """
    arr = np.asarray(da_like)  # compute if dask-backed, else cheap
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32, copy=False)
    return arr

def _partition_vars(ds, wanted: Tuple[str, ...]):
    present = tuple(v for v in wanted if v in ds.data_vars)
    missing = tuple(v for v in wanted if v not in ds.data_vars)
    return present, missing

def _dataset_chunks(cfg: "XarrayConfig", ds: xr.Dataset, time_name: str, lat_name: str, lon_name: str, level_name: Optional[str]):
    """
    Heuristic, overridable via cfg.chunks (if present).
    """
    # allow config override if provided
    if hasattr(cfg, "chunks") and isinstance(cfg.chunks, dict) and len(cfg.chunks) > 0:
        return cfg.chunks
    # sensible defaults
    chunks = {
        time_name: min(ds.sizes.get(time_name, 1), max(8, getattr(cfg, "history", 8))),   # small time windows
        # lat_name:  min(ds.sizes.get(lat_name, 1), 256),
        # lon_name:  min(ds.sizes.get(lon_name, 1), 256),
    }
    # if level_name is not None:
        # chunks[level_name] = min(ds.sizes.get(level_name, 1), 16)

    # --- Return chunked dataset ---
    return_ds = ds.chunk(chunks)
    return return_ds
        
    # return_ds = ds.chunk(chunks)
    # return return_ds

def fix_time_type(ds: xr.Dataset, time_name: str) -> xr.Dataset:
    """
    Convert non-numeric time coordinates to numeric days since 0001-01-01.
    """
    if time_name in ds.coords:
        time_var = ds[time_name]
        time_values = time_var.values

        if isinstance(time_values[0], cftime.DatetimeNoLeap):
            # convert to numeric days since 0001-01-01
            numeric_time = date2num(time_values, units="days since 0001-01-01", calendar="noleap")
            ds = ds.assign_coords({time_name: numeric_time})
        elif not np.issubdtype(time_values.dtype, np.number):
            # fallback to simple index if not numeric
            ds = ds.assign_coords({time_name: np.arange(len(time_values))})
    return ds

def open_xarray(path, decode_times=False, lat_ascending=False):
    ds = xr.open_dataset(path, decode_times=decode_times)
    ds = ds.sortby("lat", ascending=lat_ascending)
    return ds

# def aurora_stats_update(var_2d_dict, var_3d_dict, levels):
#     for v in var_2d_dict:
#         locations[v] = var_2d_dict[v]['mean']
#         scales[v] = var_2d_dict[v]['std']
#     for v in var_3d_dict:
#         for i, l in enumerate(levels):
#             locations[f'{v}_{l}'] = var_3d_dict[v]['mean'][i]
#             scales[f'{v}_{l}'] = var_3d_dict[v]['std'][i]
#     locations['sea_mask'] = 0.0
#     scales['sea_mask'] = 1.0
#     return

EPS = 1e-6  # to avoid zero std

# ----------------------------- single-file dataset -----------------------------

class XarrayNextStep(Dataset):
    """
    Each __getitem__ returns a pair of dicts (inp, tgt).
    dict has four keys: var_2ds, var_3ds, static_vars, metadata.
      var_2ds: dict of 2d variables (name -> tensor) shape (1,T,H,W)
      var_3ds: dict of 3d variables (name -> tensor) shape (1,T,L,H,W)
    """
    def __init__(
        self,
        ds: xr.Dataset,
        cfg: "XarrayConfig",
        external_stats_2d: Dict[str, Dict[str, float]],
        external_stats_3d: Dict[str, Dict[str, np.ndarray]],
        *,
        normalise_inputs: bool = True,
        normalise_targets: bool = False,
        static_cache: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
        file_key: Optional[str] = None,      # used to index static_cache
        compute_missing_stats: bool = True,  # compute stats for vars missing in external dicts
    ):
        self.ds = ds
        self.cfg = cfg
        #TODO: we haven't fill value to the land mask
        self.normalise_inputs = normalise_inputs
        self.normalise_targets = normalise_targets

        if external_stats_2d is None or external_stats_3d is None:
            raise ValueError("external_stats_2d and external_stats_3d are required (can be empty dicts).")
        self.stats_2d: Dict[str, Dict[str, float]] = dict(external_stats_2d)  # shallow copy
        self.stats_3d: Dict[str, Dict[str, np.ndarray]] = dict(external_stats_3d)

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
                f"[XarrayNextStep] Missing variables — "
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
            levels_all = list(np.asarray(ds[self.level_name]))
            if cfg.select_levels is None:
                # keep all levels as python ints
                self.levels = tuple(int(x) for x in levels_all)
                self.level_isel = slice(None)
            else:
                idxs = [int(levels_all.index(l)) for l in cfg.select_levels]
                self.levels = tuple(int(l) for l in cfg.select_levels)
                self.level_isel = idxs
        else:
            self.levels = tuple()
            self.level_isel = slice(None)

        # --- cache coords and static vars once
        self.static_vars_np: Dict[str, np.ndarray] = {}
        self.lat_np = None
        self.lon_np = None

        if static_cache is not None and file_key is not None and file_key in static_cache:
            cached = static_cache[file_key]
            self.lat_np = cached["lat"]
            self.lon_np = cached["lon"]
            self.static_vars_np["sea_mask"] = cached["sea_mask"]
        else:
            # small coords -> safe to compute once
            self.lat_np = _to_f32_numpy(ds[self.lat_name])
            self.lon_np = _to_f32_numpy(ds[self.lon_name])
            if "tos" in ds:
                # take first-time slice to build finite mask
                tos0 = ds["tos"].isel({self.time_name: 0}).data
                sea_mask = np.isfinite(np.asarray(tos0))
                self.static_vars_np["sea_mask"] = sea_mask.astype(np.float32)
            else:
                raise KeyError("[XarrayNextStep] 'tos' not found, cannot build sea_mask.")

        # --- stats (compute only for missing vars)
        if compute_missing_stats:
            missing_2d = [v for v in self.var_2d_names if v not in self.stats_2d]
            missing_3d = [v for v in self.var_3d_names if v not in self.stats_3d]
            if missing_2d or missing_3d:
                self._compute_stats_from_xarray(missing_2d, missing_3d)


        # aurora_stats_update(self.stats_2d, self.stats_3d, self.levels)

    # ---------- stats computation ----------
    def _compute_stats_from_xarray(self, vars2d: List[str], vars3d: List[str]):
        # 2D vars: mean/std over (time, lat, lon)
        for v in vars2d:
            da2 = self.ds[v]
            mean = float(da2.mean(dim=(self.time_name, self.lat_name, self.lon_name), skipna=True).compute().item())
            std  = float(da2.std (dim=(self.time_name, self.lat_name, self.lon_name), skipna=True).compute().item())
            std = max(std, EPS)
            self.stats_2d[v] = {"mean": mean, "std": std}

        # 3D vars: per-level mean/std over (time, lat, lon)
        for v in vars3d:
            da3 = self.ds[v]
            if self.level_name is not None and self.level_isel != slice(None):
                da3 = da3.isel({self.level_name: self.level_isel})
            mean_da = da3.mean(dim=(self.time_name, self.lat_name, self.lon_name), skipna=True).compute()
            std_da  = da3.std (dim=(self.time_name, self.lat_name, self.lon_name), skipna=True).compute()
            mean = np.asarray(mean_da, dtype=np.float32).reshape(-1)
            std  = np.asarray(std_da, dtype=np.float32).reshape(-1)
            std  = np.maximum(std, EPS)
            self.stats_3d[v] = {"mean": mean, "std": std}

    # ---------- slicing ----------
    def __len__(self):
        return self.end - self.start + 1

    def _slice_2d_np(self, name: str, t_idx: List[int]) -> np.ndarray:
        da = self.ds[name].isel({self.time_name: t_idx}).transpose(self.time_name, self.lat_name, self.lon_name)
        return _to_f32_numpy(da.data)  # (T,H,W)

    def _slice_3d_np(self, name: str, t_idx: List[int]) -> np.ndarray:
        da = self.ds[name].isel({self.time_name: t_idx})
        if self.level_name is not None and self.level_isel != slice(None):
            da = da.isel({self.level_name: self.level_isel})
        order = (self.time_name, self.level_name, self.lat_name, self.lon_name) if self.level_name else (self.time_name, self.lat_name, self.lon_name)
        da = da.transpose(*order)
        arr = _to_f32_numpy(da.data)
        if self.level_name is None:
            arr = arr[:, None, ...]  # (T,1,H,W)
        return arr  # (T,L,H,W)

    @staticmethod
    def _fill_and_norm_2d(x: torch.Tensor, mean: float, std: float) -> torch.Tensor:
        m = torch.as_tensor(mean, dtype=x.dtype, device=x.device).view(1, 1, 1, 1)
        s = torch.as_tensor(std,  dtype=x.dtype, device=x.device).view(1, 1, 1, 1)
        x = torch.where(torch.isfinite(x), x, m)  # fill NaNs with mean
        return (x - m) / s

    @staticmethod
    def _fill_and_norm_3d(x: torch.Tensor, meanL: np.ndarray, stdL: np.ndarray) -> torch.Tensor:
        m = torch.from_numpy(meanL).to(x.dtype).to(x.device).view(1, 1, -1, 1, 1)
        s = torch.from_numpy(stdL ).to(x.dtype).to(x.device).view(1, 1, -1, 1, 1)
        x = torch.where(torch.isfinite(x), x, m)
        return (x - m) / s

    def __getitem__(self, i):
        center = i + self.start
        t_in   = list(range(center - (self.cfg.history - 1), center + 1, self.cfg.step))
        t_tgt  = center + self.cfg.horizon

        # slice arrays (dask computes only these chunks)
        var_2d_in  = {k: torch.from_numpy(self._slice_2d_np(k, t_in)).unsqueeze(0)    for k in self.var_2d_names}
        var_3d_in  = {k: torch.from_numpy(self._slice_3d_np(k, t_in)).unsqueeze(0)    for k in self.var_3d_names}
        var_2d_tgt = {k: torch.from_numpy(self._slice_2d_np(k, [t_tgt])).unsqueeze(0) for k in self.var_2d_names}
        var_3d_tgt = {k: torch.from_numpy(self._slice_3d_np(k, [t_tgt])).unsqueeze(0) for k in self.var_3d_names}
        static_in  = {k: torch.from_numpy(v) for k, v in self.static_vars_np.items()}
        #TODO: add 3d static vars if needed

        # ---- fill + normalise ----
        if self.normalise_inputs:
            for k, x in var_2d_in.items():
                stats = self.stats_2d[k]
                var_2d_in[k] = self._fill_and_norm_2d(x, stats["mean"], stats["std"])
            for k, x in var_3d_in.items():
                stats = self.stats_3d[k]
                var_3d_in[k] = self._fill_and_norm_3d(x, stats["mean"], stats["std"])

        if self.normalise_targets:
            for k, x in var_2d_tgt.items():
                stats = self.stats_2d[k]
                var_2d_tgt[k] = self._fill_and_norm_2d(x, stats["mean"], stats["std"])
            for k, x in var_3d_tgt.items():
                stats = self.stats_3d[k]
                var_3d_tgt[k] = self._fill_and_norm_3d(x, stats["mean"], stats["std"])
        else:
            # still fill NaNs to keep loss finite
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

# ----------------------------- multi-file dataset -----------------------------

class MultiXarrayNextStep(Dataset):
    """
    Randomly sample (inp, tgt) pairs from multiple xarray simulation files.
    All files are opened once (lazily, dask-chunked) and kept open.
    """
    def __init__(
        self,
        file_paths: List[str],
        cfg: "XarrayConfig",
        external_stats_2d: dict,
        external_stats_3d: dict,
        *,
        normalise_inputs: bool = True,
        normalise_targets: bool = False,
        use_zarr_if_available: bool = False,  # if you converted to Zarr, set True and pass .zarr paths
    ):
        super().__init__()
        self.cfg = cfg
        self.file_paths = file_paths
        self.n_files = len(file_paths)
        self.normalise_inputs = normalise_inputs
        self.normalise_targets = normalise_targets

        if external_stats_2d is None or external_stats_3d is None:
            raise ValueError("external_stats_2d and external_stats_3d are required (can be empty dicts).")

        # cache for static per-file arrays
        self._static_cache: Dict[str, Dict[str, np.ndarray]] = {}

        # open datasets lazily with chunking & build per-file single-dataset wrappers
        self.single_datasets: List[XarrayNextStep] = []
        self._open_handles: List[xr.Dataset] = []

        for path in file_paths:
            if use_zarr_if_available and (path.endswith(".zarr") or os.path.isdir(path) and path.endswith(".zarr")):
                ds = xr.open_zarr(path, consolidated=True)
            else:
                # open lazily; chunk later when we know dims
                ds = open_xarray(path, decode_times=False, lat_ascending=False)
            # infer dims to build chunk map, then re-chunk view
            time_name = _find_dim(ds, cfg.time_dim_candidates)
            lat_name  = _find_dim(ds, cfg.lat_dim_candidates)
            lon_name  = _find_dim(ds, cfg.lon_dim_candidates)
            level_name = None
            for cand in cfg.level_dim_candidates:
                if cand in ds.dims or cand in ds.coords:
                    level_name = cand
                    break
            
            ds = _dataset_chunks(cfg, ds, time_name, lat_name, lon_name, level_name)
            # ds = ds.chunk(chunks)

            # construct (and cache static fields once inside)
            file_key = path
            single_ds = XarrayNextStep(
                ds=ds,
                cfg=self.cfg,
                external_stats_2d=external_stats_2d,
                external_stats_3d=external_stats_3d,
                normalise_inputs=self.normalise_inputs,
                normalise_targets=self.normalise_targets,
                static_cache=self._static_cache,
                file_key=file_key,
                compute_missing_stats=True,  # compute only for missing variables
            )

            # store back cached statics for reuse by any future wrapper
            self._static_cache[file_key] = dict(
                lat=single_ds.lat_np,
                lon=single_ds.lon_np,
                sea_mask=single_ds.static_vars_np["sea_mask"],
            )

            self.single_datasets.append(single_ds)
            self._open_handles.append(ds)

        # nominal length (samples per epoch)
        self.samples_per_epoch = getattr(cfg, "samples_per_epoch", None) or 700

    def __len__(self):
        return self.samples_per_epoch

    def __getitem__(self, idx):
        # random file and time index
        ds_single = random.choice(self.single_datasets)
        center_idx = random.randint(0, len(ds_single) - 1)
        # start is the end of the history window
        # end is the start of the horizon window
        return ds_single[center_idx]

    def __del__(self):
        try:
            for ds in self._open_handles:
                # xarray will close netcdf resources; safe for dask/zarr too
                ds.close()
        except Exception:
            pass

def main():
    cfg = XarrayConfig()
    data_path = '/pscratch/sd/g/gzhao27/OFM/data/combined_omip2_Omon_gr_v20190802_006201-012212.nc'

    # Open lazily with chunking for a single-file dataset
    ds = xr.open_dataset(data_path, decode_times=False)
    # Derive chunks and re-chunk
    time_name = _find_dim(ds, cfg.time_dim_candidates)
    lat_name  = _find_dim(ds, cfg.lat_dim_candidates)
    lon_name  = _find_dim(ds, cfg.lon_dim_candidates)
    level_name = None
    for cand in cfg.level_dim_candidates:
        if cand in ds.dims or cand in ds.coords:
            level_name = cand
            break
    ds = ds.chunk(_dataset_chunks(cfg, ds, time_name, lat_name, lon_name, level_name))

    xarraydata = XarrayNextStep(
        ds, cfg,
        external_stats_2d={}, external_stats_3d={},
        normalise_inputs=True, normalise_targets=False,
    )
    print(f"Dataset length (single file): {len(xarraydata)}")

    # DataLoader: overlap CPU I/O and GPU with multiple workers and prefetch
    loader = DataLoader(
        xarraydata,
        batch_size=1,              # each sample already packs the time/history
        shuffle=True,
        num_workers=4,             # tune for your node
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True,
    )

    # Example multi-file usage
    multi_paths = [data_path]  # extend with more files
    multi_ds = MultiXarrayNextStep(
        multi_paths, cfg,
        external_stats_2d={}, external_stats_3d={},
        normalise_inputs=True, normalise_targets=False,
        use_zarr_if_available=False,
    )
    print(f"Dataset length (multi-file epoch): {len(multi_ds)}")

    # iterate a couple batches to exercise the pipeline
    for i, (inp, tgt) in enumerate(loader):
        if i >= 2:
            break
        print("Batch", i, "ok")

if __name__ == "__main__":
    main()
