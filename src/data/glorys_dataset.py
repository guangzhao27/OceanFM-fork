"""
GlorysFileSequenceDataset: Dataset for GLORYS12 daily NetCDF files.

Each GLORYS file contains exactly one time record.  This dataset windows
across a sorted list of files so that consecutive samples share file handles
via a small LRU cache.

Window layout (default history=2, horizon=1):
  Input files : file_list[i], file_list[i+1]          -> (1, 2, H, W) / (1, 2, L, H, W)
  Target file : file_list[i+2]                         -> (1, 1, H, W) / (1, 1, L, H, W)

Output dict format is identical to XarrayNextStep.__getitem__, so the
existing collate_xarray_aurora function in loaders.py works without changes.

Time conversion:
  GLORYS stores time as float 'hours since 1950-01-01'.
  The pipeline's collate_xarray_aurora expects 'days since 1958-01-01'.
  Conversion: days_since_1958 = hours_val / 24.0 - 2922.0
  (2922 = days from 1950-01-01 to 1958-01-01)

Spatial coarsening:
  GLORYS grid is 4320 x 2041 (1/12 degree).  spatial_coarsen_factor=12
  gives approximately 360 x 170 (1 degree).  Lat is trimmed to a multiple
  of the factor before block-averaging, so no partial blocks appear.
  nanmean is used so coastal coarsened cells get a real value when at
  least one sub-cell is ocean.
"""

from __future__ import annotations

import glob
import warnings
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import xarray as xr
from torch.utils.data import Dataset

from src.data.dataset import (
    _find_dim,
    _partition_vars,
    _to_f32_numpy,
    load_external_stats_from_summary,
)

# Small epsilon used to guard against zero std during normalisation
EPS: float = 1e-8

# Days between 1950-01-01 (GLORYS time epoch) and 1958-01-01 (pipeline epoch)
_GLORYS_TIME_OFFSET_DAYS: float = 2922.0


def get_glorys_file_list(glorys_root: str) -> List[str]:
    """
    Glob all daily GLORYS .nc files from YYYY/MM/ subdirectories,
    returned in sorted (chronological) order.
    """
    root = glorys_root.rstrip("/")
    files = sorted(glob.glob(root + "/*/*/*nc"))
    if not files:
        # Fallback: try one directory level shallower
        files = sorted(glob.glob(root + "/*/*.nc"))
    return files


class GlorysFileSequenceDataset(Dataset):
    """
    Dataset for GLORYS12 reanalysis (one .nc file per day).

    Args:
        file_list: Sorted list of daily .nc file paths.
        cfg: OmegaConf DictConfig (or any object) with fields:
             var_2d_names, var_3d_names, static_names,
             lat_dim_candidates, lon_dim_candidates,
             level_dim_candidates, time_dim_candidates,
             history, horizon.
        external_stats_path: Path to glorys_dummy_stats.nc.
        ocean_mask_2d_path: Path to glorys_dummy_2d_mask.nc.
        ocean_mask_3d_path: Path to glorys_dummy_3d_mask.nc.
        spatial_coarsen_factor: Integer block-averaging factor for lat/lon.
            Use 12 to go from 1/12-degree GLORYS to ~1-degree.
        normalise_inputs: Apply z-score normalisation to input tensors.
        normalise_targets: Apply z-score normalisation to target tensors.
        cache_size: Max number of open xr.Dataset handles to keep.
            Defaults to history + horizon + 2 for sliding-window efficiency.
    """

    # --- Class-level singletons (distinct from XarrayNextStep._shared_*) ---
    _glorys_shared_stats_2d: Optional[Dict] = None
    _glorys_shared_stats_3d: Optional[Dict] = None
    _glorys_shared_mask_2d: Optional[torch.Tensor] = None
    _glorys_shared_mask_3d: Optional[torch.Tensor] = None

    def __init__(
        self,
        file_list: List[str],
        cfg,
        external_stats_path: str,
        ocean_mask_2d_path: str,
        ocean_mask_3d_path: str,
        spatial_coarsen_factor: int = 1,
        normalise_inputs: bool = True,
        normalise_targets: bool = True,
        cache_size: Optional[int] = None,
    ) -> None:
        super().__init__()

        self.file_list: List[str] = sorted(file_list)
        self.cfg = cfg
        self.history: int = int(cfg.history)
        self.horizon: int = int(cfg.horizon)
        self.spatial_coarsen_factor: int = int(spatial_coarsen_factor)
        self.normalise_inputs: bool = normalise_inputs
        self.normalise_targets: bool = normalise_targets

        if len(self.file_list) == 0:
            raise ValueError("file_list must not be empty.")

        min_files = self.history + self.horizon
        if len(self.file_list) < min_files:
            raise ValueError(
                f"Need at least {min_files} files for history={self.history}, "
                f"horizon={self.horizon}; got {len(self.file_list)}."
            )

        # LRU cache for open xr.Dataset handles
        if cache_size is None:
            cache_size = self.history + self.horizon + 2
        self._cache_size: int = max(cache_size, min_files + 1)
        self._file_cache: OrderedDict[str, xr.Dataset] = OrderedDict()

        # --- Load stats singleton (shared across all instances) ---
        if (
            GlorysFileSequenceDataset._glorys_shared_stats_2d is None
            or GlorysFileSequenceDataset._glorys_shared_stats_3d is None
        ):
            summary_ds = xr.open_dataset(external_stats_path)
            stats_2d, stats_3d = load_external_stats_from_summary(cfg, summary_ds)
            summary_ds.close()
            GlorysFileSequenceDataset._glorys_shared_stats_2d = stats_2d
            GlorysFileSequenceDataset._glorys_shared_stats_3d = stats_3d
        self.stats_2d = GlorysFileSequenceDataset._glorys_shared_stats_2d
        self.stats_3d = GlorysFileSequenceDataset._glorys_shared_stats_3d

        # --- Load mask singleton ---
        self._load_masks(
            ocean_mask_2d_path,
            ocean_mask_3d_path if cfg.var_3d_names else None,
        )

        # --- Probe first file for dimension names and grid metadata ---
        ds0 = self._open_file(self.file_list[0])
        self._lat_name: str = _find_dim(ds0, cfg.lat_dim_candidates)
        self._lon_name: str = _find_dim(ds0, cfg.lon_dim_candidates)
        self._time_name: str = _find_dim(ds0, cfg.time_dim_candidates)
        if cfg.var_3d_names:
            self._depth_name: Optional[str] = _find_dim(ds0, cfg.level_dim_candidates)
        else:
            self._depth_name = None

        # Warn about variables missing from the actual files
        present_2d, missing_2d = _partition_vars(ds0, cfg.var_2d_names)
        present_3d, missing_3d = _partition_vars(ds0, cfg.var_3d_names)
        if missing_2d:
            print(f"[GlorysDataset] WARNING: 2D vars absent from data: {missing_2d}")
        if missing_3d:
            print(f"[GlorysDataset] WARNING: 3D vars absent from data: {missing_3d}")
        self.var_2d_names: Tuple[str, ...] = present_2d
        self.var_3d_names: Tuple[str, ...] = present_3d

        # Depth level values (tuple of floats) used as Aurora atmos_levels
        if self._depth_name is not None:
            self.levels: Tuple[float, ...] = tuple(
                float(v) for v in ds0[self._depth_name].values
            )
        else:
            self.levels = ()

        # Coarsened coordinate arrays (computed once)
        # Note: _lon_roll and _lat_flip must be initialised before _coarsened_coords is called
        self._lon_roll: int = 0
        self._lat_flip: bool = False
        self.lat_np: np.ndarray
        self.lon_np: np.ndarray
        self.lat_np, self.lon_np = self._coarsened_coords(ds0)

        # Assign masks and apply the same lon roll and lat flip used for data arrays
        # so that mask spatial ordering matches the data convention.
        raw_mask_2d = GlorysFileSequenceDataset._glorys_shared_mask_2d  # (H, W)
        self.ocean_mask_2d = torch.roll(raw_mask_2d, self._lon_roll, dims=-1) if self._lon_roll != 0 else raw_mask_2d
        if self._lat_flip:
            self.ocean_mask_2d = torch.flip(self.ocean_mask_2d, dims=[0])

        if cfg.var_3d_names:
            raw_mask_3d = GlorysFileSequenceDataset._glorys_shared_mask_3d  # (L, H, W)
            self.ocean_mask_3d = torch.roll(raw_mask_3d, self._lon_roll, dims=-1) if self._lon_roll != 0 else raw_mask_3d
            if self._lat_flip:
                self.ocean_mask_3d = torch.flip(self.ocean_mask_3d, dims=[1])
        else:
            self.ocean_mask_3d = None

        # Static variables: ocean_mask_2d as float32 (H, W)
        self.static_vars_np: Dict[str, np.ndarray] = {
            "ocean_mask_2d": self.ocean_mask_2d.numpy().astype(np.float32)
        }

    # ------------------------------------------------------------------
    # Class-level helpers
    # ------------------------------------------------------------------

    @classmethod
    def _load_masks(cls, mask_2d_path: str, mask_3d_path: Optional[str]) -> None:
        """Load 2D and (optionally) 3D masks into class-level singletons."""
        if cls._glorys_shared_mask_2d is None:
            ds = xr.open_dataset(mask_2d_path)
            var = next(iter(ds.data_vars))
            cls._glorys_shared_mask_2d = torch.from_numpy(
                ds[var].values.astype(bool)
            )
            ds.close()
        if mask_3d_path is not None and cls._glorys_shared_mask_3d is None:
            ds = xr.open_dataset(mask_3d_path)
            var = next(iter(ds.data_vars))
            cls._glorys_shared_mask_3d = torch.from_numpy(
                ds[var].values.astype(bool)
            )
            ds.close()

    # ------------------------------------------------------------------
    # File-handle cache
    # ------------------------------------------------------------------

    def _open_file(self, path: str) -> xr.Dataset:
        """
        Return a cached xr.Dataset for *path*, opening it if necessary.
        Uses OrderedDict as an LRU cache: most-recently-used entries stay,
        least-recently-used are evicted when the cache is full.

        Files are opened with mask_and_scale=True so int16 data is
        automatically unpacked and _FillValue cells become NaN.
        """
        if path in self._file_cache:
            self._file_cache.move_to_end(path)
            return self._file_cache[path]

        # Evict least-recently-used entry when at capacity
        if len(self._file_cache) >= self._cache_size:
            _, evicted = self._file_cache.popitem(last=False)
            try:
                evicted.close()
            except Exception:
                pass

        ds = xr.open_dataset(path, mask_and_scale=True, decode_times=False)
        self._file_cache[path] = ds
        return ds

    # ------------------------------------------------------------------
    # Spatial coarsening helpers (pure numpy, no dask overhead)
    # ------------------------------------------------------------------

    def _coarsened_coords(
        self, ds: xr.Dataset
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return coarsened lat/lon coordinate arrays as float32.

        GLORYS longitude is in [-180, 180).  Aurora's Metadata requires [0, 360).
        We detect this and:
          1. Find the roll shift: number of positions to move so that 0° comes first.
          2. Store it as self._lon_roll so _coarsen_2d/_coarsen_3d can apply the
             same reordering to data arrays.
          3. Convert negative longitudes to [180, 360) by adding 360.
        """
        lat = ds[self._lat_name].values.astype(np.float32)
        lon = ds[self._lon_name].values.astype(np.float32)
        f = self.spatial_coarsen_factor
        if f > 1:
            lat_trim = (len(lat) // f) * f
            lon_trim = (len(lon) // f) * f
            lat = lat[:lat_trim].reshape(-1, f).mean(axis=1).astype(np.float32)
            lon = lon[:lon_trim].reshape(-1, f).mean(axis=1).astype(np.float32)

        # Ensure latitude is strictly decreasing (north → south) as required by Aurora
        if len(lat) > 1 and lat[0] < lat[-1]:
            lat = lat[::-1].copy()
            self._lat_flip = True

        # Convert [-180, 180) → [0, 360) if needed
        if (lon < 0).any():
            # Number of cells with lon < 0 (these are the "left" half of the globe)
            n_neg = int((lon < 0).sum())
            # Rolling left by n_neg brings the 0°→180° segment to the front,
            # followed by the -180°→0° segment (which becomes 180°→360° after +360)
            self._lon_roll = -n_neg
            lon = np.roll(lon, -n_neg)
            lon = np.where(lon < 0, lon + 360.0, lon).astype(np.float32)

        return lat, lon

    def _coarsen_2d(self, arr: np.ndarray) -> np.ndarray:
        """
        Block-average (lat, lon) by *spatial_coarsen_factor* using nanmean.
        Coastal cells (partial ocean within a block) get a valid mean.
        Applies lon roll to convert [-180, 180) → [0, 360) ordering.
        Returns float32 array of shape (H_c, W_c).
        """
        f = self.spatial_coarsen_factor
        if f == 1:
            result = arr
        else:
            lat_s, lon_s = arr.shape
            lt = (lat_s // f) * f
            lnt = (lon_s // f) * f
            a = arr[:lt, :lnt].reshape(lt // f, f, lnt // f, f)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                result = np.nanmean(a, axis=(1, 3)).astype(np.float32)
        if self._lat_flip:
            result = result[::-1]
        if self._lon_roll != 0:
            result = np.roll(result, self._lon_roll, axis=-1)
        return result

    def _coarsen_3d(self, arr: np.ndarray) -> np.ndarray:
        """
        Block-average (depth, lat, lon) by *spatial_coarsen_factor* using nanmean.
        Applies lat flip and lon roll to match the coordinate convention.
        Returns float32 array of shape (L, H_c, W_c).
        """
        f = self.spatial_coarsen_factor
        if f == 1:
            result = arr
        else:
            L, lat_s, lon_s = arr.shape
            lt = (lat_s // f) * f
            lnt = (lon_s // f) * f
            a = arr[:, :lt, :lnt].reshape(L, lt // f, f, lnt // f, f)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                result = np.nanmean(a, axis=(2, 4)).astype(np.float32)
        if self._lat_flip:
            result = result[:, ::-1]
        if self._lon_roll != 0:
            result = np.roll(result, self._lon_roll, axis=-1)
        return result

    # ------------------------------------------------------------------
    # Per-file variable slicing
    # ------------------------------------------------------------------

    def _slice_2d(self, path: str, var_name: str) -> np.ndarray:
        """
        Read one 2D variable from *path*, coarsen, return (1, H_c, W_c) float32.
        Land cells are NaN (from mask_and_scale decode).
        """
        ds = self._open_file(path)
        da = ds[var_name].isel({self._time_name: 0})
        da = da.transpose(self._lat_name, self._lon_name)
        arr = _to_f32_numpy(da.values)   # (lat, lon)
        arr = self._coarsen_2d(arr)      # (H_c, W_c)
        return arr[np.newaxis]           # (1, H_c, W_c)

    def _slice_3d(self, path: str, var_name: str) -> np.ndarray:
        """
        Read one 3D variable from *path*, coarsen, return (1, L, H_c, W_c) float32.
        """
        ds = self._open_file(path)
        da = ds[var_name].isel({self._time_name: 0})
        da = da.transpose(self._depth_name, self._lat_name, self._lon_name)
        arr = _to_f32_numpy(da.values)   # (L, lat, lon)
        arr = self._coarsen_3d(arr)      # (L, H_c, W_c)
        return arr[np.newaxis]           # (1, L, H_c, W_c)

    # ------------------------------------------------------------------
    # Stack across time frames and apply masks
    # ------------------------------------------------------------------

    def _stack_and_mask_2d(
        self, paths: List[str], var_name: str
    ) -> torch.Tensor:
        """
        Stack T per-file slices along dim=1 and apply 2D ocean mask.
        Returns (1, T, H, W) float32 tensor; land cells = NaN.
        """
        slices = [self._slice_2d(p, var_name) for p in paths]  # each (1, H, W)
        arr = np.stack(slices, axis=1)                          # (1, T, H, W)
        t = torch.from_numpy(arr)
        mask = self.ocean_mask_2d.unsqueeze(0).unsqueeze(0).expand_as(t)
        return t.masked_fill(~mask, float("nan"))

    def _stack_and_mask_3d(
        self, paths: List[str], var_name: str
    ) -> torch.Tensor:
        """
        Stack T per-file slices along dim=1 and apply 3D ocean mask.
        Returns (1, T, L, H, W) float32 tensor; land cells = NaN.
        """
        slices = [self._slice_3d(p, var_name) for p in paths]  # each (1, L, H, W)
        arr = np.stack(slices, axis=1)                          # (1, T, L, H, W)
        t = torch.from_numpy(arr)
        mask = self.ocean_mask_3d.unsqueeze(0).unsqueeze(0).expand_as(t)
        return t.masked_fill(~mask, float("nan"))

    # ------------------------------------------------------------------
    # Normalisation
    # ------------------------------------------------------------------

    @staticmethod
    def _fill_and_norm_2d(
        x: torch.Tensor, mean: float, std: float
    ) -> torch.Tensor:
        """Z-score normalise; fill NaN land cells with mean (→ 0.0 after norm)."""
        m = torch.as_tensor(mean, dtype=x.dtype).view(1, 1, 1, 1)
        s = torch.as_tensor(max(float(std), EPS), dtype=x.dtype).view(1, 1, 1, 1)
        x = torch.where(torch.isfinite(x), x, m)
        return (x - m) / s

    @staticmethod
    def _fill_and_norm_3d(
        x: torch.Tensor, mean_l: np.ndarray, std_l: np.ndarray
    ) -> torch.Tensor:
        """Per-level Z-score normalise; fill NaN land cells with level mean."""
        m = torch.from_numpy(mean_l).to(x.dtype).view(1, 1, -1, 1, 1)
        s = torch.from_numpy(np.maximum(std_l, EPS)).to(x.dtype).view(1, 1, -1, 1, 1)
        x = torch.where(torch.isfinite(x), x, m)
        return (x - m) / s

    # ------------------------------------------------------------------
    # Time metadata
    # ------------------------------------------------------------------

    def _time_to_days_since_1958(self, path: str) -> float:
        """
        Read the time coordinate from *path* and convert to days since 1958-01-01.

        GLORYS stores time as float32/float64 'hours since 1950-01-01'.
        The pipeline collate function (collate_xarray_aurora) interprets
        metadata["time"][0] as days since 1958-01-01.
        """
        ds = self._open_file(path)
        hours_val = float(np.asarray(ds[self._time_name].values).flat[0])
        return hours_val / 24.0 - _GLORYS_TIME_OFFSET_DAYS

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        """Number of valid (inp, tgt) windows in the file list."""
        return len(self.file_list) - self.history - self.horizon + 1

    def __getitem__(self, i: int) -> Tuple[dict, dict]:
        """
        Return (inp, tgt) dicts for window index *i*.

        Input  files: file_list[i : i+history]
        Target file:  file_list[i + history + horizon - 1]
        """
        inp_paths = [self.file_list[i + t] for t in range(self.history)]
        tgt_paths = [self.file_list[i + self.history + self.horizon - 1]]

        # Accumulate 2D and 3D tensors for input and target
        var_2d_in  = {k: self._stack_and_mask_2d(inp_paths, k) for k in self.var_2d_names}
        var_2d_tgt = {k: self._stack_and_mask_2d(tgt_paths, k) for k in self.var_2d_names}
        var_3d_in  = {k: self._stack_and_mask_3d(inp_paths, k) for k in self.var_3d_names}
        var_3d_tgt = {k: self._stack_and_mask_3d(tgt_paths, k) for k in self.var_3d_names}

        # Normalise
        if self.normalise_inputs:
            for k in list(var_2d_in):
                var_2d_in[k] = self._fill_and_norm_2d(
                    var_2d_in[k], self.stats_2d[k]["mean"], self.stats_2d[k]["std"]
                )
            for k in list(var_3d_in):
                var_3d_in[k] = self._fill_and_norm_3d(
                    var_3d_in[k],
                    self.stats_3d[k]["mean"],
                    self.stats_3d[k]["std"],
                )

        if self.normalise_targets:
            for k in list(var_2d_tgt):
                var_2d_tgt[k] = self._fill_and_norm_2d(
                    var_2d_tgt[k], self.stats_2d[k]["mean"], self.stats_2d[k]["std"]
                )
            for k in list(var_3d_tgt):
                var_3d_tgt[k] = self._fill_and_norm_3d(
                    var_3d_tgt[k],
                    self.stats_3d[k]["mean"],
                    self.stats_3d[k]["std"],
                )

        # Time metadata: last input frame time; target frame time
        time_inp = self._time_to_days_since_1958(inp_paths[-1])
        time_tgt = self._time_to_days_since_1958(tgt_paths[-1])

        lat = torch.from_numpy(self.lat_np)
        lon = torch.from_numpy(self.lon_np)
        static_vars = {k: torch.from_numpy(v) for k, v in self.static_vars_np.items()}

        meta_in = dict(lat=lat, lon=lon, time=(time_inp,), levels=self.levels)
        meta_tg = dict(lat=lat, lon=lon, time=(time_tgt,), levels=self.levels)

        inp = dict(
            var_2ds=var_2d_in,
            var_3ds=var_3d_in,
            static_vars=static_vars,
            metadata=meta_in,
        )
        tgt = dict(
            var_2ds=var_2d_tgt,
            var_3ds=var_3d_tgt,
            static_vars=static_vars,
            metadata=meta_tg,
        )
        return inp, tgt

    def __del__(self) -> None:
        """Close all cached file handles on garbage collection."""
        for ds in getattr(self, "_file_cache", {}).values():
            try:
                ds.close()
            except Exception:
                pass
