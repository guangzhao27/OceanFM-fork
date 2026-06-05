"""
Era5GlorysZarrDataset: Dataset for merged ERA5 + GLORYS12 yearly zarr files.

Each zarr file covers one calendar year of daily data (365 or 366 time steps).
The dataset builds a flat index of valid (inp, tgt) windows across all zarr
files; windows that would cross a year boundary are excluded.

Variable layout in each zarr:
  2D (time, lat, lon)       : GLORYS surface vars + all ERA5 vars
  3D (time, depth, lat, lon): GLORYS volumetric vars (thetao, so, uo, vo)

Coordinate conventions after loading:
  lat : ascending [-80, 90]  → flipped to descending for Aurora
  lon : [-180, 180)          → rolled + shifted to [0, 360) for Aurora
  time: numpy datetime64     → converted to days since 1958-01-01

Output dict format mirrors GlorysFileSequenceDataset.__getitem__ so the
existing collate_xarray_aurora function works without changes.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import xarray as xr
from torch.utils.data import Dataset

from src.data.dataset import (
    _find_dim,
    _partition_vars,
    _to_f32_numpy,
    load_external_stats_from_summary,
)

EPS: float = 1e-8
_EPOCH = pd.Timestamp("1958-01-01")


class Era5GlorysZarrDataset(Dataset):
    """
    Dataset for ERA5+GLORYS12 merged yearly zarr files.

    Args:
        zarr_paths: Sorted list of zarr directory paths (one per year).
        cfg: OmegaConf DictConfig with fields:
             var_2d_names, var_3d_names, static_names,
             lat_dim_candidates, lon_dim_candidates,
             level_dim_candidates, time_dim_candidates,
             history, horizon.
        external_stats_path: Path to stats NetCDF produced by
            build_era5_glorys_stats.py.
        ocean_mask_2d_path: 2D land/ocean mask NetCDF.
        ocean_mask_3d_path: 3D land/ocean mask NetCDF.
        normalise_inputs: Apply z-score normalisation to input tensors.
        normalise_targets: Apply z-score normalisation to target tensors.
    """

    # Class-level singletons so stats and masks are loaded once per process
    _shared_stats_2d: Optional[Dict] = None
    _shared_stats_3d: Optional[Dict] = None
    _shared_mask_2d: Optional[torch.Tensor] = None
    _shared_mask_3d: Optional[torch.Tensor] = None

    def __init__(
        self,
        zarr_paths: List[str],
        cfg,
        external_stats_path: str,
        ocean_mask_2d_path: str,
        ocean_mask_3d_path: str,
        normalise_inputs: bool = True,
        normalise_targets: bool = True,
    ) -> None:
        super().__init__()

        self.zarr_paths: List[str] = list(zarr_paths)
        self.cfg = cfg
        self.history: int = int(cfg.history)
        self.horizon: int = int(cfg.horizon)
        self.normalise_inputs  = normalise_inputs
        self.normalise_targets = normalise_targets

        if not self.zarr_paths:
            raise ValueError("zarr_paths must not be empty.")

        # --- Load stats (class-level singleton) ---
        if Era5GlorysZarrDataset._shared_stats_2d is None:
            summary_ds = xr.open_dataset(external_stats_path)
            stats_2d, stats_3d = load_external_stats_from_summary(cfg, summary_ds)
            summary_ds.close()
            Era5GlorysZarrDataset._shared_stats_2d = stats_2d
            Era5GlorysZarrDataset._shared_stats_3d = stats_3d
        self.stats_2d = Era5GlorysZarrDataset._shared_stats_2d
        self.stats_3d = Era5GlorysZarrDataset._shared_stats_3d

        # --- Load masks (class-level singleton) ---
        self._load_masks(
            ocean_mask_2d_path,
            ocean_mask_3d_path if cfg.var_3d_names else None,
        )

        # --- Open all zarrs lazily; probe first for dimension/variable metadata ---
        self._zarr_stores: List[xr.Dataset] = [
            xr.open_zarr(p) for p in self.zarr_paths
        ]
        probe = self._zarr_stores[0]

        self._lat_name:  str = _find_dim(probe, cfg.lat_dim_candidates)
        self._lon_name:  str = _find_dim(probe, cfg.lon_dim_candidates)
        self._time_name: str = _find_dim(probe, cfg.time_dim_candidates)
        if cfg.var_3d_names:
            self._depth_name: Optional[str] = _find_dim(probe, cfg.level_dim_candidates)
        else:
            self._depth_name = None

        # Identify which configured vars are actually present
        present_2d, missing_2d = _partition_vars(probe, cfg.var_2d_names)
        present_3d, missing_3d = _partition_vars(probe, cfg.var_3d_names)
        if missing_2d:
            print(f"[Era5GlorysDataset] WARNING: 2D vars absent: {missing_2d}")
        if missing_3d:
            print(f"[Era5GlorysDataset] WARNING: 3D vars absent: {missing_3d}")
        self.var_2d_names: Tuple[str, ...] = present_2d
        self.var_3d_names: Tuple[str, ...] = present_3d

        # Depth levels used as Aurora atmos_levels
        if self._depth_name is not None:
            self.levels: Tuple[float, ...] = tuple(
                float(v) for v in probe[self._depth_name].values
            )
        else:
            self.levels = ()

        # Coordinate arrays (coarsening not applied — zarr already at final resolution)
        self._lon_roll: int = 0
        self._lat_flip: bool = False
        self.lat_np, self.lon_np = self._get_coords(probe)

        # Align masks to the same spatial convention
        raw_mask_2d = Era5GlorysZarrDataset._shared_mask_2d  # (H, W)
        self.ocean_mask_2d = self._apply_spatial_transform_2d(raw_mask_2d.float().numpy()).unsqueeze(0)
        if cfg.var_3d_names:
            raw_mask_3d = Era5GlorysZarrDataset._shared_mask_3d  # (L, H, W)
            self.ocean_mask_3d = self._apply_spatial_transform_2d(raw_mask_3d.float().numpy())
        else:
            self.ocean_mask_3d = None

        self.static_vars_np: Dict[str, np.ndarray] = {
            "ocean_mask_2d": Era5GlorysZarrDataset._shared_mask_2d.numpy().astype(np.float32)
        }

        # --- Build flat time index (skip cross-year windows) ---
        # Each entry: (store_idx, t_start_within_store)
        self._index: List[Tuple[int, int]] = []
        window = self.history + self.horizon
        for si, store in enumerate(self._zarr_stores):
            n_t = int(store.sizes[self._time_name])
            for t in range(n_t - window + 1):
                self._index.append((si, t))

        if len(self._index) == 0:
            raise ValueError(
                f"No valid windows found. Need at least {window} time steps per zarr."
            )

    # ------------------------------------------------------------------
    # Class-level helpers
    # ------------------------------------------------------------------

    @classmethod
    def _load_masks(cls, mask_2d_path: str, mask_3d_path: Optional[str]) -> None:
        if cls._shared_mask_2d is None:
            ds = xr.open_dataset(mask_2d_path)
            var = next(iter(ds.data_vars))
            cls._shared_mask_2d = torch.from_numpy(ds[var].values.astype(bool))
            ds.close()
        if mask_3d_path is not None and cls._shared_mask_3d is None:
            ds = xr.open_dataset(mask_3d_path)
            var = next(iter(ds.data_vars))
            cls._shared_mask_3d = torch.from_numpy(ds[var].values.astype(bool))
            ds.close()

    # ------------------------------------------------------------------
    # Coordinate helpers
    # ------------------------------------------------------------------

    def _get_coords(self, ds: xr.Dataset) -> Tuple[np.ndarray, np.ndarray]:
        """Return (lat, lon) arrays in Aurora convention (descending lat, [0,360) lon)."""
        lat = ds[self._lat_name].values.astype(np.float32)
        lon = ds[self._lon_name].values.astype(np.float32)

        # Flip lat to descending (north→south) if currently ascending
        if len(lat) > 1 and lat[0] < lat[-1]:
            lat = lat[::-1].copy()
            self._lat_flip = True

        # Convert [-180, 180) → [0, 360) lon convention
        if (lon < 0).any():
            n_neg = int((lon < 0).sum())
            self._lon_roll = -n_neg
            lon = np.roll(lon, -n_neg)
            lon = np.where(lon < 0, lon + 360.0, lon).astype(np.float32)

        return lat, lon

    def _apply_spatial_transform_2d(self, arr: np.ndarray) -> torch.Tensor:
        """Apply lat-flip and lon-roll to a (..., H, W) numpy array → tensor."""
        if self._lat_flip:
            arr = arr[..., ::-1, :].copy()
        if self._lon_roll != 0:
            arr = np.roll(arr, self._lon_roll, axis=-1)
        return torch.from_numpy(arr.astype(np.float32))

    # ------------------------------------------------------------------
    # Data loading helpers
    # ------------------------------------------------------------------

    def _load_2d_window(
        self, store: xr.Dataset, t_start: int, n_frames: int, var_name: str
    ) -> np.ndarray:
        """Load (n_frames, lat, lon) slice for a 2D variable; apply spatial transforms.
        Returns (1, T, H, W) float32."""
        da = store[var_name].isel(
            {self._time_name: slice(t_start, t_start + n_frames)}
        )
        # Ensure dimension order (time, lat, lon)
        da = da.transpose(self._time_name, self._lat_name, self._lon_name)
        arr = _to_f32_numpy(da.values)  # (T, H, W)
        if self._lat_flip:
            arr = arr[:, ::-1, :].copy()
        if self._lon_roll != 0:
            arr = np.roll(arr, self._lon_roll, axis=-1)
        return arr[np.newaxis]  # (1, T, H, W)

    def _load_3d_window(
        self, store: xr.Dataset, t_start: int, n_frames: int, var_name: str
    ) -> np.ndarray:
        """Load (n_frames, depth, lat, lon) slice; apply spatial transforms.
        Returns (1, T, L, H, W) float32."""
        da = store[var_name].isel(
            {self._time_name: slice(t_start, t_start + n_frames)}
        )
        da = da.transpose(self._time_name, self._depth_name, self._lat_name, self._lon_name)
        arr = _to_f32_numpy(da.values)  # (T, L, H, W)
        if self._lat_flip:
            arr = arr[:, :, ::-1, :].copy()
        if self._lon_roll != 0:
            arr = np.roll(arr, self._lon_roll, axis=-1)
        return arr[np.newaxis]  # (1, T, L, H, W)

    def _time_to_days_since_1958(self, store: xr.Dataset, t_idx: int) -> float:
        """Convert zarr datetime64 time value at t_idx to days since 1958-01-01."""
        t_val = store[self._time_name].values[t_idx]
        ts = pd.Timestamp(t_val)
        return float((ts - _EPOCH).days)

    # ------------------------------------------------------------------
    # Mask application
    # ------------------------------------------------------------------

    def _apply_mask_2d(self, arr: np.ndarray) -> torch.Tensor:
        """arr: (1, T, H, W) → masked tensor."""
        t = torch.from_numpy(arr)
        mask = self.ocean_mask_2d.unsqueeze(1).expand_as(t)  # (1,1,H,W)→(1,T,H,W)
        return t.masked_fill(~mask.bool(), float("nan"))

    def _apply_mask_3d(self, arr: np.ndarray) -> torch.Tensor:
        """arr: (1, T, L, H, W) → masked tensor."""
        t = torch.from_numpy(arr)
        # ocean_mask_3d: (L, H, W) → (1, 1, L, H, W)
        mask = self.ocean_mask_3d.unsqueeze(0).unsqueeze(0).expand_as(t)
        return t.masked_fill(~mask.bool(), float("nan"))

    # ------------------------------------------------------------------
    # Normalisation
    # ------------------------------------------------------------------

    @staticmethod
    def _norm_2d(x: torch.Tensor, mean: float, std: float) -> torch.Tensor:
        m = torch.as_tensor(mean, dtype=x.dtype).view(1, 1, 1, 1)
        s = torch.as_tensor(max(float(std), EPS), dtype=x.dtype).view(1, 1, 1, 1)
        x = torch.where(torch.isfinite(x), x, m)
        return (x - m) / s

    @staticmethod
    def _norm_3d(x: torch.Tensor, mean_l: np.ndarray, std_l: np.ndarray) -> torch.Tensor:
        m = torch.from_numpy(mean_l).to(x.dtype).view(1, 1, -1, 1, 1)
        s = torch.from_numpy(np.maximum(std_l, EPS)).to(x.dtype).view(1, 1, -1, 1, 1)
        x = torch.where(torch.isfinite(x), x, m)
        return (x - m) / s

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, i: int) -> Tuple[dict, dict]:
        store_idx, t_start = self._index[i]
        store = self._zarr_stores[store_idx]

        inp_t_start = t_start
        tgt_t_start = t_start + self.history + self.horizon - 1

        # Load input window (history frames) and target (1 frame)
        var_2d_in:  Dict[str, torch.Tensor] = {}
        var_2d_tgt: Dict[str, torch.Tensor] = {}
        var_3d_in:  Dict[str, torch.Tensor] = {}
        var_3d_tgt: Dict[str, torch.Tensor] = {}

        for var in self.var_2d_names:
            inp_arr = self._load_2d_window(store, inp_t_start, self.history, var)
            tgt_arr = self._load_2d_window(store, tgt_t_start, 1, var)
            var_2d_in[var]  = self._apply_mask_2d(inp_arr)
            var_2d_tgt[var] = self._apply_mask_2d(tgt_arr)

        for var in self.var_3d_names:
            inp_arr = self._load_3d_window(store, inp_t_start, self.history, var)
            tgt_arr = self._load_3d_window(store, tgt_t_start, 1, var)
            var_3d_in[var]  = self._apply_mask_3d(inp_arr)
            var_3d_tgt[var] = self._apply_mask_3d(tgt_arr)

        # Normalise
        if self.normalise_inputs:
            for k in list(var_2d_in):
                var_2d_in[k] = self._norm_2d(
                    var_2d_in[k], self.stats_2d[k]["mean"], self.stats_2d[k]["std"]
                )
            for k in list(var_3d_in):
                var_3d_in[k] = self._norm_3d(
                    var_3d_in[k], self.stats_3d[k]["mean"], self.stats_3d[k]["std"]
                )

        if self.normalise_targets:
            for k in list(var_2d_tgt):
                var_2d_tgt[k] = self._norm_2d(
                    var_2d_tgt[k], self.stats_2d[k]["mean"], self.stats_2d[k]["std"]
                )
            for k in list(var_3d_tgt):
                var_3d_tgt[k] = self._norm_3d(
                    var_3d_tgt[k], self.stats_3d[k]["mean"], self.stats_3d[k]["std"]
                )

        # Time metadata
        time_inp = self._time_to_days_since_1958(store, inp_t_start + self.history - 1)
        time_tgt = self._time_to_days_since_1958(store, tgt_t_start)

        lat = torch.from_numpy(self.lat_np)
        lon = torch.from_numpy(self.lon_np)
        static_vars = {k: torch.from_numpy(v) for k, v in self.static_vars_np.items()}
        meta_in = dict(lat=lat, lon=lon, time=(time_inp,), levels=self.levels)
        meta_tg = dict(lat=lat, lon=lon, time=(time_tgt,), levels=self.levels)

        inp = dict(var_2ds=var_2d_in,  var_3ds=var_3d_in,  static_vars=static_vars, metadata=meta_in)
        tgt = dict(var_2ds=var_2d_tgt, var_3ds=var_3d_tgt, static_vars=static_vars, metadata=meta_tg)
        return inp, tgt

    def __del__(self) -> None:
        for store in getattr(self, "_zarr_stores", []):
            try:
                store.close()
            except Exception:
                pass
