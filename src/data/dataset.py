from typing import Dict, Tuple, List, Optional
from dataclasses import dataclass
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from src.models.oasis.normalisation import locations, scales

# Stats must be registered into the normalisation table that each model reads from. To support
# A/B testing of the OASIS and Aurora training paths from the same data pipeline, register into
# both tables. Aurora is optional (best-effort), so the OASIS path works without it installed.
_stats_targets = [(locations, scales)]
try:
    from aurora.normalisation import locations as _aurora_locations, scales as _aurora_scales

    if _aurora_locations is not locations:
        _stats_targets.append((_aurora_locations, _aurora_scales))
except Exception:  # pragma: no cover - aurora not installed
    pass
import random
import os

import cftime
from cftime import date2num

import xarray as xr
import dask.array as da  # used implicitly via xarray chunking

from datetime import datetime, timedelta, timezone

from configs.xarray_config import XarrayConfig

import numpy as np
import xarray as xr

from src.data.vertical_packing import (
    EXPECTED_NATIVE_LEVEL_COUNTS,
    get_variable_family,
    pack_native_mask,
    pack_native_tensor,
    validate_packed_tensor,
)

def load_external_stats_from_summary(cfg, summary_ds):
    """
    Populate external_stats_2d, external_stats_3d, and static_stats using a
    precomputed summary dataset, and update aurora.normalisation tables. Level
    keys are normalised so integer-like levels (e.g., 0.0) become "0".
    """

    def _level_key(var: str, level_val):
        """Match Aurora's level_to_str: round to 3 decimals, use int if whole, replace '.' with '_'."""
        try:
            lv_float = round(float(level_val), 3)
            if lv_float % 1 == 0:
                level_str = str(int(lv_float))
            else:
                level_str = str(lv_float).replace(".", "_")
        except Exception:
            level_str = str(level_val).replace(".", "_")
        return f"{var}_{level_str}"

    def aurora_stats_update(var_2d_dict, var_3d_dict, static_dict):
        # Register into every active normalisation table
        for _loc, _sc in _stats_targets:
        
            # 2D variables
            for v, stats in var_2d_dict.items():
                _loc[v] = stats["mean"]
                _sc[v] = stats["std"]

            # 3D variables
            for v, stats in var_3d_dict.items():
                levels = stats["levels"]

                for i, level in enumerate(levels):
                    key = _level_key(v, level)
                    _loc[key] = stats["mean"][i]
                    _sc[key] = stats["std"][i]

            # Static variables
            for v, stats in static_dict.items():
                _loc[v] = stats["mean"]
                _sc[v] = stats["std"]

        return

    """
    Populate external_stats_2d, external_stats_3d, static_stats 
    using the precomputed summary_ds.
    """
    # Prepare dictionaries
    external_stats_2d = {}
    external_stats_3d = {}
    static_stats = {}

    VERTICAL_DIMS = (
        "ocean_depth",
        "pressure",
        "soil_depth",
    )
  

    # --- 2D variables (time, lat, lon): scalar mean and std ---
    for var in cfg.var_2d_names:
        mean_var = f"{var}_mean"
        std_var  = f"{var}_std"
        if mean_var in summary_ds and std_var in summary_ds:
            # Extract scalar values
            m = summary_ds[mean_var].item()
            s = summary_ds[std_var].item()
        else:
            # fallback defaults
            m, s = 0.0, 1.0
        external_stats_2d[var] = {"mean": m, "std": s}

    # --- 3D variables (time, lev, lat, lon): mean/std arrays along lev ---
    for var in cfg.var_3d_names:
        mean_var = f"{var}_mean"
        std_var  = f"{var}_std"
        if mean_var in summary_ds and std_var in summary_ds:
            # Extract level-wise arrays based on which type of var we're dealing with (shape: (lev,))
            mean_da = summary_ds[mean_var]
            std_da = summary_ds[std_var]

            vertical_dim = next(
                (d for d in VERTICAL_DIMS if d in mean_da.dims),
                None,
            )

            if vertical_dim is None:
                raise ValueError(
                    f"{mean_var} has no recognized vertical dimension."
                )

            levels = summary_ds[vertical_dim].values

            m = mean_da.values
            s = std_da.values
        else:
            raise KeyError(
                f"Statistics for {var} not found in summary dataset."
            )
            # fallback defaults
            # m = np.zeros((num_levels,))
            # s = np.ones((num_levels,))
        # external_stats_3d[var] = {"mean": m, "std": s}
        external_stats_3d[var] = {
            "mean": m,
            "std": s,
            "levels": levels,
        }

    # --- static variables (no spatial dimension) ---
    for var in cfg.static_names:
        static_stats[var] = {"mean": 0.0, "std": 1.0}
    # 3D static variables (e.g. ocean_mask_3d) get the same identity normalisation as 2D statics.
    for var in getattr(cfg, "static3d_names", ()) or ():
        static_stats[var] = {"mean": 0.0, "std": 1.0}

    # aurora_stats_update(external_stats_2d, external_stats_3d, static_stats, levels)
    aurora_stats_update(external_stats_2d, external_stats_3d, static_stats)

    return external_stats_2d, external_stats_3d


def build_multi_file_index(file_lengths: List[int]) -> List[Tuple[int, int]]:
    """
    Build a deterministic global index mapping for multiple files.        
    Args:
        file_lengths: list of lengths for each file, e.g. [len(file0_ds), len(file1_ds), ...]
    Returns:
        A list `index` where index[global_idx] = (file_idx, local_idx)
    """
    index: List[Tuple[int, int]] = []
    for file_idx, length in enumerate(file_lengths):
        index.extend((file_idx, local_idx) for local_idx in range(length))
    return index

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

def _match_level_selection(level_values: np.ndarray, desired_levels: Optional[List[int]]) -> tuple[tuple, list[int] | slice]:
    """Match a requested level list to a coordinate array.

    If no desired levels are provided, keep the full axis. If none of the requested levels are
    present in this coordinate system, also keep the full axis so unrelated vertical grids are not
    accidentally truncated.
    """
    level_values_list = [v.item() if isinstance(v, np.generic) else v for v in np.asarray(level_values).tolist()]
    if not desired_levels:
        return tuple(level_values_list), slice(None)

    def _try_match(scale: float) -> tuple[list[int], list[int | float]]:
        trial_indices: list[int] = []
        trial_levels: list[int | float] = []
        for wanted in desired_levels:
            wanted_scaled = float(wanted) * scale
            found = False
            for idx, value in enumerate(level_values_list):
                if np.isclose(float(value), wanted_scaled, rtol=0.0, atol=1e-6):
                    trial_indices.append(idx)
                    trial_levels.append(value)
                    found = True
                    break
            if not found:
                return [], []
        return trial_indices, trial_levels

    selected_indices: list[int] = []
    selected_levels: list[int | float] = []
    for scale in (1.0, 100.0, 0.01):
        idxs, levs = _try_match(scale)
        if idxs:
            selected_indices = idxs
            selected_levels = levs
            break

    if not selected_indices:
        return tuple(level_values_list), slice(None)

    return tuple(selected_levels), list(selected_indices)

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
    """
    Open an xarray dataset, automatically detecting zarr vs netCDF format.
    
    Args:
        path: Path to dataset (.nc, .zarr, or directory ending with .zarr)
        decode_times: Whether to decode times (ignored for zarr)
        lat_ascending: Whether to sort latitude in ascending order
    
    Returns:
        Opened xarray Dataset
    """
    # Detect if this is a zarr dataset
    is_zarr = path.endswith('.zarr') or (os.path.isdir(path) and '.zarr' in path)
    
    if is_zarr:
        ds = xr.open_zarr(path, consolidated=True, decode_times=decode_times)
    else:
        ds = xr.open_dataset(path, decode_times=decode_times)
    
    ds = ds.sortby("lat", ascending=lat_ascending)
    return ds

EPS = 1e-6  # to avoid zero std

# ----------------------------- single-file dataset -----------------------------

class XarrayNextStep(Dataset):
    """
    Each __getitem__ returns a pair of dicts (inp, tgt).
    dict has four keys: var_2ds, var_3ds, static_vars, metadata.
      var_2ds: dict of 2d variables (name -> tensor) shape (1,T,H,W)
      var_3ds: dict of 3d variables (name -> tensor) shape (1,T,L,H,W)

    ocean 3d mask path: "/global/cfs/cdirs/m4259/mapping_files_cmip/target_land_mask_20251103.nc"

    TODO:
        - apply 2d and 3d ocean mask to input and target variables; check
       
        - test output variable shape and values; check
        - verify the model training works with ocean mask before integrating here; check
        
        - Update single file, then multiple file for zarr
        
        
        
        

        - add 3d mask as a 3d variable
        - update config file to include ocean mask paths
        - Update dataloader for 3d ocean mask
    """
    
    _shared_ocean_mask_2d: Optional[xr.DataArray] = None
    _shared_ocean_mask_3d: Optional[xr.DataArray] = None
    _shared_land_mask_2d: Optional[xr.DataArray] = None
    _shared_land_mask_3d: Optional[xr.DataArray] = None
    _shared_atmosphere_mask_2d: Optional[xr.DataArray] = None
    _shared_atmosphere_mask_3d: Optional[xr.DataArray] = None
    
    
    def __init__(
        self,
        ds: xr.Dataset,
        cfg: "XarrayConfig",
        external_stats_2d: Dict[str, Dict[str, float]],
        external_stats_3d: Dict[str, Dict[str, np.ndarray]],
        ocean_mask_2d_path: str = "/pscratch/sd/g/gzhao27/OFM/data/sos_mask_time0.nc",
        ocean_mask_3d_path: str = "/pscratch/sd/g/gzhao27/OFM/data/so_mask_time0.nc",
        land_mask_2d_path: Optional[str] = None,
        land_mask_3d_path: Optional[str] = None,
        atmosphere_mask_2d_path: Optional[str] = None,
        atmosphere_mask_3d_path: Optional[str] = None,
        normalise_inputs: bool = True,
        normalise_targets: bool = True,
        static_cache: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
        file_key: Optional[str] = None,      # used to index static_cache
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
        self.levels = tuple()
        self.vertical_dims_by_var: Dict[str, str] = {}
        self.levels_by_vertical_dim: Dict[str, tuple] = {}
        self.level_isel_by_vertical_dim: Dict[str, list[int] | slice] = {}

        # Prefer atmospheric 3D variables when publishing metadata.atmos_levels.
        # Mixed ocean/atmosphere files can otherwise expose ocean_depth here, which breaks the
        # pressure-level contract expected by Aurora's atmospheric path.
        preferred_level_vars = tuple(getattr(cfg, "atmosphere_var_3d_names", ()) or ()) + tuple(
            v for v in cfg.var_3d_names if v not in (getattr(cfg, "atmosphere_var_3d_names", ()) or ())
        )

        for var_name in preferred_level_vars:
            if var_name not in ds.data_vars:
                continue
            da = ds[var_name]
            level_name = next(
                (
                    cand
                    for cand in cfg.level_dim_candidates
                    if cand in da.dims or cand in da.coords
                ),
                None,
            )
            if level_name is not None:
                self.vertical_dims_by_var[var_name] = level_name
                if level_name not in self.levels_by_vertical_dim:
                    selected_levels, selected_isel = _match_level_selection(
                        np.asarray(da[level_name].values),
                        getattr(cfg, "select_levels", None),
                    )
                    self.levels_by_vertical_dim[level_name] = selected_levels
                    self.level_isel_by_vertical_dim[level_name] = selected_isel

        if self.vertical_dims_by_var:
            preferred_level_var = next(
                (v for v in preferred_level_vars if v in self.vertical_dims_by_var),
                None,
            )
            if preferred_level_var is not None:
                self.level_name = self.vertical_dims_by_var[preferred_level_var]
                self.levels = self.levels_by_vertical_dim.get(self.level_name, tuple())

        if self.levels_by_vertical_dim:
            debug_parts = []
            for dim_name in sorted(self.levels_by_vertical_dim):
                full_vals = np.asarray(ds[dim_name].values) if dim_name in ds.coords else np.asarray(())
                sel_vals = self.levels_by_vertical_dim.get(dim_name, tuple())
                debug_parts.append(
                    f"{dim_name}: selected={len(sel_vals)}/{len(full_vals)} first_selected={list(sel_vals[:5])}"
                )
            print("[XarrayNextStep] Vertical selections -> " + " | ".join(debug_parts))

        # --- vars present
        cfg_input_2d = tuple(getattr(cfg, "input_var_2d_names", ()) or cfg.var_2d_names)
        cfg_input_3d = tuple(getattr(cfg, "input_var_3d_names", ()) or cfg.var_3d_names)
        cfg_target_2d = tuple(getattr(cfg, "target_var_2d_names", ()) or cfg_input_2d)
        cfg_target_3d = tuple(getattr(cfg, "target_var_3d_names", ()) or cfg_input_3d)

        input_2d_present, _ = _partition_vars(ds, cfg_input_2d)
        input_3d_present, _ = _partition_vars(ds, cfg_input_3d)
        target_2d_present, _ = _partition_vars(ds, cfg_target_2d)
        target_3d_present, _ = _partition_vars(ds, cfg_target_3d)

        self.input_var_2d_names = input_2d_present
        self.input_var_3d_names = input_3d_present
        self.target_var_2d_names = tuple(v for v in target_2d_present if v in self.input_var_2d_names)
        self.target_var_3d_names = tuple(v for v in target_3d_present if v in self.input_var_3d_names)

        # Backward-compatible aliases used by older debug/tests.
        self.var_2d_names = self.input_var_2d_names
        self.var_3d_names = self.input_var_3d_names

        print(
            "[XarrayNextStep] Variables — "
            f"input2d={self.input_var_2d_names or 'none'}, "
            f"input3d={self.input_var_3d_names or 'none'}, "
            f"target2d={self.target_var_2d_names or 'none'}, "
            f"target3d={self.target_var_3d_names or 'none'}."
        )

        # --- time window (center-index convention)
        self.nt = ds.sizes[self.time_name]
        self.start = self.cfg.history - 1
        self.end   = self.nt - self.cfg.horizon - 1
        if self.end < self.start:
            raise ValueError("Not enough time steps for history/horizon settings.")

        # # --- levels for slicing
        # if self.level_name is not None:
        #     levels_all = list(np.asarray(ds[self.level_name]))
        #     if cfg.select_levels is None:
        #         # keep all levels as python ints
        #         self.levels = tuple(int(x) for x in levels_all)
        #         self.level_isel = slice(None)
        #     else:
        #         idxs = [int(levels_all.index(l)) for l in cfg.select_levels]
        #         self.levels = tuple(int(l) for l in cfg.select_levels)
        #         self.level_isel = idxs
        # else:
        #     self.levels = tuple()
        #     self.level_isel = slice(None)
        
        self.set_ocean_mask(ocean_mask_2d_path, ocean_mask_3d_path)
        self.set_land_mask(
            land_mask_2d_path if land_mask_2d_path is not None else getattr(cfg, "land_mask_2d_path", None),
            land_mask_3d_path if land_mask_3d_path is not None else getattr(cfg, "land_mask_3d_path", None),
        )
        self.set_atmosphere_mask(
            atmosphere_mask_2d_path if atmosphere_mask_2d_path is not None else getattr(cfg, "atmosphere_mask_2d_path", None),
            atmosphere_mask_3d_path if atmosphere_mask_3d_path is not None else getattr(cfg, "atmosphere_mask_3d_path", None),
        )
        

        # --- cache coords and static vars once
        self.static_vars_np: Dict[str, np.ndarray] = {}
        self.lat_np = None
        self.lon_np = None

        if static_cache is not None and file_key is not None and file_key in static_cache:
            cached = static_cache[file_key]
            self.lat_np = cached["lat"]
            self.lon_np = cached["lon"]
            if "ocean_mask_2d" in cfg.static_names:
                self.static_vars_np["ocean_mask_2d"] = cached["ocean_mask_2d"]

            #commented out becasue we don't want ocean_mask_3d in static_vars_np since it has shape (level, lat,lon) but Aurora static vars need to  be 2D
            # if "ocean_mask_3d" in (getattr(cfg, "static3d_names", ()) or ()):
            #     self.static_vars_np["ocean_mask_3d"] = cached["ocean_mask_3d"]

        else:
            # small coords -> safe to compute once
            self.lat_np = _to_f32_numpy(ds[self.lat_name])
            self.lon_np = _to_f32_numpy(ds[self.lon_name])
            if "ocean_mask_2d" in cfg.static_names:
                self.static_vars_np["ocean_mask_2d"] = np.asarray(self.ocean_mask_2d.values, dtype=np.float32)

            #if "ocean_mask_3d" in (getattr(cfg, "static3d_names", ()) or ()):
            #    self.static_vars_np["ocean_mask_3d"] = self.ocean_mask_3d.numpy().astype(np.float32)  # (L, H, W)

            # if "tos" in ds:
            #     # take first-time slice to build finite mask
            #     tos0 = ds["tos"].isel({self.time_name: 0}).data
            #     ocean_mask_2d = np.isfinite(np.asarray(tos0))
            #     self.static_vars_np["ocean_mask_2d"] = ocean_mask_2d.astype(np.float32)
            # else:
            #     raise KeyError("[XarrayNextStep] 'tos' not found, cannot build ocean_mask_2d.")
        
        # if XarrayNextStep._shared_ocean_mask_2d is None:
        #     xarray_ocean_mask_2d = open_xarray(ocean_mask_2d_path)
        #     mask_var = list(xarray_ocean_mask_2d.data_vars)[0]
        #     mask_np = xarray_ocean_mask_2d[mask_var].values
        #     XarrayNextStep._shared_ocean_mask_2d = torch.from_numpy(mask_np).to(torch.bool) # shape lat, lon
        # if XarrayNextStep._shared_ocean_mask_3d is None:
        #     xarray_ocean_mask_3d = open_xarray(ocean_mask_3d_path)
        #     mask_var = 'land_mask'
        #     mask_np = xarray_ocean_mask_3d[mask_var].values
        #     XarrayNextStep._shared_ocean_mask_3d = torch.from_numpy(mask_np).to(torch.bool) # shape levels, lat, lon
        # self.ocean_mask_2d = XarrayNextStep._shared_ocean_mask_2d
        # self.ocean_mask_3d = XarrayNextStep._shared_ocean_mask_3d

    def set_ocean_mask(self, ocean_mask_2d_path, ocean_mask_3d_path):
        """Set ocean masks from given file paths, using shared class variables.
        """
        def _load_mask(path):
            """Load an xarray mask variable, convert to boolean, then to NaN mask."""
            xr_ds = open_xarray(path)
            var_name = next(iter(xr_ds.data_vars))      # first (and only) variable
            mask_da = xr_ds[var_name].load().astype(bool)
            xr_ds.close()
            return mask_da

        if XarrayNextStep._shared_ocean_mask_2d is None:
            XarrayNextStep._shared_ocean_mask_2d = _load_mask(ocean_mask_2d_path)

        if XarrayNextStep._shared_ocean_mask_3d is None:
            XarrayNextStep._shared_ocean_mask_3d = _load_mask(ocean_mask_3d_path)

        self.ocean_mask_2d = XarrayNextStep._shared_ocean_mask_2d
        self.ocean_mask_3d = XarrayNextStep._shared_ocean_mask_3d

    def set_land_mask(self, land_mask_2d_path, land_mask_3d_path):
        """Set land masks from given file paths, using shared class variables."""
        if not land_mask_2d_path and not land_mask_3d_path:
            self.land_mask_2d = None
            self.land_mask_3d = None
            return

        def _load_mask(path):
            xr_ds = open_xarray(path)
            var_name = next(iter(xr_ds.data_vars))
            mask_da = xr_ds[var_name].load().astype(bool)
            xr_ds.close()
            return mask_da

        if land_mask_2d_path is not None and XarrayNextStep._shared_land_mask_2d is None:
            XarrayNextStep._shared_land_mask_2d = _load_mask(land_mask_2d_path)

        if land_mask_3d_path is not None and XarrayNextStep._shared_land_mask_3d is None:
            XarrayNextStep._shared_land_mask_3d = _load_mask(land_mask_3d_path)

        self.land_mask_2d = XarrayNextStep._shared_land_mask_2d
        self.land_mask_3d = XarrayNextStep._shared_land_mask_3d

    def set_atmosphere_mask(self, atmosphere_mask_2d_path, atmosphere_mask_3d_path):
        """Set atmosphere masks from given file paths, using shared class variables."""
        if not atmosphere_mask_2d_path and not atmosphere_mask_3d_path:
            self.atmosphere_mask_2d = None
            self.atmosphere_mask_3d = None
            return

        def _load_mask(path):
            xr_ds = open_xarray(path)
            var_name = next(iter(xr_ds.data_vars))
            mask_da = xr_ds[var_name].load().astype(bool)
            xr_ds.close()
            return mask_da

        if atmosphere_mask_2d_path is not None and XarrayNextStep._shared_atmosphere_mask_2d is None:
            XarrayNextStep._shared_atmosphere_mask_2d = _load_mask(atmosphere_mask_2d_path)

        if atmosphere_mask_3d_path is not None and XarrayNextStep._shared_atmosphere_mask_3d is None:
            XarrayNextStep._shared_atmosphere_mask_3d = _load_mask(atmosphere_mask_3d_path)

        self.atmosphere_mask_2d = XarrayNextStep._shared_atmosphere_mask_2d
        self.atmosphere_mask_3d = XarrayNextStep._shared_atmosphere_mask_3d

    def _resolve_mask(self, var_name: str, is_3d: bool):
        atmosphere_vars = set(getattr(self.cfg, "atmosphere_var_3d_names", ()) or ()) if is_3d else set(getattr(self.cfg, "atmosphere_var_2d_names", ()) or ())
        if var_name in atmosphere_vars:
            atmosphere_mask = self.atmosphere_mask_3d if is_3d else self.atmosphere_mask_2d
            if atmosphere_mask is not None:
                print(f"Resolving mask for {var_name}")

                if var_name in atmosphere_vars:
                    print(" -> atmosphere")
                elif var_name in land_vars:
                    print(" -> land")
                else:
                    print(" -> ocean")
                return atmosphere_mask

        if is_3d:
            land_vars = set(getattr(self.cfg, "land_var_3d_names", ()) or ())
            if var_name in land_vars:
                if var_name in atmosphere_vars:
                    print(" -> atmosphere")
                elif var_name in land_vars:
                    print(" -> land")
                else:
                    print(" -> ocean")
                return self.land_mask_3d if self.land_mask_3d is not None else self.ocean_mask_3d

            if var_name in atmosphere_vars:
                print(" -> atmosphere")
            elif var_name in land_vars:
                print(" -> land")
            else:
                print(" -> ocean")

            return self.ocean_mask_3d

        land_vars = set(getattr(self.cfg, "land_var_2d_names", ()) or ())
        if var_name in land_vars:
            if var_name in atmosphere_vars:
                print(" -> atmosphere")
            elif var_name in land_vars:
                print(" -> land")
            else:
                print(" -> ocean")
            return self.land_mask_2d if self.land_mask_2d is not None else self.ocean_mask_2d

        if var_name in atmosphere_vars:
            print(" -> atmosphere")
        elif var_name in land_vars:
            print(" -> land")
        else:
            print(" -> ocean")
        return self.ocean_mask_2d

    # ---------- slicing ----------
    def __len__(self):
        return self.end - self.start + 1

    def _slice_2d_with_mask(self, name: str, t_idx: List[int]) -> tuple[torch.Tensor, torch.Tensor]:
        da = self.ds[name].isel({self.time_name: t_idx}).transpose(
            self.time_name,
            self.lat_name,
            self.lon_name,
        )
        da_tensor = torch.from_numpy(_to_f32_numpy(da.data))  # (T,H,W)

        base_mask = self._resolve_mask(name, is_3d=False)
        mask2d = torch.as_tensor(
            base_mask.values if hasattr(base_mask, "values") else base_mask,
            dtype=torch.bool,
            device=da_tensor.device,
        ).unsqueeze(0).expand_as(da_tensor)  # (T,H,W)

        finite = torch.isfinite(da_tensor)
        if not torch.all(torch.where(mask2d, finite, True)):
            raise ValueError(
                f"Found NaNs within selected mask for variable '{name}' at time indices {t_idx}"
            )
        return da_tensor, mask2d

    def _slice_2d_np(self, name: str, t_idx: List[int]) -> np.ndarray:
        arr, mask2d = self._slice_2d_with_mask(name, t_idx)
        return arr.masked_fill(~mask2d, float("nan"))

    def _slice_3d_np(self, name: str, t_idx: List[int]) -> torch.Tensor:
        """
        Slice a 3D variable (time, level, lat, lon), automatically detecting
        which vertical coordinate it uses.
    
        Supports:
            ocean_depth
            pressure
            soil_depth
        """
    
        # Select requested timesteps
        da = self.ds[name].isel({self.time_name: t_idx})
    
        # Detect this variable's vertical dimension from the actual dataarray.
        vertical_dim = None
        for cand in self.cfg.level_dim_candidates:
            if cand in da.dims or cand in da.coords:
                vertical_dim = cand
                break

        # Apply optional level selection.
        level_selection = self.level_isel_by_vertical_dim.get(vertical_dim, slice(None))
        if vertical_dim is not None and level_selection != slice(None):
            selected_levels = self.levels_by_vertical_dim.get(vertical_dim, tuple())
            if selected_levels:
                try:
                    da = da.sel({vertical_dim: selected_levels})
                except Exception:
                    da = da.isel({vertical_dim: level_selection})
            else:
                da = da.isel({vertical_dim: level_selection})

        # Ensure consistent dimension order.
        if vertical_dim is not None:
            order = [self.time_name, vertical_dim, self.lat_name, self.lon_name]
            missing = [d for d in order if d not in da.dims and d not in da.coords]
            if missing:
                raise ValueError(f"Cannot reorder variable {name}: missing dims {missing} in {da.dims}")
            da = da.transpose(*order)
        else:
            order = [self.time_name, self.lat_name, self.lon_name]
            missing = [d for d in order if d not in da.dims and d not in da.coords]
            if missing:
                raise ValueError(f"Cannot reorder variable {name}: missing dims {missing} in {da.dims}")
            da = da.transpose(*order)
    
        # Convert to tensor
        arr = torch.from_numpy(_to_f32_numpy(da.data))

        # If no vertical dimension exists, add a singleton dimension so the tensor shape
        # is consistent with the rest of the 3D pipeline.
        if vertical_dim is None:
            arr = arr[:, None, ...]
    
        # Apply appropriate mask.
        # The mask is stored as (H, W) or (L, H, W) for 3D variables, but the sliced array
        # is shaped as (T, L, H, W) (or (T, 1, H, W) when no vertical dimension exists).
        base_mask = self._resolve_mask(name, is_3d=True)

        if hasattr(base_mask, "dims"):
            mask_vertical_dim = next(
                (cand for cand in self.cfg.level_dim_candidates if cand in base_mask.dims or cand in base_mask.coords),
                None,
            )
            if vertical_dim is not None and mask_vertical_dim is not None:
                level_selection = self.level_isel_by_vertical_dim.get(vertical_dim, slice(None))
                selected_levels = list(self.levels_by_vertical_dim.get(vertical_dim, tuple()))
                if level_selection != slice(None):
                    if selected_levels:
                        try:
                            base_mask = base_mask.sel({mask_vertical_dim: selected_levels})
                        except Exception:
                            base_mask = base_mask.isel({mask_vertical_dim: level_selection})
                    else:
                        base_mask = base_mask.isel({mask_vertical_dim: level_selection})

        base_mask_tensor = torch.as_tensor(
            base_mask.values if hasattr(base_mask, "values") else base_mask,
            dtype=torch.bool,
            device=arr.device,
        )

        if base_mask_tensor.dim() == 2:
            # (H, W) -> (1, 1, H, W)
            base_mask_tensor = base_mask_tensor.unsqueeze(0).unsqueeze(0)
        elif base_mask_tensor.dim() == 3:
            # (L, H, W) -> (1, L, H, W)
            base_mask_tensor = base_mask_tensor.unsqueeze(0)
        else:
            base_mask_tensor = base_mask_tensor.unsqueeze(0)

        if arr.dim() == 4:
            mask3d = base_mask_tensor.expand(arr.shape[0], -1, -1, -1)
        else:
            mask3d = base_mask_tensor.expand_as(arr)

        # Sanity check.
        finite = torch.isfinite(arr)
        if not torch.all(torch.where(mask3d, finite, True)):
            bad = torch.isnan(arr) & mask3d
            print("arr shape :", tuple(arr.shape))
            print("mask shape:", tuple(mask3d.shape))

            idx = torch.nonzero(bad)
            print("NaNs inside mask:", idx.shape[0])

            for i in idx[:10]:
                t, lev, y, x = i.tolist()

                if vertical_dim is not None:
                    level_value = da.coords[vertical_dim].values[lev]
                else:
                    level_value = None

                lat = da.coords[self.lat_name].values[y]
                lon = da.coords[self.lon_name].values[x]

                print(
                    f"(t={t}, lev={lev}, level={level_value}, "
                    f"lat={lat:.1f}, lon={lon:.1f}) "
                    f"value={arr[t, lev, y, x].item()}"
                )

            raise ValueError(
                f"Found NaNs within selected mask for variable "
                f"'{name}' at time indices {t_idx}"
            )

        # Mask invalid points
        arr = arr.masked_fill(~mask3d, float("nan"))

        print(f"Variable: {name}")
        print(f"arr.shape = {arr.shape}")
        print(f"mask.shape = {mask3d.shape}")

        return arr

    # def _slice_3d_np(self, name: str, t_idx: List[int]) -> np.ndarray:

    #     da = self.ds[name].isel({self.time_name: t_idx})
    #     if self.level_name is not None and self.level_isel != slice(None):
    #         da = da.isel({self.level_name: self.level_isel})
    #     order = (self.time_name, self.level_name, self.lat_name, self.lon_name) if self.level_name else (self.time_name, self.lat_name, self.lon_name)
    #     da = da.transpose(*order)
    #     arr = torch.from_numpy(_to_f32_numpy(da.data))  # (T,L,H,W)
    #     # Verify there are no NaNs within the ocean mask for all time/levels
    #     mask3d = self._resolve_mask(name, is_3d=True).unsqueeze(0).expand_as(arr)  # (T,L,H,W)
    #     finite = torch.isfinite(arr)
    #     if not torch.all(finite[mask3d]):
    #         raise ValueError(f"Found NaNs within selected mask for variable '{name}' at time indices {t_idx}")
    #     arr = arr.masked_fill(~mask3d, float('nan'))  # apply selected mask
    #     if self.level_name is None:
    #         arr = arr[:, None, ...]  # (T,1,H,W)
    #     return arr  # (T,L,H,W)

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

    @staticmethod
    def _fill_3d(x: torch.Tensor, meanL: np.ndarray) -> torch.Tensor:
        m = torch.from_numpy(meanL).to(x.dtype).to(x.device).view(1, 1, -1, 1, 1)
        return torch.where(torch.isfinite(x), x, m)

    def _slice_level_stats(self, stats: Dict[str, np.ndarray], vertical_dim: Optional[str]) -> tuple[np.ndarray, np.ndarray]:
        levels = np.asarray(stats.get("levels", ()))
        if levels.size == 0 or vertical_dim is None:
            return stats["mean"], stats["std"]

        selected_levels = np.asarray(self.levels_by_vertical_dim.get(vertical_dim, tuple()))
        if selected_levels.size == 0:
            return stats["mean"], stats["std"]

        selected_indices = []
        for level in selected_levels:
            matches = np.where(np.isclose(levels.astype(float), float(level)))[0]
            if matches.size == 0:
                raise KeyError(f"Level {level} not found in stats levels {levels.tolist()}")
            selected_indices.append(int(matches[0]))

        mean = np.asarray(stats["mean"])[selected_indices]
        std = np.asarray(stats["std"])[selected_indices]
        return mean, std

    def _prepare_and_pack_3d_variable(
        self,
        name: str,
        t_idx: List[int],
        normalise: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prepare one 3D variable as native -> packed tensor/mask with canonical 34-slot layout."""
        da = self.ds[name].isel({self.time_name: t_idx})

        vertical_dim = self.vertical_dims_by_var.get(name)
        if vertical_dim is None:
            raise ValueError(f"3D variable '{name}' has no recognized vertical dimension.")

        level_selection = self.level_isel_by_vertical_dim.get(vertical_dim, slice(None))
        selected_levels = self.levels_by_vertical_dim.get(vertical_dim, tuple())

        if level_selection != slice(None):
            if selected_levels:
                try:
                    da = da.sel({vertical_dim: selected_levels})
                except Exception:
                    da = da.isel({vertical_dim: level_selection})
            else:
                da = da.isel({vertical_dim: level_selection})

        da = da.transpose(self.time_name, vertical_dim, self.lat_name, self.lon_name)
        native_tensor = torch.from_numpy(_to_f32_numpy(da.data))  # (T, C, H, W)

        base_mask = self._resolve_mask(name, is_3d=True)
        if base_mask is None:
            raise ValueError(f"No 3D mask resolved for variable '{name}'.")

        if hasattr(base_mask, "dims"):
            mask_vertical_dim = next(
                (
                    cand
                    for cand in self.cfg.level_dim_candidates
                    if cand in base_mask.dims or cand in base_mask.coords
                ),
                None,
            )
            if mask_vertical_dim is not None and level_selection != slice(None):
                if selected_levels:
                    try:
                        base_mask = base_mask.sel({mask_vertical_dim: selected_levels})
                    except Exception:
                        base_mask = base_mask.isel({mask_vertical_dim: level_selection})
                else:
                    base_mask = base_mask.isel({mask_vertical_dim: level_selection})

            if mask_vertical_dim is not None:
                base_mask = base_mask.transpose(mask_vertical_dim, self.lat_name, self.lon_name)
            else:
                base_mask = base_mask.transpose(self.lat_name, self.lon_name)

        native_mask_base = torch.as_tensor(
            base_mask.values if hasattr(base_mask, "values") else base_mask,
            dtype=torch.bool,
            device=native_tensor.device,
        )
        if native_mask_base.dim() == 2:
            native_mask = native_mask_base.unsqueeze(0).unsqueeze(0).expand(
                native_tensor.shape[0], native_tensor.shape[1], -1, -1
            )
        elif native_mask_base.dim() == 3:
            native_mask = native_mask_base.unsqueeze(0).expand(native_tensor.shape[0], -1, -1, -1)
        else:
            raise ValueError(
                f"Unsupported mask shape for variable '{name}': {tuple(native_mask_base.shape)}"
            )

        if native_tensor.shape != native_mask.shape:
            raise ValueError(
                f"Native data/mask shape mismatch for '{name}': "
                f"data={tuple(native_tensor.shape)}, mask={tuple(native_mask.shape)}"
            )

        family = get_variable_family(name)
        expected_levels = EXPECTED_NATIVE_LEVEL_COUNTS[family]
        found_levels = int(native_tensor.shape[1])
        if found_levels != expected_levels:
            raise ValueError(
                f"Variable '{name}' (family={family}) has {found_levels} selected native levels; "
                f"expected {expected_levels}."
            )

        stats = self.stats_3d[name]
        meanL, stdL = self._slice_level_stats(stats, vertical_dim)
        meanL = np.asarray(meanL)
        stdL = np.asarray(stdL)
        if meanL.shape[0] != found_levels or stdL.shape[0] != found_levels:
            raise ValueError(
                f"Stats level mismatch for '{name}': mean/std={meanL.shape[0]}/{stdL.shape[0]}, "
                f"native levels={found_levels}."
            )

        if normalise:
            native_tensor = self._fill_and_norm_3d(native_tensor.unsqueeze(0), meanL, stdL).squeeze(0)

        # Keep model-facing tensors finite and zero out all invalid native positions.
        valid_native = native_mask & torch.isfinite(native_tensor)
        native_tensor = torch.where(valid_native, native_tensor, torch.zeros_like(native_tensor))

        packed_tensor = pack_native_tensor(native_tensor, name, fill_value=0)
        packed_mask = pack_native_mask(native_mask, name)
        validate_packed_tensor(packed_tensor, name, mask=packed_mask)
        return packed_tensor, packed_mask

    def __getitem__(self, i):
        center = i + self.start
        t_in   = list(range(center - (self.cfg.history - 1), center + 1, self.cfg.step))
        t_tgt  = center + self.cfg.horizon

        # slice arrays (dask computes only these chunks)
        var_2d_in: Dict[str, torch.Tensor] = {}
        var_2d_in_masks: Dict[str, torch.Tensor] = {}
        for k in self.input_var_2d_names:
            arr, m = self._slice_2d_with_mask(k, t_in)
            var_2d_in[k] = arr.unsqueeze(0)
            var_2d_in_masks[k] = m.unsqueeze(0)

        var_3d_in: Dict[str, torch.Tensor] = {}
        var_3d_in_masks: Dict[str, torch.Tensor] = {}
        for k in self.input_var_3d_names:
            packed_tensor, packed_mask = self._prepare_and_pack_3d_variable(
                k,
                t_in,
                normalise=self.normalise_inputs,
            )
            var_3d_in[k] = packed_tensor.unsqueeze(0)
            var_3d_in_masks[k] = packed_mask.unsqueeze(0)

        var_2d_tgt: Dict[str, torch.Tensor] = {}
        var_2d_tgt_masks: Dict[str, torch.Tensor] = {}
        for k in self.target_var_2d_names:
            arr, m = self._slice_2d_with_mask(k, [t_tgt])
            var_2d_tgt[k] = arr.unsqueeze(0)
            var_2d_tgt_masks[k] = m.unsqueeze(0)

        var_3d_tgt: Dict[str, torch.Tensor] = {}
        var_3d_tgt_masks: Dict[str, torch.Tensor] = {}
        for k in self.target_var_3d_names:
            packed_tensor, packed_mask = self._prepare_and_pack_3d_variable(
                k,
                [t_tgt],
                normalise=self.normalise_targets,
            )
            var_3d_tgt[k] = packed_tensor.unsqueeze(0)
            var_3d_tgt_masks[k] = packed_mask.unsqueeze(0)
        static_in  = {k: torch.from_numpy(v) for k, v in self.static_vars_np.items()}
        #TODO: add 3d static vars if needed

        # ---- fill + normalise ----
        if self.normalise_inputs:
            for k, x in var_2d_in.items():
                stats = self.stats_2d[k]
                nx = self._fill_and_norm_2d(x, stats["mean"], stats["std"])
                var_2d_in[k] = torch.where(var_2d_in_masks[k], nx, torch.zeros_like(nx))
        else:
            for k, x in var_2d_in.items():
                var_2d_in[k] = torch.where(var_2d_in_masks[k], x, torch.zeros_like(x))

        if self.normalise_targets:
            for k, x in var_2d_tgt.items():
                stats = self.stats_2d[k]
                nx = self._fill_and_norm_2d(x, stats["mean"], stats["std"])
                var_2d_tgt[k] = torch.where(var_2d_tgt_masks[k], nx, torch.zeros_like(nx))
        else:
            for k, x in var_2d_tgt.items():
                var_2d_tgt[k] = torch.where(var_2d_tgt_masks[k], x, torch.zeros_like(x))
        # else:
        #     # still fill NaNs to keep loss finite
        #     for k, x in var_2d_tgt.items():
        #         m = self.stats_2d[k]["mean"]
        #         var_2d_tgt[k] = torch.where(torch.isfinite(x), x, torch.as_tensor(m, dtype=x.dtype, device=x.device))
        #     for k, x in var_3d_tgt.items():
        #         mL = torch.from_numpy(self.stats_3d[k]["mean"]).to(x.dtype).to(x.device).view(1, 1, -1, 1, 1)
        #         var_3d_tgt[k] = torch.where(torch.isfinite(x), x, mL)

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
        inp = dict(
            var_2ds=var_2d_in,
            var_2d_masks=var_2d_in_masks,
            var_3ds=var_3d_in,
            var_3d_masks=var_3d_in_masks,
            static_vars=static_in,
            metadata=meta_in,
        )
        tgt = dict(
            var_2ds=var_2d_tgt,
            var_2d_masks=var_2d_tgt_masks,
            var_3ds=var_3d_tgt,
            var_3d_masks=var_3d_tgt_masks,
            static_vars=static_in,
            metadata=meta_tg,
        )
        return inp, tgt


class XarrayNextStepFromPath(XarrayNextStep):
    
    _shared_external_stats_2d: Optional[Dict[str, Dict[str, float]]] = None
    _shared_external_stats_3d: Optional[Dict[str, Dict[str, np.ndarray]]] = None

    """
    Convenience class that takes data_path as input instead of an xarray Dataset.
    Opens the dataset from the given path and passes it to the parent XarrayNextStep class.
    Automatically detects zarr vs netCDF format based on file extension.
    All other functionality is inherited from XarrayNextStep.
    """
    def __init__(
        self,
        data_path: str,
        cfg: "XarrayConfig",
        external_stats_path: str,
        ocean_mask_2d_path: str,
        ocean_mask_3d_path: str,
        land_mask_2d_path: Optional[str] = None,
        land_mask_3d_path: Optional[str] = None,
        atmosphere_mask_2d_path: Optional[str] = None,
        atmosphere_mask_3d_path: Optional[str] = None,
        normalise_inputs: bool = True,
        normalise_targets: bool = True,
        static_cache: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
        file_key: Optional[str] = None,
        decode_times: bool = False,
        lat_ascending: bool = False,
    ):
        """
        Args:
            data_path: Path to the xarray dataset file (.nc, .zarr, etc.)
                      Format is automatically detected based on file extension.
            decode_times: Whether to decode times when opening the dataset
            lat_ascending: Whether to sort latitude in ascending order
            All other args are passed directly to XarrayNextStep.__init__
        """
        # Open the dataset from path (automatically detects zarr vs netCDF)
        ds = open_xarray(data_path, decode_times=decode_times, lat_ascending=lat_ascending)
        
        if XarrayNextStepFromPath._shared_external_stats_2d is None or \
            XarrayNextStepFromPath._shared_external_stats_3d is None:

            summary_ds = xr.open_dataset(external_stats_path)
            # load external stats from given path
            XarrayNextStepFromPath._shared_external_stats_2d, \
            XarrayNextStepFromPath._shared_external_stats_3d = \
            load_external_stats_from_summary(
                cfg,
                summary_ds, 
            )

        self.external_stats_2d = XarrayNextStepFromPath._shared_external_stats_2d
        self.external_stats_3d = XarrayNextStepFromPath._shared_external_stats_3d

        # # Infer dimensions to build chunk map
        # time_name = _find_dim(ds, cfg.time_dim_candidates)
        # lat_name = _find_dim(ds, cfg.lat_dim_candidates)
        # lon_name = _find_dim(ds, cfg.lon_dim_candidates)
        # level_name = None
        # for cand in cfg.level_dim_candidates:
        #     if cand in ds.dims or cand in ds.coords:
        #         level_name = cand
        #         break
        
        # # Apply chunking
        # ds = _dataset_chunks(cfg, ds, time_name, lat_name, lon_name, level_name)
        
        # Call parent constructor with the opened dataset
        super().__init__(
            ds=ds,
            cfg=cfg,
            external_stats_2d=self.external_stats_2d,
            external_stats_3d=self.external_stats_3d,
            ocean_mask_2d_path=ocean_mask_2d_path,
            ocean_mask_3d_path=ocean_mask_3d_path,
            land_mask_2d_path=land_mask_2d_path,
            land_mask_3d_path=land_mask_3d_path,
            atmosphere_mask_2d_path=atmosphere_mask_2d_path,
            atmosphere_mask_3d_path=atmosphere_mask_3d_path,
            normalise_inputs=normalise_inputs,
            normalise_targets=normalise_targets,
            static_cache=static_cache,
            file_key=file_key,
        )
        
        # Store the dataset reference to prevent premature closure
        self._ds_handle = ds
        

class MultiXarrayNextStep(Dataset):
    """
    Randomly sample (inp, tgt) pairs from multiple xarray simulation files.
    All files are opened once (lazily, dask-chunked) and kept open.
    """
    def __init__(
        self,
        file_paths: List[str],
        cfg: "XarrayConfig",
        external_stats_path: str,
        ocean_mask_2d_path: str,
        ocean_mask_3d_path: str,
        land_mask_2d_path: Optional[str] = None,
        land_mask_3d_path: Optional[str] = None,
        atmosphere_mask_2d_path: Optional[str] = None,
        atmosphere_mask_3d_path: Optional[str] = None,
        normalise_inputs: Optional[bool] = True,
        normalise_targets: Optional[bool] = True,
        static_cache: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
        decode_times: Optional[bool] = False,
        lat_ascending: Optional[bool] = False,
    ):
        super().__init__()
        self.cfg = cfg
        self.file_paths = file_paths
        self.n_files = len(file_paths)
        self.normalise_inputs = normalise_inputs
        self.normalise_targets = normalise_targets

        # if external_stats_2d is None or external_stats_3d is None:
        #     raise ValueError("external_stats_2d and external_stats_3d are required (can be empty dicts).")

        # cache for static per-file arrays
        if static_cache is None:
            static_cache = {}
        self._static_cache = static_cache

        # open datasets lazily with chunking & build per-file single-dataset wrappers
        self.single_datasets: List[XarrayNextStepFromPath] = []
        self._file_lengths: List[int] = []
        
        train_frac = getattr(cfg, "train_frac", 1.0)
        val_frac = getattr(cfg, "val_frac", 0.0)
        test_frac = 1.0 - train_frac - val_frac
        self._splits = {"train": [], "val": [], "test": []}

        for i_file, path in enumerate(file_paths):
            ds_single = XarrayNextStepFromPath(
                data_path=path,
                cfg=self.cfg,
                external_stats_path=external_stats_path,
                ocean_mask_2d_path=ocean_mask_2d_path,
                ocean_mask_3d_path=ocean_mask_3d_path,
                land_mask_2d_path=land_mask_2d_path,
                land_mask_3d_path=land_mask_3d_path,
                atmosphere_mask_2d_path=atmosphere_mask_2d_path,
                atmosphere_mask_3d_path=atmosphere_mask_3d_path,
                normalise_inputs=self.normalise_inputs,
                normalise_targets=self.normalise_targets,
                static_cache=self._static_cache,
                file_key=path,
                decode_times=decode_times,
                lat_ascending=lat_ascending,
            )
            self.single_datasets.append(ds_single)
            self._file_lengths.append(len(ds_single))
            
            N = len(ds_single)
            N_train = int(N * train_frac)
            N_val   = int(N * val_frac)
            N_test  = N - N_train - N_val

            file_splits = {
                "train": range(0, N_train),
                "val":   range(N_train, N_train + N_val),
                "test":  range(N_train + N_val, N)
            }
            
            self._splits["train"].append((i_file, file_splits["train"]))
            self._splits["val"].append((i_file, file_splits["val"]))
            self._splits["test"].append((i_file, file_splits["test"]))
            
        # 2) Build global index mapping
        self._index: List[Tuple[int, int]] = build_multi_file_index(self._file_lengths)
        self._length = len(self._index)
        
        file_offsets: List[int] = []
        running = 0
        for length in self._file_lengths:
            file_offsets.append(running)
            running += length
        
        self._train_global_index = []
        self._val_global_index = []
        self._test_global_index = []

        # for g, (file_idx, local_t) in enumerate(self._index):
        #     for f_idx, local_range in self._splits["train"]:
        #         if file_idx == f_idx and local_t in local_range:
        #             self._train_global_index.append(g)
        #             break
        #     for f_idx, local_range in self._splits["val"]:
        #         if file_idx == f_idx and local_t in local_range:
        #             self._val_global_index.append(g)
        #             break
        #     for f_idx, local_range in self._splits["test"]:
        #         if file_idx == f_idx and local_t in local_range:
        #             self._test_global_index.append(g)
        #             break
                
        for split_name, target_list in [
            ("train", self._train_global_index),
            ("val", self._val_global_index),
            ("test", self._test_global_index),
        ]:
            for file_idx, local_range in self._splits[split_name]:
                base = file_offsets[file_idx]
                # range is efficient; we just add offset
                for t in local_range:
                    target_list.append(base + t)

        # publish split indices
        self.split_indices = {
            "train": self._train_global_index,
            "val": self._val_global_index,
            "test": self._test_global_index,
        }

            # # store back cached statics for reuse by any future wrapper
            # self._static_cache[file_key] = dict(
            #     lat=single_ds.lat_np,
            #     lon=single_ds.lon_np,
            #     ocean_mask_2d=single_ds.static_vars_np["ocean_mask_2d"],
            # )

            # self.single_datasets.append(single_ds)
            # self._open_handles.append(ds)

        # nominal length (samples per epoch)

    def __len__(self):
        return self._length

    def __getitem__(self, idx):
        """
        Deterministic: no randomness here.
        Allows use with DistributedSampler and reproducible shuffling.
        """
        file_idx, local_idx = self._index[idx]
        ds_single = self.single_datasets[file_idx]
        return ds_single[local_idx]

    def __del__(self):
        try:
            for ds in self._open_handles:
                # xarray will close netcdf resources; safe for dask/zarr too
                ds.close()
        except Exception:
            pass
        
    @property
    def file_lengths(self) -> List[int]:
        """Length (number of samples) for each file."""
        return list(self._file_lengths)

    @property
    def index(self) -> List[Tuple[int, int]]:
        """Global (file_idx, local_idx) mapping for debugging/inspection."""
        return self._index
    
    def get_split(self, split_name: str) -> List[int]:
        """
        Return the list of global integer indices for a given split.
        Valid names: 'train', 'val', 'test'.
        """
        if split_name not in self.split_indices:
            raise ValueError(f"Unknown split_name '{split_name}'. Use one of {list(self.split_indices.keys())}.")
        return self.split_indices[split_name]

def main():
    cfg = XarrayConfig()
    data_path = '/pscratch/sd/g/gzhao27/OFM/data/combined_omip2_Omon_gr_v20190802_006201-012212.nc'

    # Open lazily with chunking for a single-file dataset
    ds = xr.open_dataset(data_path, decode_times=False)
    # Derive chunks and re-chunk
    time_name = _find_dim(ds, cfg.time_dim_candidates)
    lat_name  = _find_dim(ds, cfg.lat_dim_candidates)
    lon_name  = _find_dim(ds, cfg.lon_dim_candidates)
    level_name = _find_dim(ds, cfg.level_dim_candidates)
    # level_name = None
    # for cand in cfg.level_dim_candidates:
    #     if cand in ds.dims or cand in ds.coords:
    #         level_name = cand
    #         break
    ds = ds.chunk(_dataset_chunks(cfg, ds, time_name, lat_name, lon_name, level_name))

    xarraydata = XarrayNextStep(
        ds, cfg,
        external_stats_2d={}, external_stats_3d={},
        normalise_inputs=True, normalise_targets=True,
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
        normalise_inputs=True, normalise_targets=True,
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
