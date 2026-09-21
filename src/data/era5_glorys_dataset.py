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
from concurrent.futures import ThreadPoolExecutor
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

        # Exclude land from the loss by leaving NaN in the TARGETS (inputs are
        # always filled — the model cannot take NaN). See __getitem__ for the
        # full rationale. Default False preserves the historical behaviour of
        # every run up to and including oasis_d26_S_run01/global_step6500, whose
        # loss was computed over the whole grid, land included.
        self.mask_land_in_targets: bool = bool(
            getattr(cfg, "mask_land_in_targets", False)
        )

        # Restrict the sea-ice VELOCITY targets to the ice footprint (see
        # __getitem__). Requires mask_land_in_targets, since it works by leaving
        # NaN in the target for the loss to skip. Default False = legacy.
        # Sea-ice fields whose NaN in ice-free water means "zero", not "missing".
        # GLORYS writes NaN wherever there is no ice; for concentration and
        # thickness that is a physical zero, so mean-filling them is simply
        # wrong — it told the model that the ~79% of the ocean without ice has
        # the concentration of typical pack ice. usi/vsi are deliberately NOT in
        # this list: the velocity OF ice where no ice exists is undefined, not
        # zero (same category as land), and is handled by masking the loss.
        self.ice_zero_fill_vars = tuple(
            getattr(cfg, "ice_zero_fill_vars", ("siconc", "sithick")) or ()
        )
        # Ice-free water is filled with a physical zero in the INPUT only. The
        # target is left to mask_ice_velocity (ice velocity without ice has no
        # true value, so it must not be scored) -- but the input has to be SOME
        # number, and it must be the same number in every year. It is not, by
        # default: GLORYS stores ~0 over ice-free ocean before 2016 and NaN from
        # 2016 on, and the NaN branch mean-fills. Those agree only while the mean
        # is ~0; once usi/vsi carry ice-conditional stats (mean 0.0033, sigma
        # 0.102) they differ by 0.032 z-units across 84% of the ocean, and the
        # train years straddle the break while the val years do not.
        self.ice_zero_fill_input_vars = tuple(
            getattr(cfg, "ice_zero_fill_input_only_vars", ("usi", "vsi")) or ()
        )
        self.mask_ice_velocity: bool = bool(getattr(cfg, "mask_ice_velocity", False))
        self.ice_ref_var: str = str(getattr(cfg, "ice_ref_var", "siconc"))
        self.ice_velocity_vars = tuple(getattr(cfg, "ice_velocity_vars", ("usi", "vsi")))

        # Depth downsampling (memory lever — NOT lat/lon). Keep a subset of the
        # native depth levels so the 3D input tensor + patch-embedding shrink
        # proportionally. Defaults below keep all levels (no behaviour change).
        #   depth_indices : explicit list of depth indices to keep (wins if set)
        #   depth_stride  : keep every Nth level (range(0, L, stride))
        #   single_depth_stat : collapse per-depth 3D stats to one pooled
        #                       mean/std broadcast across the kept depths, so
        #                       normalisation is independent of which depths
        #                       are selected.
        self._depth_indices_cfg = getattr(cfg, "depth_indices", None)
        self._depth_stride: int = int(getattr(cfg, "depth_stride", 1) or 1)
        self._single_depth_stat: bool = bool(getattr(cfg, "single_depth_stat", False))

        # Concurrent reads: each sample reads ~21 GB fp32 from the zarr store.
        # Sequential per-variable reads run at ~1 GB/s (~21 s/sample) because each
        # 1-timestep chunk file is stripe_count=1 (one OST). Reading the variables
        # in parallel threads spreads the load across OSTs and hits ~4 GB/s
        # (~5.5 s/sample). zstd decompression + Lustre read both release the GIL,
        # so threads parallelize well. 0/1 => sequential (legacy behaviour).
        self._num_read_threads: int = int(getattr(cfg, "num_read_threads", 8) or 0)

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
        self._load_masks(ocean_mask_2d_path, ocean_mask_3d_path)

        # --- Open all zarrs lazily; probe first for dimension/variable metadata ---
        self._zarr_stores: List[xr.Dataset] = [
            xr.open_zarr(p) for p in self.zarr_paths
        ]
        probe = self._zarr_stores[0]

        self._lat_name:   str = _find_dim(probe, cfg.lat_dim_candidates)
        self._lon_name:   str = _find_dim(probe, cfg.lon_dim_candidates)
        self._time_name:  str = _find_dim(probe, cfg.time_dim_candidates)
        self._depth_name: str = _find_dim(probe, cfg.level_dim_candidates)

        # Identify which configured vars are actually present
        present_2d, missing_2d = _partition_vars(probe, cfg.var_2d_names)
        present_3d, missing_3d = _partition_vars(probe, cfg.var_3d_names)
        if missing_2d:
            print(f"[Era5GlorysDataset] WARNING: 2D vars absent: {missing_2d}")
        if missing_3d:
            print(f"[Era5GlorysDataset] WARNING: 3D vars absent: {missing_3d}")
        self.var_2d_names: Tuple[str, ...] = present_2d
        self.var_3d_names: Tuple[str, ...] = present_3d

        # --- Resolve depth subsampling indices against the native depth axis ---
        depth_vals = probe[self._depth_name].values
        n_depth_full = int(len(depth_vals))
        if self._depth_indices_cfg is not None:
            depth_idx = [int(i) for i in self._depth_indices_cfg]
            if any(i < 0 or i >= n_depth_full for i in depth_idx):
                raise ValueError(
                    f"depth_indices {depth_idx} out of range for {n_depth_full} levels."
                )
        elif self._depth_stride > 1:
            depth_idx = list(range(0, n_depth_full, self._depth_stride))
        else:
            depth_idx = list(range(n_depth_full))
        self._depth_idx = np.asarray(depth_idx, dtype=np.int64)
        if len(self._depth_idx) != n_depth_full:
            print(
                f"[Era5GlorysDataset] depth downsample: {n_depth_full} -> "
                f"{len(self._depth_idx)} levels (indices {depth_idx})"
            )

        # Subset the per-depth 3D stats to the kept levels (do not mutate the
        # shared singleton). Optionally collapse to one pooled stat per var.
        self.stats_3d = self._subset_stats_3d(
            Era5GlorysZarrDataset._shared_stats_3d, self._depth_idx
        )

        # Depth levels used as Aurora atmos_levels (subset to kept depths)
        self.levels: Tuple[float, ...] = tuple(
            float(v) for v in depth_vals[self._depth_idx]
        )

        # Coordinate arrays (coarsening not applied — zarr already at final resolution)
        self._lon_roll: int = 0
        self._lat_flip: bool = False
        self.lat_np, self.lon_np = self._get_coords(probe)

        # Align masks to the same spatial convention
        raw_mask_2d = Era5GlorysZarrDataset._shared_mask_2d  # (H, W)
        raw_mask_3d = Era5GlorysZarrDataset._shared_mask_3d  # (L, H, W)
        # Subset the static 3D mask to the kept depths so it aligns with the
        # depth-downsampled 3D data (used for masking + 3D-mask encoding).
        raw_mask_3d = raw_mask_3d[torch.from_numpy(self._depth_idx)]
        self.ocean_mask_2d = self._apply_spatial_transform_2d(raw_mask_2d.float().numpy()).unsqueeze(0)
        self.ocean_mask_3d = self._apply_spatial_transform_2d(raw_mask_3d.float().numpy())

        # Static variables fed to the model as input channels. Use the SAME
        # spatial orientation as the data (lat-flip + lon-roll already applied via
        # self.ocean_mask_2d / self.ocean_mask_3d) so the static land mask aligns
        # with the surf/atmos fields — the raw-orientation mask would be flipped/
        # rolled relative to the data and point at the wrong grid cells.
        self.static_vars_np: Dict[str, np.ndarray] = {
            "ocean_mask_2d": self.ocean_mask_2d.squeeze(0).numpy().astype(np.float32)  # (H, W)
        }
        # OASIS-only: optionally feed the depth-subset 3D ocean mask as a 3D static
        # variable. The OASIS encoder routes rank-5 statics (B,T,L,H,W after the
        # model inserts B,T) to the atmospheric levels. Shape here is (L, H, W).
        _static3d_names = tuple(getattr(self.cfg, "static3d_names", ()) or ())
        if "ocean_mask_3d" in _static3d_names:
            self.static_vars_np["ocean_mask_3d"] = self.ocean_mask_3d.numpy().astype(np.float32)  # (L, H, W)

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

    def _subset_stats_3d(self, stats_3d: Dict, depth_idx: np.ndarray) -> Dict:
        """Return a new stats_3d dict with per-depth mean/std subset to
        *depth_idx*. If single_depth_stat is set, collapse each variable's
        per-depth stats to one pooled (mean, std) broadcast across the kept
        depths — making normalisation independent of the chosen depths."""
        out: Dict = {}
        for var, ms in stats_3d.items():
            m = np.asarray(ms["mean"], dtype=np.float64)[depth_idx]
            s = np.asarray(ms["std"],  dtype=np.float64)[depth_idx]
            if self._single_depth_stat:
                gm = float(m.mean())
                # Pooled variance across depths (within + between depth means).
                gv = float(np.mean(s ** 2 + m ** 2) - gm ** 2)
                gs = float(np.sqrt(max(gv, EPS)))
                m = np.full(len(depth_idx), gm, dtype=np.float64)
                s = np.full(len(depth_idx), gs, dtype=np.float64)
            out[var] = {"mean": m.astype(np.float32), "std": s.astype(np.float32)}
        return out

    @classmethod
    def _load_masks(cls, mask_2d_path: str, mask_3d_path: str) -> None:
        if cls._shared_mask_2d is None:
            ds = xr.open_dataset(mask_2d_path)
            var = next(iter(ds.data_vars))
            cls._shared_mask_2d = torch.from_numpy(ds[var].values.astype(bool))
            ds.close()
        if cls._shared_mask_3d is None:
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
            {
                self._time_name: slice(t_start, t_start + n_frames),
                self._depth_name: self._depth_idx,
            }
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

    def _fill_ice_free_zero(self, arr: np.ndarray) -> np.ndarray:
        """Set NaN over OCEAN to a physical 0, leaving land NaN.

        Must run BEFORE the land mask and normalisation: afterwards the two
        kinds of NaN are indistinguishable, and the mean-fill would turn
        ice-free water into "average pack ice". Land is left alone — there the
        value really is undefined, and the neutral mean-fill is correct (a
        sharp value at the coastline would inject a spurious gradient into the
        patch-embedding convolution, which is exactly what neutral fill avoids).
        """
        ocean = self.ocean_mask_2d.bool().numpy()          # (1, H, W)
        return np.where(~np.isfinite(arr) & ocean, 0.0, arr)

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
    def _norm_2d(x: torch.Tensor, mean: float, std: float,
                 fill_nan: bool = True) -> torch.Tensor:
        m = torch.as_tensor(mean, dtype=x.dtype).view(1, 1, 1, 1)
        s = torch.as_tensor(max(float(std), EPS), dtype=x.dtype).view(1, 1, 1, 1)
        if fill_nan:
            x = torch.where(torch.isfinite(x), x, m)
        return (x - m) / s

    @staticmethod
    def _norm_3d(x: torch.Tensor, mean_l: np.ndarray, std_l: np.ndarray,
                 fill_nan: bool = True) -> torch.Tensor:
        m = torch.from_numpy(mean_l).to(x.dtype).view(1, 1, -1, 1, 1)
        s = torch.from_numpy(np.maximum(std_l, EPS)).to(x.dtype).view(1, 1, -1, 1, 1)
        if fill_nan:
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

        # Per-variable pipeline (load -> mask -> normalise), one call per variable.
        # Returns (var, input_tensor, target_tensor). Keeping the whole pipeline in
        # one worker lets us run all variables concurrently (the read dominates and
        # is the parallelism win); the read is the GIL-releasing, OST-bound part.
        # Inputs ALWAYS keep the NaN-fill: the model cannot consume NaN (it would
        # propagate through the whole forward pass). Targets keep NaN when
        # `mask_land_in_targets` is set, so the land points stay invisible to
        # `mse_ignore_nan`/`rel_mse_ignore_nan` and the loss is computed on ocean
        # only. Without it the fill turns land into a constant 0 that IS finite,
        # the "ignore_nan" masking silently becomes a no-op, and ~43% of the 3D
        # loss budget is spent learning to emit 0 over land.
        fill_tgt_nan = not self.mask_land_in_targets

        # Sea-ice VELOCITY needs the ICE mask, not the ocean mask: the velocity of
        # ice where there is no ice is undefined, the same category as land. Take
        # the footprint from the reference variable's own NaN pattern at the TARGET
        # step, so it moves with the ice edge and no threshold is invented.
        #
        # Applied to `ice_velocity_vars` ONLY, i.e. usi/vsi. siconc/sithick are
        # zero-filled just below — ice-free water is a physical zero for them, not
        # missing data — so they stay finite and are scored over the whole ocean.
        # (Corrected 2026-09-21: this comment used to say all four ice variables
        # end up masked identically. They do not.)
        #
        # NB the justification is the undefined-ness, NOT the size of the loss term.
        # Measured 2026-08-23: ice-free water is 0 at BOTH t and t+1, so it adds
        # nothing to the tendency numerator and shrinks the denominator by the same
        # factor — the normalised loss is nearly identical either way (usi 0.84
        # ice-masked vs 0.76 whole-ocean; vsi 1.24 vs 1.08), and 100% of the
        # whole-ocean tendency variance comes from the ~18% of points with ice.
        want_ice_mask = self.mask_ice_velocity and self.mask_land_in_targets
        ice_nan = {}

        def _proc_2d(var: str):
            raw_i = self._load_2d_window(store, inp_t_start, self.history, var)
            raw_t = self._load_2d_window(store, tgt_t_start, 1, var)
            if want_ice_mask and var == self.ice_ref_var:
                # Capture the ice footprint from the RAW target, before either
                # the ice-free zero fill or normalisation — both erase exactly
                # the NaNs that mark the ice edge. (The reference variable is
                # siconc, which is itself zero-filled below, so capturing after
                # the fill would silently degrade this to a land mask and the
                # ice-velocity masking would quietly stop working.)
                ice_nan["mask"] = torch.from_numpy(~np.isfinite(raw_t))
            if var in self.ice_zero_fill_vars:
                raw_i = self._fill_ice_free_zero(raw_i)
                raw_t = self._fill_ice_free_zero(raw_t)
            elif var in self.ice_zero_fill_input_vars:
                # Input only -- the target keeps its NaN so the ice mask can drop it.
                raw_i = self._fill_ice_free_zero(raw_i)
            inp = self._apply_mask_2d(raw_i)
            tgt = self._apply_mask_2d(raw_t)
            if self.normalise_inputs:
                inp = self._norm_2d(inp, self.stats_2d[var]["mean"], self.stats_2d[var]["std"])
            if self.normalise_targets:
                tgt = self._norm_2d(tgt, self.stats_2d[var]["mean"], self.stats_2d[var]["std"],
                                    fill_nan=fill_tgt_nan)
            return var, inp, tgt

        def _proc_3d(var: str):
            inp = self._apply_mask_3d(self._load_3d_window(store, inp_t_start, self.history, var))
            tgt = self._apply_mask_3d(self._load_3d_window(store, tgt_t_start, 1, var))
            if self.normalise_inputs:
                inp = self._norm_3d(inp, self.stats_3d[var]["mean"], self.stats_3d[var]["std"])
            if self.normalise_targets:
                tgt = self._norm_3d(tgt, self.stats_3d[var]["mean"], self.stats_3d[var]["std"],
                                    fill_nan=fill_tgt_nan)
            return var, inp, tgt

        tasks = [(_proc_2d, v) for v in self.var_2d_names] + \
                [(_proc_3d, v) for v in self.var_3d_names]

        if self._num_read_threads and self._num_read_threads > 1:
            with ThreadPoolExecutor(max_workers=self._num_read_threads) as ex:
                results = list(ex.map(lambda t: t[0](t[1]), tasks))
        else:
            results = [fn(v) for fn, v in tasks]

        if want_ice_mask and "mask" in ice_nan:
            for _v, _i, _t in results:
                if _v in self.ice_velocity_vars:
                    _t.masked_fill_(ice_nan["mask"], float("nan"))

        var_2d_in:  Dict[str, torch.Tensor] = {}
        var_2d_tgt: Dict[str, torch.Tensor] = {}
        var_3d_in:  Dict[str, torch.Tensor] = {}
        var_3d_tgt: Dict[str, torch.Tensor] = {}
        n2d = set(self.var_2d_names)
        for var, inp, tgt in results:
            if var in n2d:
                var_2d_in[var], var_2d_tgt[var] = inp, tgt
            else:
                var_3d_in[var], var_3d_tgt[var] = inp, tgt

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
