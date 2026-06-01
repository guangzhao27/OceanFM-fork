"""
Instrumented version of GlorysFileSequenceDataset for profiling bottlenecks.

Adds timing markers to measure:
- Per-variable load times (2D vs 3D)
- Coarsening time
- Masking time
- Normalization time
- File I/O overhead
"""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np
import torch
from src.data.glorys_dataset import GlorysFileSequenceDataset


class GlorysFileSequenceDatasetInstrumented(GlorysFileSequenceDataset):
    """
    Instrumented subclass that logs timing breakdown for each __getitem__ call.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.timing_stats: Dict[str, List[float]] = {
            "total": [],
            "var_2d_load": [],
            "var_3d_load": [],
            "var_2d_norm": [],
            "var_3d_norm": [],
            "time_metadata": [],
            "other": [],
        }

    def __getitem__(self, i: int) -> Tuple[dict, dict]:
        """
        Instrumented version of __getitem__ with detailed timing breakdown.
        """
        t0_total = time.perf_counter()

        inp_paths = [self.file_list[i + t] for t in range(self.history)]
        tgt_paths = [self.file_list[i + self.history + self.horizon - 1]]

        # --- Load 2D variables ---
        t0_2d = time.perf_counter()
        var_2d_in = {k: self._stack_and_mask_2d(inp_paths, k) for k in self.var_2d_names}
        var_2d_tgt = {k: self._stack_and_mask_2d(tgt_paths, k) for k in self.var_2d_names}
        t_2d_load = time.perf_counter() - t0_2d

        # --- Load 3D variables ---
        t0_3d = time.perf_counter()
        var_3d_in = {k: self._stack_and_mask_3d(inp_paths, k) for k in self.var_3d_names}
        var_3d_tgt = {k: self._stack_and_mask_3d(tgt_paths, k) for k in self.var_3d_names}
        t_3d_load = time.perf_counter() - t0_3d

        # --- Normalize 2D variables ---
        t0_2d_norm = time.perf_counter()
        if self.normalise_inputs:
            for k in list(var_2d_in):
                var_2d_in[k] = self._fill_and_norm_2d(
                    var_2d_in[k], self.stats_2d[k]["mean"], self.stats_2d[k]["std"]
                )
        if self.normalise_targets:
            for k in list(var_2d_tgt):
                var_2d_tgt[k] = self._fill_and_norm_2d(
                    var_2d_tgt[k], self.stats_2d[k]["mean"], self.stats_2d[k]["std"]
                )
        t_2d_norm = time.perf_counter() - t0_2d_norm

        # --- Normalize 3D variables ---
        t0_3d_norm = time.perf_counter()
        if self.normalise_inputs:
            for k in list(var_3d_in):
                var_3d_in[k] = self._fill_and_norm_3d(
                    var_3d_in[k],
                    self.stats_3d[k]["mean"],
                    self.stats_3d[k]["std"],
                )
        if self.normalise_targets:
            for k in list(var_3d_tgt):
                var_3d_tgt[k] = self._fill_and_norm_3d(
                    var_3d_tgt[k],
                    self.stats_3d[k]["mean"],
                    self.stats_3d[k]["std"],
                )
        t_3d_norm = time.perf_counter() - t0_3d_norm

        # --- Time metadata ---
        t0_time = time.perf_counter()
        time_inp = self._time_to_days_since_1958(inp_paths[-1])
        time_tgt = self._time_to_days_since_1958(tgt_paths[-1])
        t_time = time.perf_counter() - t0_time

        # --- Other (coordinates, static vars, dict construction) ---
        t0_other = time.perf_counter()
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
        t_other = time.perf_counter() - t0_other

        t_total = time.perf_counter() - t0_total

        # Record timing
        self.timing_stats["total"].append(t_total)
        self.timing_stats["var_2d_load"].append(t_2d_load)
        self.timing_stats["var_3d_load"].append(t_3d_load)
        self.timing_stats["var_2d_norm"].append(t_2d_norm)
        self.timing_stats["var_3d_norm"].append(t_3d_norm)
        self.timing_stats["time_metadata"].append(t_time)
        self.timing_stats["other"].append(t_other)

        return inp, tgt

    def report_timing(self):
        """Print a summary of timing statistics."""
        print("\n" + "=" * 80)
        print("TIMING BREAKDOWN")
        print("=" * 80)
        print(f"Samples processed: {len(self.timing_stats['total'])}")
        print()
        for key in [
            "total",
            "var_2d_load",
            "var_3d_load",
            "var_2d_norm",
            "var_3d_norm",
            "time_metadata",
            "other",
        ]:
            times = self.timing_stats[key]
            if times:
                mean = np.mean(times)
                std = np.std(times)
                min_t = np.min(times)
                max_t = np.max(times)
                print(
                    f"{key:20s}: mean={mean*1000:7.2f}ms ± {std*1000:6.2f}ms "
                    f"[min={min_t*1000:6.2f}ms, max={max_t*1000:6.2f}ms]"
                )
        print("=" * 80)
        print()
