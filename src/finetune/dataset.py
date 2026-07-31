from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset, Subset

from src.data.dataset import XarrayNextStepFromPath, _to_f32_numpy, build_multi_file_index
from src.models.oasis import Batch, Metadata

from .config import FineTuningTaskConfig, RegionSpec


_INPUT_MASK_KIND = {
    "tos": "ocean",
    "uas": "geographic",
    "vas": "geographic",
    "psl": "geographic",
    "pr": "geographic",
}


def _as_task_xcfg(xcfg: Any, task_cfg: FineTuningTaskConfig):
    cfg_dict = OmegaConf.to_container(xcfg, resolve=True)
    var_2d_names = list(dict.fromkeys(list(task_cfg.input_variables) + [task_cfg.target_variable]))
    cfg_dict["var_2d_names"] = var_2d_names
    cfg_dict["input_var_2d_names"] = list(task_cfg.input_variables)
    cfg_dict["target_var_2d_names"] = [task_cfg.target_variable]
    cfg_dict["var_3d_names"] = []
    cfg_dict["input_var_3d_names"] = []
    cfg_dict["target_var_3d_names"] = []
    cfg_dict["static_names"] = []
    cfg_dict["static3d_names"] = []
    cfg_dict["history"] = int(task_cfg.history)
    cfg_dict["horizon"] = int(task_cfg.horizon)
    return OmegaConf.create(cfg_dict)


def _region_indices(latitudes: np.ndarray, longitudes: np.ndarray, region: RegionSpec) -> tuple[np.ndarray, np.ndarray]:
    latitudes = np.asarray(latitudes, dtype=np.float32)
    longitudes = np.asarray(longitudes, dtype=np.float32)
    if region.global_region:
        return np.arange(latitudes.shape[0]), np.arange(longitudes.shape[0])

    lat_mask = (latitudes >= region.latitude_min - 1e-6) & (latitudes <= region.latitude_max + 1e-6)
    lon_mask = (longitudes >= region.longitude_min - 1e-6) & (longitudes <= region.longitude_max + 1e-6)
    lat_idx = np.where(lat_mask)[0]
    lon_idx = np.where(lon_mask)[0]
    if lat_idx.size == 0 or lon_idx.size == 0:
        raise ValueError(
            "Requested region does not intersect dataset grid: "
            f"lat=[{region.latitude_min}, {region.latitude_max}], "
            f"lon=[{region.longitude_min}, {region.longitude_max}]"
        )
    return lat_idx, lon_idx


def _slice_region(array: torch.Tensor, lat_idx: np.ndarray, lon_idx: np.ndarray) -> torch.Tensor:
    lat_index = torch.as_tensor(lat_idx, dtype=torch.long)
    lon_index = torch.as_tensor(lon_idx, dtype=torch.long)
    return array.index_select(-2, lat_index).index_select(-1, lon_index)


@dataclass
class _SampleMetadata:
    input_time: Any
    target_times: list[Any]


class RegionalFineTuneDataset(XarrayNextStepFromPath):
    def __init__(self, data_path: str, xcfg: Any, task_cfg: FineTuningTaskConfig):
        self.task_cfg = task_cfg
        self.base_xcfg = xcfg
        task_xcfg = _as_task_xcfg(xcfg, task_cfg)
        super().__init__(
            data_path=data_path,
            cfg=task_xcfg,
            external_stats_path=str(task_xcfg.external_stats_path),
            ocean_mask_2d_path=str(task_xcfg.ocean_mask_2d_path),
            ocean_mask_3d_path=str(task_xcfg.ocean_mask_3d_path),
            land_mask_2d_path=getattr(task_xcfg, "land_mask_2d_path", None),
            land_mask_3d_path=getattr(task_xcfg, "land_mask_3d_path", None),
            atmosphere_mask_2d_path=getattr(task_xcfg, "atmosphere_mask_2d_path", None),
            atmosphere_mask_3d_path=getattr(task_xcfg, "atmosphere_mask_3d_path", None),
            normalise_inputs=bool(getattr(task_xcfg, "normalise_inputs", True)),
            normalise_targets=bool(getattr(task_xcfg, "normalise_targets", True)),
        )
        self.input_lat_idx, self.input_lon_idx = _region_indices(self.lat_np, self.lon_np, task_cfg.input_region)
        self.target_lat_idx, self.target_lon_idx = _region_indices(self.lat_np, self.lon_np, task_cfg.target_region)
        self.input_latitudes = torch.from_numpy(self.lat_np[self.input_lat_idx].copy())
        self.input_longitudes = torch.from_numpy(self.lon_np[self.input_lon_idx].copy())
        self.target_latitudes = torch.from_numpy(self.lat_np[self.target_lat_idx].copy())
        self.target_longitudes = torch.from_numpy(self.lon_np[self.target_lon_idx].copy())

    def _slice_raw_2d(self, name: str, time_indices: list[int]) -> torch.Tensor:
        da = self.ds[name].isel({self.time_name: time_indices}).transpose(self.time_name, self.lat_name, self.lon_name)
        return torch.from_numpy(_to_f32_numpy(da.data))

    def _mask_for_mode(self, mask_mode: str, lat_idx: np.ndarray, lon_idx: np.ndarray) -> torch.Tensor:
        if mask_mode == "geographic":
            return torch.ones((len(lat_idx), len(lon_idx)), dtype=torch.bool)
        if mask_mode == "ocean":
            base = self.ocean_mask_2d
        elif mask_mode == "land":
            if self.land_mask_2d is None:
                raise ValueError(f"Task '{self.task_cfg.name}' requested land mask but no land_mask_2d is configured.")
            base = self.land_mask_2d
        else:
            raise ValueError(f"Unsupported mask mode: {mask_mode}")
        mask = torch.as_tensor(base.values if hasattr(base, "values") else base, dtype=torch.bool)
        return _slice_region(mask, lat_idx, lon_idx)

    def _build_input_variable(self, name: str, time_indices: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self._slice_raw_2d(name, time_indices)
        raw = _slice_region(raw, self.input_lat_idx, self.input_lon_idx)
        mask2d = self._mask_for_mode(_INPUT_MASK_KIND.get(name, "geographic"), self.input_lat_idx, self.input_lon_idx)
        mask = mask2d.unsqueeze(0).expand(raw.shape[0], -1, -1)
        stats = self.stats_2d.get(name, {"mean": 0.0, "std": 1.0})
        if self.normalise_inputs:
            normalised = self._fill_and_norm_2d(raw.unsqueeze(0), stats["mean"], stats["std"]).squeeze(0)
        else:
            mean = torch.as_tensor(stats["mean"], dtype=raw.dtype, device=raw.device)
            normalised = torch.where(torch.isfinite(raw), raw, mean)
        filled = torch.where(mask, normalised, torch.zeros_like(normalised))
        return filled, mask

    def _build_target(self, time_indices: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self._slice_raw_2d(self.task_cfg.target_variable, time_indices)
        raw = _slice_region(raw, self.target_lat_idx, self.target_lon_idx)
        mask2d = self._mask_for_mode(self.task_cfg.target_mask, self.target_lat_idx, self.target_lon_idx)
        finite_mask = torch.isfinite(raw)
        mask = mask2d.unsqueeze(0).expand(raw.shape[0], -1, -1) & finite_mask
        stats = self.stats_2d.get(self.task_cfg.target_variable, {"mean": 0.0, "std": 1.0})
        if self.normalise_targets:
            normalised = self._fill_and_norm_2d(raw.unsqueeze(0), stats["mean"], stats["std"]).squeeze(0)
        else:
            mean = torch.as_tensor(stats["mean"], dtype=raw.dtype, device=raw.device)
            normalised = torch.where(torch.isfinite(raw), raw, mean)
        filled = torch.where(mask, normalised, torch.zeros_like(normalised))
        return filled.unsqueeze(1), mask.unsqueeze(1)

    def __getitem__(self, index: int) -> dict[str, Any]:
        center = index + self.start
        input_indices = list(range(center - (self.task_cfg.history - 1), center + 1, self.cfg.step))
        target_indices = list(range(center + 1, center + self.task_cfg.horizon + 1))

        surf_vars: dict[str, torch.Tensor] = {}
        surf_masks: dict[str, torch.Tensor] = {}
        for name in self.task_cfg.input_variables:
            surf_vars[name], surf_masks[name] = self._build_input_variable(name, input_indices)

        metadata = _SampleMetadata(
            input_time=self.ds[self.time_name].isel({self.time_name: center}).item(),
            target_times=[self.ds[self.time_name].isel({self.time_name: target_idx}).item() for target_idx in target_indices],
        )
        targets, target_mask = self._build_target(target_indices)
        return {
            "inputs": {
                "surf_vars": surf_vars,
                "surf_masks": surf_masks,
                "static_vars": {},
                "metadata": metadata,
                "latitudes": self.input_latitudes,
                "longitudes": self.input_longitudes,
            },
            "targets": targets,
            "target_mask": target_mask,
            "input_times": [self.ds[self.time_name].isel({self.time_name: time_idx}).item() for time_idx in input_indices],
            "target_times": metadata.target_times,
            "target_latitudes": self.target_latitudes,
            "target_longitudes": self.target_longitudes,
            "task_name": self.task_cfg.name,
            "target_variable": self.task_cfg.target_variable,
        }


def _collate_finetune_batch(samples: list[dict[str, Any]]) -> dict[str, Any]:
    input_names = tuple(samples[0]["inputs"]["surf_vars"].keys())
    surf_vars = {
        name: torch.stack([sample["inputs"]["surf_vars"][name] for sample in samples], dim=0)
        for name in input_names
    }
    surf_masks = {
        name: torch.stack([sample["inputs"]["surf_masks"][name] for sample in samples], dim=0)
        for name in input_names
    }
    inputs = Batch(
        surf_vars=surf_vars,
        static_vars={},
        atmos_vars={},
        metadata=Metadata(
            lat=samples[0]["inputs"]["latitudes"],
            lon=samples[0]["inputs"]["longitudes"],
            time=tuple(sample["inputs"]["metadata"].input_time for sample in samples),
            atmos_levels=tuple(),
        ),
        surf_masks=surf_masks,
        atmos_masks={},
    )
    return {
        "inputs": inputs,
        "targets": torch.stack([sample["targets"] for sample in samples], dim=0),
        "target_mask": torch.stack([sample["target_mask"] for sample in samples], dim=0),
        "input_times": [sample["input_times"] for sample in samples],
        "target_times": [sample["target_times"] for sample in samples],
        "target_latitudes": samples[0]["target_latitudes"],
        "target_longitudes": samples[0]["target_longitudes"],
        "task_name": samples[0]["task_name"],
        "target_variable": samples[0]["target_variable"],
    }


class RegionalFineTuneMultiDataset(Dataset):
    def __init__(self, file_paths: list[str], xcfg: Any, task_cfg: FineTuningTaskConfig):
        self.file_paths = list(file_paths)
        self.single_datasets = [RegionalFineTuneDataset(path, xcfg, task_cfg) for path in self.file_paths]
        self.file_lengths = [len(dataset) for dataset in self.single_datasets]
        self._index = build_multi_file_index(self.file_lengths)

        train_frac = float(getattr(xcfg, "train_frac", 1.0))
        val_frac = float(getattr(xcfg, "val_frac", 0.0))
        self.split_indices = {"train": [], "val": [], "test": []}
        running = 0
        for file_idx, length in enumerate(self.file_lengths):
            train_count = int(length * train_frac)
            val_count = int(length * val_frac)
            self.split_indices["train"].extend(range(running, running + train_count))
            self.split_indices["val"].extend(range(running + train_count, running + train_count + val_count))
            self.split_indices["test"].extend(range(running + train_count + val_count, running + length))
            running += length

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, index: int) -> dict[str, Any]:
        file_idx, local_idx = self._index[index]
        return self.single_datasets[file_idx][local_idx]

    def get_split(self, split_name: str) -> list[int]:
        return list(self.split_indices[split_name])


def build_finetune_dataloaders(
    file_paths: list[str],
    xcfg: Any,
    task_cfg: FineTuningTaskConfig,
    batch_size: int,
    num_workers: int,
) -> tuple[dict[str, DataLoader], RegionalFineTuneMultiDataset]:
    dataset = RegionalFineTuneMultiDataset(file_paths, xcfg, task_cfg)
    train_subset = Subset(dataset, dataset.get_split("train"))
    val_subset = Subset(dataset, dataset.get_split("val"))
    test_subset = Subset(dataset, dataset.get_split("test"))
    loaders = {
        "train": DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=_collate_finetune_batch),
        "val": DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=_collate_finetune_batch),
        "test": DataLoader(test_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=_collate_finetune_batch),
    }
    return loaders, dataset