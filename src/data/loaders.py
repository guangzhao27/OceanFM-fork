from typing import Dict, Tuple, List, Optional
import math
from src.models.oasis import Batch, Metadata
import glob as _glob
import os as _os
import torch
from datetime import datetime, timedelta, timezone
from torch.utils.data import Dataset, DataLoader, Subset
from .dataset import XarrayNextStep, MultiXarrayNextStep, open_xarray, XarrayNextStepFromPath
from configs.xarray_config import XarrayConfig
import xarray as xr
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
from src.data.vertical_packing import (
    PACKED_LEVEL_COORDS,
    PACKED_LEVEL_COUNT,
    validate_packed_tensor,
)

_collate_debug_printed = False


class ResumableDistributedSampler(DistributedSampler):
    """Distributed sampler with a per-epoch batch start offset.

    This allows resumed runs to jump directly to the first unseen batch
    without materializing earlier batches in the DataLoader loop.
    """

    def __init__(self, *args, batch_size: int, **kwargs):
        super().__init__(*args, **kwargs)
        self._batch_size = max(1, int(batch_size))
        self._start_batch_idx = 0

    def set_start_batch_idx(self, start_batch_idx: int) -> None:
        self._start_batch_idx = max(0, int(start_batch_idx))

    def __iter__(self):
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(len(self.dataset), generator=g).tolist()
        else:
            indices = list(range(len(self.dataset)))

        if not self.drop_last:
            padding_size = self.total_size - len(indices)
            if padding_size <= len(indices):
                indices += indices[:padding_size]
            else:
                repeats = int(math.ceil(padding_size / max(1, len(indices))))
                indices += (indices * repeats)[:padding_size]
        else:
            indices = indices[:self.total_size]

        indices = indices[self.rank:self.total_size:self.num_replicas]

        start_item_idx = self._start_batch_idx * self._batch_size
        if start_item_idx >= len(indices):
            return iter([])
        if start_item_idx > 0:
            indices = indices[start_item_idx:]

        return iter(indices)

    def __len__(self):
        start_item_idx = self._start_batch_idx * self._batch_size
        return max(0, int(self.num_samples) - int(start_item_idx))

def collate_xarray_aurora(batch: List[Tuple[dict, dict]]) -> Tuple[Batch, Batch]:
    def stack_side(side_dicts: List[dict]) -> Batch:
        global _collate_debug_printed
        # stack each tensor along batch dim; assume same keys per sample
        # 1) surf / atmos
        def stack_var_dict(list_of_var_dicts: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
            keys = list(list_of_var_dicts[0].keys())
            out = {}
            for k in keys:
                tensors = [d[k] for d in list_of_var_dicts]
                out[k] = torch.cat(tensors, dim=0)  # concat B
            return out

        surf_stacked  = stack_var_dict([d["var_2ds"]  for d in side_dicts])
        surf_masks_stacked = stack_var_dict([d["var_2d_masks"] for d in side_dicts])
        atmos_stacked = stack_var_dict([d["var_3ds"] for d in side_dicts])
        atmos_masks_stacked = stack_var_dict([d["var_3d_masks"] for d in side_dicts])
        static_vars   = side_dicts[0]["static_vars"]    # identical across batch

        for name, tensor in surf_stacked.items():
            mask = surf_masks_stacked[name]
            if mask.shape != tensor.shape:
                raise ValueError(
                    f"Surface mask '{name}' must match tensor shape; "
                    f"mask={tuple(mask.shape)}, tensor={tuple(tensor.shape)}."
                )
            if mask.dtype != torch.bool:
                raise ValueError(f"Surface mask '{name}' must be boolean.")
            if not torch.isfinite(tensor).all():
                raise ValueError(f"Surface tensor '{name}' contains NaN or Inf after preprocessing.")

        for name, tensor in atmos_stacked.items():
            mask = atmos_masks_stacked[name]
            if tensor.dim() != 5:
                raise ValueError(
                    f"Packed 3D tensor '{name}' must be 5D (B,T,C,H,W); got shape {tuple(tensor.shape)}"
                )
            if int(tensor.shape[2]) != PACKED_LEVEL_COUNT:
                raise ValueError(
                    f"Packed 3D tensor '{name}' must have C={PACKED_LEVEL_COUNT}; got C={int(tensor.shape[2])}."
                )
            if mask.shape != tensor.shape:
                raise ValueError(
                    f"Packed 3D mask '{name}' must match tensor shape; "
                    f"mask={tuple(mask.shape)}, tensor={tuple(tensor.shape)}."
                )
            if mask.dtype != torch.bool:
                raise ValueError(f"Packed 3D mask '{name}' must be boolean.")
            validate_packed_tensor(tensor, name, mask=mask)
        
        
        # change time of days to datetime objects
        times = []
        for d in side_dicts:
            days = d["metadata"]["time"][0]
            t = timedelta(days=days) + datetime(1958, 1, 1, tzinfo=timezone.utc)
            times.append(t)

        lat = side_dicts[0]["metadata"]["lat"]
        lon = side_dicts[0]["metadata"]["lon"]
        levels = PACKED_LEVEL_COORDS

        if not _collate_debug_printed:
            rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
            if rank == 0:
                atmos_channel_sizes = {
                    k: int(v.shape[2]) if v.dim() >= 3 else -1
                    for k, v in atmos_stacked.items()
                }
                print(
                    "[collate_xarray_aurora] levels="
                    f"{levels} | atmos_channel_sizes={atmos_channel_sizes}"
                )
            _collate_debug_printed = True

        meta = Metadata(
            lat=lat,
            lon=lon,
            time=tuple(times),               
            atmos_levels=levels,
            packed_3d_pre_normalised=True,
        )
        batch_obj = Batch(
            surf_vars=surf_stacked,
            atmos_vars=atmos_stacked,
            static_vars=static_vars,
            metadata=meta,
        )
        # Temporary side channel for smoke tests while Aurora path remains unchanged.
        batch_obj.surf_masks = surf_masks_stacked
        batch_obj.atmos_masks = atmos_masks_stacked
        return batch_obj

    ins  = [b[0] for b in batch]
    tgts = [b[1] for b in batch]
    return stack_side(ins), stack_side(tgts)

# --------- split dataset ---------
def build_train_val_test_from_xarray(
    path: Optional[str] = None,
    xcfg: XarrayConfig = XarrayConfig(),
    train_ratio: float = 0.03,
    val_ratio: float = 0.15,
    external_stats_2d: Optional[Dict[str, Tuple[float, float]]] = None,
    external_stats_3d: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Dict[str, Dataset]:
    
    # Load the full dataset
    ds = open_xarray(path, decode_times=False, lat_ascending=False)
    
    # Get total time steps
    total_time_steps = len(ds.time)
    
    # Calculate split indices (continuous chunks)
    train_end = int(total_time_steps * train_ratio)
    val_end = train_end + int(total_time_steps * val_ratio)
    
    # Split dataset into three continuous time chunks
    train_ds = ds.isel(time=slice(0, train_end))
    val_ds = ds.isel(time=slice(train_end, val_end))
    test_ds = ds.isel(time=slice(val_end, None))
    
    print(f"Dataset split:")
    print(f"  Train: {len(train_ds.time)} time steps (indices 0-{train_end-1})")
    print(f"  Val:   {len(val_ds.time)} time steps (indices {train_end}-{val_end-1})")
    print(f"  Test:  {len(test_ds.time)} time steps (indices {val_end}-{total_time_steps-1})")
    
    # Create datasets
    train_dataset = XarrayNextStep(
        train_ds,
        xcfg,
        external_stats_2d=external_stats_2d,
        external_stats_3d=external_stats_3d,
    )
    
    val_dataset = XarrayNextStep(
        val_ds,
        xcfg,
        external_stats_2d=external_stats_2d,
        external_stats_3d=external_stats_3d,
    )
    
    test_dataset = XarrayNextStep(
        test_ds,
        xcfg,
        external_stats_2d=external_stats_2d,
        external_stats_3d=external_stats_3d,
    )
    
    return {
        'train': train_dataset,
        'val': val_dataset, 
        'test': test_dataset
    }


def build_train_val_test_from_filepaths(
    file_paths: List[str],
    xcfg: XarrayConfig,
    external_stats_path: str,
    ocean_mask_2d_path: str,
    ocean_mask_3d_path: str,
    land_mask_2d_path: Optional[str] = None,
    land_mask_3d_path: Optional[str] = None,
    atmosphere_mask_2d_path: Optional[str] = None,
    atmosphere_mask_3d_path: Optional[str] = None,
) -> Dict[str, Dataset]:
    full_ds = MultiXarrayNextStep(
        file_paths,
        xcfg,
        external_stats_path=external_stats_path,
        ocean_mask_2d_path=ocean_mask_2d_path,
        ocean_mask_3d_path=ocean_mask_3d_path,
        land_mask_2d_path=land_mask_2d_path,
        land_mask_3d_path=land_mask_3d_path,
        normalise_inputs=xcfg.normalise_inputs,
        normalise_targets=xcfg.normalise_targets,
    )
    print("full_ds normalise_inputs:", full_ds.normalise_inputs)
    print("full_ds normalise_targets:", full_ds.normalise_targets)
    train_ds = Subset(full_ds, full_ds.get_split("train"))
    val_ds   = Subset(full_ds, full_ds.get_split("val"))
    test_ds  = Subset(full_ds, full_ds.get_split("test"))
    
    return {
        'train': train_ds,
        'val': val_ds, 
        'test': test_ds
    }
# --------- build loaders ---------

def parallel_loader(dataset, batch_size: int, num_workers: int, shuffle: bool) -> DataLoader:
    if dist.is_available() and dist.is_initialized():
        sampler = ResumableDistributedSampler(
            dataset,
            num_replicas=dist.get_world_size(),
            rank=dist.get_rank(),
            shuffle=shuffle,
            batch_size=batch_size,
        )
    else:
        sampler = None  # DataLoader will handle shuffling normally
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=None,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_xarray_aurora
    )

# --------- build loaders ---------

def build_loader_from_xarray(
    path: str,
    xcfg: XarrayConfig = XarrayConfig(),
    file_paths: Optional[List[str]] = None, 
    batch_size: int = 4,
    num_workers: int = 4,
    external_stats_2d: Optional[Dict[str, Tuple[float, float]]] = None,
    external_stats_3d: Optional[Dict[str, Tuple[float, float]]] = None,
) -> DataLoader:
    assert path is not None or file_paths is not None, "Either path or file_paths must be provided."
    if path:
        ds = open_xarray(path, decode_times=False, lat_ascending=False)  # ensure lat is descending
        dataset = XarrayNextStep(
            ds, 
            xcfg, 
            external_stats_2d=external_stats_2d, 
            external_stats_3d=external_stats_3d,
            )
    else:
        dataset = MultiXarrayNextStep(
            file_paths,
            xcfg,
            external_stats_path=xcfg.external_stats_path,
            ocean_mask_2d_path=xcfg.ocean_mask_2d_path,
            ocean_mask_3d_path=xcfg.ocean_mask_3d_path,
            land_mask_2d_path=xcfg.land_mask_2d_path,
            land_mask_3d_path=xcfg.land_mask_3d_path,
            atmosphere_mask_2d_path=getattr(xcfg, "atmosphere_mask_2d_path", None),
            atmosphere_mask_3d_path=getattr(xcfg, "atmosphere_mask_3d_path", None),
            normalise_inputs=xcfg.normalise_inputs,
            normalise_targets=xcfg.normalise_targets,
        )
        print("dataset normalise_inputs:", dataset.normalise_inputs)
        print("dataset normalise_targets:", dataset.normalise_targets)
    
    return DataLoader(dataset,
                      batch_size=batch_size,
                      shuffle=True,
                      num_workers=num_workers,
                      pin_memory=True,
                      collate_fn=collate_xarray_aurora)

def build_single_gpu_loader_from_filepaths(
    file_path: str,
    xcfg: XarrayConfig,
    batch_size: int = 4,
    num_workers: int = 4,
    external_stats_path: str = "",
    ocean_mask_2d_path: str = "",
    ocean_mask_3d_path: str = "",
    land_mask_2d_path: str = "",
    land_mask_3d_path: str = "",
    atmosphere_mask_2d_path: Optional[str] = None,
    atmosphere_mask_3d_path: Optional[str] = None,
    shuffle: bool = False,
) -> DataLoader:
    """Build a single-GPU DataLoader from a file path (not distributed)."""
    file_paths = [file_path] if isinstance(file_path, str) else file_path
    dataset = MultiXarrayNextStep(
        file_paths,
        xcfg,
        external_stats_path=external_stats_path,
        ocean_mask_2d_path=ocean_mask_2d_path,
        ocean_mask_3d_path=ocean_mask_3d_path,
        land_mask_2d_path=land_mask_2d_path,
        land_mask_3d_path=land_mask_3d_path,
        normalise_inputs=xcfg.normalise_inputs,
        normalise_targets=xcfg.normalise_targets,
    )
    print("Single GPU loader dataset normalise_inputs:", dataset.normalise_inputs)
    print("Single GPU loader dataset normalise_targets:", dataset.normalise_targets)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_xarray_aurora
    )
    
    

def build_train_val_test_dataloaders(
    file_paths, 
    xcfg, 
    use_deepspeed: bool,
    external_stats_path: str, 
    ocean_mask_2d_path: str,
    ocean_mask_3d_path: str,
    land_mask_2d_path: Optional[str] = None,
    land_mask_3d_path: Optional[str] = None,
    atmosphere_mask_2d_path: Optional[str] = None,
    atmosphere_mask_3d_path: Optional[str] = None,
    batch_size: int = 4,
    num_workers: int = 0,
    sampling_rate: float = 1.0,
) -> Dict[str, DataLoader]:
    # this is the standard one for deepspeed parallel training
    # val loader and test loader batch size is 1
    
    datasets = build_train_val_test_from_filepaths(
        file_paths,
        xcfg,
        external_stats_path=external_stats_path,
        ocean_mask_2d_path=ocean_mask_2d_path,
        ocean_mask_3d_path=ocean_mask_3d_path,
        land_mask_2d_path=land_mask_2d_path,
        land_mask_3d_path=land_mask_3d_path,
        atmosphere_mask_2d_path=atmosphere_mask_2d_path,
        atmosphere_mask_3d_path=atmosphere_mask_3d_path,
    )
    train_dataset = datasets["train"]
    val_dataset = datasets["val"]
    test_dataset = datasets["test"] 

    # Optionally subsample datasets to reduce loader sizes
    def subsample(ds, rate: float):
        if rate >= 1.0:
            return ds
        n = len(ds)
        k = max(1, int(n * rate))
        idx = torch.randperm(n)[:k].tolist()
        return Subset(ds, idx)

    train_dataset = subsample(train_dataset, sampling_rate)
    val_dataset = subsample(val_dataset, sampling_rate)
    test_dataset = subsample(test_dataset, sampling_rate)

    # num_workers = train_cfg.num_workers
    if use_deepspeed:
        
        if dist.is_available() and dist.is_initialized():
            batch_size = max(1, batch_size // dist.get_world_size())
        
        train_loader = parallel_loader(
            train_dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=True
        )
        val_loader = parallel_loader(
            val_dataset,
            batch_size=batch_size*4,
            num_workers=num_workers,
            shuffle=False
        )
        test_loader = parallel_loader(
            test_dataset,
            batch_size=batch_size*4,
            num_workers=num_workers,
            shuffle=False
        )
    else:
        raise NotImplementedError("Non-DeepSpeed training not implemented in this function.")
    # full_ds = MultiXarrayNextStep(
    #     file_paths,
    #     xcfg,
    #     external_stats_path=external_stats_path,
    #     ocean_mask_2d_path=ocean_mask_2d_path,
    #     ocean_mask_3d_path=ocean_mask_3d_path,
    # )
    # train_ds = Subset(full_ds, full_ds.get_split("train"))
    # val_ds   = Subset(full_ds, full_ds.get_split("val"))
    # test_ds  = Subset(full_ds, full_ds.get_split("test"))
    
    # train_loader = DataLoader(
    #     train_ds,
    #     batch_size=batch_size,
    #     shuffle=True,
    #     num_workers=num_workers,
    #     pin_memory=True,
    #     collate_fn=collate_xarray_aurora
    # )
    
    # val_loader = DataLoader(
    #     val_ds,
    #     batch_size=batch_size*4,
    #     shuffle=False,
    #     num_workers=num_workers,
    #     pin_memory=True,
    #     collate_fn=collate_xarray_aurora
    # )

    # test_loader = DataLoader(
    #     test_ds,
    #     batch_size=batch_size,
    #     shuffle=False,
    #     num_workers=num_workers,
    #     pin_memory=True,
    #     collate_fn=collate_xarray_aurora
    # )
    
    return {
        'train': train_loader,
        'val': val_loader,
        'test': test_loader
    }

def build_toy_train_test_dataloaders(
    path: Optional[str] = None,
    xcfg: XarrayConfig = XarrayConfig(),
    train_cfg: Optional[dict] = None,
    batch_size: int = 4,
    train_ratio: float = 0.03,
    val_ratio: float = 0.15,
    test_ratio: float = 0.82,
    external_stats_2d: Optional[Dict[str, Tuple[float, float]]] = None,
    external_stats_3d: Optional[Dict[str, Tuple[float, float]]] = None,
    sampling_rate: float = 1.0,
) -> Dict[str, DataLoader]:
    """
    Build DataLoaders for train, validation, and test sets by splitting
    a single dataset into three continuous time chunks using build_train_val_test_from_xarray.
    """
    datasets = build_train_val_test_from_xarray(
        path=path,
        xcfg=xcfg,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        external_stats_2d=external_stats_2d,
        external_stats_3d=external_stats_3d,
    )
    train_dataset = datasets["train"]
    val_dataset = datasets["val"]
    test_dataset = datasets["test"]

    # Optionally subsample datasets to reduce loader sizes
    def subsample(ds, rate: float):
        if rate >= 1.0:
            return ds
        n = len(ds)
        k = max(1, int(n * rate))
        idx = torch.randperm(n)[:k].tolist()
        return Subset(ds, idx)

    train_dataset = subsample(train_dataset, sampling_rate)
    val_dataset = subsample(val_dataset, sampling_rate)
    test_dataset = subsample(test_dataset, sampling_rate)

    # Optional DistributedSampler for training if distributed is initialized
    # sampler = None
    # if dist.is_available() and dist.is_initialized():
    
    num_workers = train_cfg.num_workers
    
    if train_cfg.deepspeed.enabled:
        batch_size = max(1, batch_size // dist.get_world_size())
        train_loader = parallel_loader(
            train_dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=True
        )
        val_loader = parallel_loader(
            val_dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False
        )
        test_loader = parallel_loader(
            test_dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False
        )
    else:
        raise NotImplementedError("Non-DeepSpeed training not implemented in this function.")
        
    #     train_sampler = DistributedSampler(
    #         train_dataset,
    #         num_replicas=dist.get_world_size(),
    #         rank=dist.get_rank(),
    #         shuffle=True,
    #     )
    #     val_sampler = DistributedSampler(
    #         val_dataset, 
    #         shuffle=False,
    #         )
    #     test_sampler = DistributedSampler(
    #         test_dataset,
    #         shuffle=False,
    #         )
    #     batch_size = train_cfg.batch_size // dist.get_world_size()
    # else:
    #     raise NotImplementedError("Non-DeepSpeed training not implemented in this function.")

    # train_loader = DataLoader(
    #     train_dataset,
    #     batch_size=batch_size,
    #     sampler=train_sampler,
    #     shuffle=None,
    #     num_workers=num_workers,
    #     pin_memory=True,
    #     collate_fn=collate_xarray_aurora,
    # )

    # val_loader = DataLoader(
    #     val_dataset,
    #     batch_size=batch_size,
    #     sampler=val_sampler,
    #     shuffle=None,
    #     num_workers=num_workers,
    #     pin_memory=True,
    #     collate_fn=collate_xarray_aurora,
    # )

    # test_loader = DataLoader(
    #     test_dataset,
    #     batch_size=batch_size,
    #     sampler=test_sampler,
    #     shuffle=None,
    #     num_workers=num_workers,
    #     pin_memory=True,
    #     collate_fn=collate_xarray_aurora,
    # )

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
    }


# ---------------------------------------------------------------------------
# GLORYS-specific helpers
# ---------------------------------------------------------------------------

def _get_glorys_file_list(glorys_root: str) -> List[str]:
    """
    Glob all daily GLORYS .nc files from YYYY/MM/ subdirectories under
    *glorys_root*, returned in sorted (chronological) order.
    """
    root = glorys_root.rstrip("/")
    files = sorted(_glob.glob(root + "/*/*/*nc"))
    if not files:
        files = sorted(_glob.glob(root + "/*/*.nc"))
    return files


def build_glorys_dataloaders(
    glorys_root: str,
    xcfg,
    use_deepspeed: bool,
    batch_size: int = 1,
    num_workers: int = 0,
    sampling_rate: float = 1.0,
) -> Dict[str, DataLoader]:
    """
    Build train / val / test DataLoaders for GLORYS12 daily .nc files.

    The full sorted file list is split into three contiguous temporal segments
    using *xcfg.train_frac* and *xcfg.val_frac*.  A separate
    GlorysFileSequenceDataset is instantiated for each split so that the LRU
    file cache in each split does not interfere with the others.

    The returned loaders use *collate_xarray_aurora*, so they are drop-in
    replacements for the loaders built by build_train_val_test_dataloaders.
    """
    from .glorys_dataset import GlorysFileSequenceDataset

    file_list = _get_glorys_file_list(glorys_root)
    if not file_list:
        raise FileNotFoundError(
            f"No GLORYS .nc files found under: {glorys_root}"
        )

    N = len(file_list)
    n_train = int(N * float(xcfg.train_frac))
    n_val   = int(N * float(xcfg.val_frac))
    n_test  = N - n_train - n_val

    min_files = int(xcfg.history) + int(xcfg.horizon)
    if n_train < min_files or n_val < min_files or n_test < min_files:
        raise ValueError(
            f"A split has fewer than {min_files} files needed for "
            f"history={xcfg.history}, horizon={xcfg.horizon}. "
            f"Got n_train={n_train}, n_val={n_val}, n_test={n_test}. "
            f"Adjust train_frac / val_frac."
        )

    coarsen = int(getattr(xcfg, "spatial_coarsen_factor", 1))
    common_kwargs = dict(
        cfg=xcfg,
        external_stats_path=str(xcfg.external_stats_path),
        ocean_mask_2d_path=str(xcfg.ocean_mask_2d_path),
        ocean_mask_3d_path=str(xcfg.ocean_mask_3d_path),
        spatial_coarsen_factor=coarsen,
        normalise_inputs=bool(getattr(xcfg, "normalise_inputs", True)),
        normalise_targets=bool(getattr(xcfg, "normalise_targets", True)),
    )

    train_ds = GlorysFileSequenceDataset(file_list[:n_train], **common_kwargs)
    val_ds   = GlorysFileSequenceDataset(
        file_list[n_train : n_train + n_val], **common_kwargs
    )
    test_ds  = GlorysFileSequenceDataset(file_list[n_train + n_val :], **common_kwargs)

    print(
        f"GLORYS splits — train: {len(train_ds)} | "
        f"val: {len(val_ds)} | test: {len(test_ds)} samples"
    )

    def subsample(ds, rate: float):
        if rate >= 1.0:
            return ds
        k = max(1, int(len(ds) * rate))
        idx = torch.randperm(len(ds))[:k].tolist()
        return Subset(ds, idx)

    train_ds = subsample(train_ds, sampling_rate)
    val_ds   = subsample(val_ds,   sampling_rate)
    test_ds  = subsample(test_ds,  sampling_rate)

    if use_deepspeed:
        if dist.is_available() and dist.is_initialized():
            batch_size = max(1, batch_size // dist.get_world_size())
        train_loader = parallel_loader(train_ds, batch_size,     num_workers, shuffle=True)
        val_loader   = parallel_loader(val_ds,   batch_size * 4, num_workers, shuffle=False)
        test_loader  = parallel_loader(test_ds,  batch_size * 4, num_workers, shuffle=False)
    else:
        raise NotImplementedError(
            "Non-DeepSpeed GLORYS training is not implemented. "
            "Set training.deepspeed.enabled=true."
        )

    return {"train": train_loader, "val": val_loader, "test": test_loader}


def build_era5_glorys_dataloaders(
    zarr_dir: str,
    zarr_pattern: str,
    train_years: List[int],
    val_years: List[int],
    test_years: List[int],
    xcfg,
    use_deepspeed: bool,
    batch_size: int = 1,
    num_workers: int = 0,
    sampling_rate: float = 1.0,
) -> Dict[str, DataLoader]:
    """
    Build train / val / test DataLoaders for ERA5+GLORYS yearly zarr files.

    Each split receives the zarr paths for its designated year list.
    Windows never cross year boundaries, so the split is clean and deterministic.

    Returns loaders compatible with collate_xarray_aurora and the existing
    train_with_validation / validate functions.
    """
    from .era5_glorys_dataset import Era5GlorysZarrDataset
    from pathlib import Path as _Path

    def _paths_for_years(years):
        ps = []
        for y in sorted(years):
            p = str(_Path(zarr_dir) / zarr_pattern.format(year=y))
            if not _os.path.exists(p):
                raise FileNotFoundError(f"ERA5+GLORYS zarr missing for year {y}: {p}")
            ps.append(p)
        return ps

    train_paths = _paths_for_years(train_years)
    val_paths   = _paths_for_years(val_years)
    test_paths  = _paths_for_years(test_years)

    common_kwargs = dict(
        cfg=xcfg,
        external_stats_path=str(xcfg.external_stats_path),
        ocean_mask_2d_path=str(xcfg.ocean_mask_2d_path),
        ocean_mask_3d_path=str(xcfg.ocean_mask_3d_path),
        normalise_inputs=bool(getattr(xcfg, "normalise_inputs", True)),
        normalise_targets=bool(getattr(xcfg, "normalise_targets", True)),
    )

    train_ds = Era5GlorysZarrDataset(train_paths, **common_kwargs)
    val_ds   = Era5GlorysZarrDataset(val_paths,   **common_kwargs)
    test_ds  = Era5GlorysZarrDataset(test_paths,  **common_kwargs)

    print(
        f"ERA5+GLORYS splits — train: {len(train_ds)} | "
        f"val: {len(val_ds)} | test: {len(test_ds)} samples"
    )

    def subsample(ds, rate: float):
        if rate >= 1.0:
            return ds
        k = max(1, int(len(ds) * rate))
        idx = torch.randperm(len(ds))[:k].tolist()
        return Subset(ds, idx)

    train_ds = subsample(train_ds, sampling_rate)
    val_ds   = subsample(val_ds,   sampling_rate)
    test_ds  = subsample(test_ds,  sampling_rate)

    if use_deepspeed:
        if dist.is_available() and dist.is_initialized():
            batch_size = max(1, batch_size // dist.get_world_size())
        train_loader = parallel_loader(train_ds, batch_size,     num_workers, shuffle=True)
        val_loader   = parallel_loader(val_ds,   batch_size * 4, num_workers, shuffle=False)
        test_loader  = parallel_loader(test_ds,  batch_size * 4, num_workers, shuffle=False)
    else:
        raise NotImplementedError(
            "Non-DeepSpeed ERA5+GLORYS training is not implemented. "
            "Set training.deepspeed.enabled=true."
        )

    return {"train": train_loader, "val": val_loader, "test": test_loader}
