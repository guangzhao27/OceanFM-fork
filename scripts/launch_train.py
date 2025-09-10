from typing import Dict, Tuple, List, Optional
from dataclasses import dataclass
from aurora.normalisation import locations, scales
import warnings
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

import xarray as xr
from aurora import Batch, Metadata , AuroraPretrained, AuroraSmallPretrained


from datetime import datetime, timedelta, timezone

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

@dataclass
class XarrayAuroraConfig:
    var_2d_names: Tuple[str, ...] = ('tos', 'sos', 'zos', 'uas', 'vas', 'sithick', 'siconc',)
    var_3d_names: Tuple[str, ...] = ('thetao', 'so', 'uo', 'vo',)
    static_names: Tuple[str, ...] = ("sea_mask", )

    history: int = 2          # frames used as input
    horizon: int = 1          # predict steps
    step: int = 1             # stride between frames 
    select_levels: Optional[List[int]] = None  # depth level; None = all
    
    time_dim_candidates:  Tuple[str, ...] = ("time", "valid_time", "datetime", "step")
    lat_dim_candidates:   Tuple[str, ...] = ("lat", "latitude", "y")
    lon_dim_candidates:   Tuple[str, ...] = ("lon", "longitude", "x")
    level_dim_candidates: Tuple[str, ...] = ("level", "lev", "plev", "isobaricInhPa")
    

# def build_dummy_external_stats():
#     cfg = XarrayAuroraConfig()
#     var_2d_names = cfg.var_2d_names
#     var_3d_names = cfg.var_3d_names
#     external_stats_2d = {}
#     external_stats_3d = {}
#     for v in var_2d_names:
#         mean = 0.0
#         std  = 1.0
#         external_stats_2d[v] = {"mean": mean, "std": std}
        
#     for v in var_3d_names:
#         mean = 0.0
#         std  = 1.0
#         external_stats_3d[v] = {"mean": mean, "std": std}
    
#     return external_stats_2d, external_stats_3d

def aurora_stats_update(levels):
    cfg = XarrayAuroraConfig()
    var_2d_names = cfg.var_2d_names
    var_3d_names = cfg.var_3d_names
    
    
    for v in var_3d_names:
        for l in levels:
            locations[f'{v}_{l}'] = 0.0
            scales[f'{v}_{l}'] = 1.0
    for v in var_2d_names:
        locations[v] = 0.0
        scales[v] = 1.0
    locations['sea_mask'] = 0.0
    scales['sea_mask'] = 1.0
    return


EPS = 1e-6  # to avoid zero std
class XarrayAuroraNextStep(Dataset):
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
        cfg: "XarrayAuroraConfig",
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

    
def collate_xarray_aurora(batch: List[Tuple[dict, dict]]) -> Tuple[Batch, Batch]:
    def stack_side(side_dicts: List[dict]) -> Batch:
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
        atmos_stacked = stack_var_dict([d["var_3ds"] for d in side_dicts])
        static_vars   = side_dicts[0]["static_vars"]    # identical across batch
        
        
        # change time of days to datetime objects
        times = []
        for d in side_dicts:
            days = d["metadata"]["time"][0]
            t = timedelta(days=days) + datetime(1958, 1, 1, tzinfo=timezone.utc)
            times.append(t)
        # times = [
        #     d["metadata"]["time"][0] 
        #     for d in side_dicts]
        # first_time = times[0]
        # if any(t != first_time for t in times[1:]):
        #     # you can raise or warn; here we raise to avoid silent mismatch
        #     raise ValueError(
        #         "[collate_xarray_aurora] All samples in a batch must share the same metadata.time. "
        #         f"Got: {times}"
        #     )

        lat = side_dicts[0]["metadata"]["lat"]
        lon = side_dicts[0]["metadata"]["lon"]
        levels = tuple(side_dicts[0]["metadata"]["levels"])

        meta = Metadata(
            lat=lat,
            lon=lon,
            time=tuple(times),               
            atmos_levels=levels,
        )
        return Batch(surf_vars=surf_stacked, atmos_vars=atmos_stacked,
                     static_vars=static_vars, metadata=meta)

    ins  = [b[0] for b in batch]
    tgts = [b[1] for b in batch]
    return stack_side(ins), stack_side(tgts)

# --------- Usage example ---------

def build_loader_from_xarray(
    path: str,
    cfg: XarrayAuroraConfig = XarrayAuroraConfig(),
    batch_size: int = 4,
    num_workers: int = 4,
    external_stats_2d: Optional[Dict[str, Dict[str, float]]] = None,
    external_stats_3d: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
) -> DataLoader:
    # Open lazily with chunks to keep IO efficient
    ds = xr.open_dataset(path, decode_times=False)
    ds = ds.sortby("lat", ascending=False)
    dataset = XarrayAuroraNextStep(
        ds, 
        cfg, 
        external_stats_2d=external_stats_2d, 
        external_stats_3d=external_stats_3d,
        )
    return DataLoader(dataset,
                      batch_size=batch_size,
                      shuffle=True,
                      num_workers=num_workers,
                      pin_memory=True,
                      collate_fn=collate_xarray_aurora)


def mae_ignore_nan(pred: torch.Tensor, tgt: torch.Tensor, dim=None):
    mask = torch.isfinite(tgt)
    denom = mask.sum(dim=dim).clamp_min(1)
    return (torch.abs(pred - tgt) * mask).sum(dim=dim) / denom

def next_step_loss(pred: Batch, tgt: Batch,) -> torch.Tensor:
    """
    pred/tgt follow Aurora's output format:
      - surf: (B, 1, H, W)
      - atmos: (B, 1, C, H, W)
    """
    loss = pred.surf_vars[next(iter(pred.surf_vars))].new_tensor(0.0)

    # Surface variables
    for name, p in pred.surf_vars.items():
        t = tgt.surf_vars[name]
        # average over spatial dims (H,W)
        l = mae_ignore_nan(p, t, dim=(-2, -1)).mean()  # -> average over batch/time
        loss = loss + l

    # Atmospheric variables (avg over levels AND space)
    for name, p in pred.atmos_vars.items():
        t = tgt.atmos_vars[name]
        l = mae_ignore_nan(p, t, dim=(-3, -2, -1)).mean()
        loss = loss + l

    return loss

# ----------------------------
# 3) Build model (pretrained weights), enable memory savers
# ----------------------------
def build_model(cfg, bf16_mode=True, stabilise_level_agg=False) -> AuroraPretrained:
    
    #TODO: change to full model when needed
    model = AuroraSmallPretrained(
        surf_vars = cfg.var_2d_names,
        atmos_vars = cfg.var_3d_names,
        static_vars = cfg.static_names,
        bf16_mode=bf16_mode, stabilise_level_agg=stabilise_level_agg
        )
    return model

# ----------------------------
# 4) Training loop (single-GPU shown; scale out with DDP/Slurm as needed)
# ----------------------------
def train(
    loader: DataLoader,
    steps: int = 10_000,
    lr: float = 3e-4,
    clip_grad: float = 1.0,
    device: str = "cuda",
    amp_dtype: torch.dtype = torch.bfloat16,  # BF16 per docs (experimental)
):
    model = build_model(bf16_mode=(amp_dtype is torch.bfloat16)).to(device)
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    scaler = torch.cuda.amp.GradScaler(enabled=(amp_dtype is torch.float16))  # no scaler needed for bf16

    step = 0
    data_iter = iter(loader)

    while step < steps:
        try:
            batch_in, batch_tgt = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch_in, batch_tgt = next(data_iter)

        # Move/cast the whole Batch efficiently
        batch_in = batch_in.type(torch.float32).to(device)   # Aurora normalises internally
        batch_tgt = batch_tgt.type(torch.float32).to(device)

        # AMP: BF16 (preferred per docs) or FP16
        autocast_dtype = amp_dtype if amp_dtype in (torch.float16, torch.bfloat16) else None
        with torch.autocast("cuda", dtype=autocast_dtype) if autocast_dtype else torch.no_grad():
            pred = model.forward(batch_in)   # returns next-step Batch
            loss = next_step_loss(pred, batch_tgt)

        opt.zero_grad(set_to_none=True)
        if amp_dtype is torch.float16:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            scaler.step(opt)
            scaler.update()
        else:
            # bf16 or fp32 path
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            opt.step()

        step += 1
        if step % 50 == 0:
            print(f"step {step} | loss {loss.item():.4f}")

    return model