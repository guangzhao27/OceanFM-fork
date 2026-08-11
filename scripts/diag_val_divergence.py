"""Diagnose the train~1.1 / val->343 divergence of oasis_d26_S_run01.

Loads a trained checkpoint and runs it on a few TRAIN-year windows and a few
VAL-year windows, reporting PER-VARIABLE loss + prediction/target magnitude, so
we can see whether (a) one variable explodes on val (distribution shift) or (b)
all vars degrade uniformly (overfit), and whether predictions blow up in
magnitude. Single GPU, no DeepSpeed.
"""
import sys, os
from pathlib import Path
from collections import defaultdict
repo = Path(__file__).resolve().parent.parent
sys.path.append(str(repo))

import numpy as np
import torch
from omegaconf import OmegaConf
from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint

from src.models.oasis_wrappers import build_oasis_model
from src.models.oasis import Batch as OB
from src.data.era5_glorys_dataset import Era5GlorysZarrDataset
from src.data.loaders import collate_xarray_aurora
from src.train.loss import mse_ignore_nan, _crop_to_pred

CKPT = "checkpoints/oasis_d26_S_run01"
TAG  = os.environ.get("DIAG_TAG", "global_step6500")

cfg = OmegaConf.load("configs/oasis_era5_glorys_config.yaml")
xcfg = cfg.xarray
model_cfg = cfg.model_stages[cfg.aurora_model.stage]
exclude = set(xcfg.get("exclude_vars_from_loss", []) or [])

# dataset owns normalisation -> OASIS normalise no-op (same as training)
OB.normalise   = lambda self, surf_stats=None: self
OB.unnormalise = lambda self, surf_stats=None: self

print(f"[diag] building model + loading {CKPT}/{TAG} ...", flush=True)
model = build_oasis_model(xcfg, model_cfg, use_small_model=False)
sd = get_fp32_state_dict_from_zero_checkpoint(CKPT, tag=TAG)
def _fix(k):
    # activation checkpointing wraps modules -> keys carry ._checkpoint_wrapped_module
    k = k.replace("._checkpoint_wrapped_module", "")
    for p in ("module.", "_forward_module."):
        if k.startswith(p):
            k = k[len(p):]
    return k
sd = { _fix(k): v for k, v in sd.items() }
missing, unexpected = model.load_state_dict(sd, strict=False)
print(f"[diag] load_state_dict: {len(missing)} missing, {len(unexpected)} unexpected", flush=True)
model = model.cuda().eval()

def eval_year(year, idxs):
    ds = Era5GlorysZarrDataset(
        [f"{xcfg.zarr_dir}/era5_glorys_{year}.zarr"], cfg=xcfg,
        external_stats_path=str(xcfg.external_stats_path),
        ocean_mask_2d_path=str(xcfg.ocean_mask_2d_path),
        ocean_mask_3d_path=str(xcfg.ocean_mask_3d_path),
        normalise_inputs=True, normalise_targets=True,
    )
    per_var = defaultdict(list); pred_absmax = defaultdict(list); tot = []
    for i in idxs:
        inp, tgt = ds[i]
        bi, bt = collate_xarray_aurora([(inp, tgt)])
        with torch.no_grad():
            pred = model(bi)                    # forward moves to GPU internally
        bt = bt.to(pred.metadata.lat.device if hasattr(pred.metadata.lat,'device') else 'cuda')
        s = 0.0
        for name, p in {**pred.surf_vars, **pred.atmos_vars}.items():
            if name in exclude: continue
            t = bt.surf_vars.get(name, bt.atmos_vars.get(name))
            t = _crop_to_pred(t, p)
            dim = (-2,-1) if name in pred.surf_vars else (-3,-2,-1)
            l = mse_ignore_nan(p.float(), t.float(), dim=dim).mean().item()
            per_var[name].append(l); s += l
            pred_absmax[name].append(p.float().abs().max().item())
        tot.append(s)
    Era5GlorysZarrDataset._shared_stats_2d = None  # reset singletons for next year
    Era5GlorysZarrDataset._shared_stats_3d = None
    Era5GlorysZarrDataset._shared_mask_2d = None
    Era5GlorysZarrDataset._shared_mask_3d = None
    return per_var, pred_absmax, np.mean(tot)

idxs = [0, 80, 160, 240, 320]
print("[diag] TRAIN year 1993 ...", flush=True)
tr_pv, tr_am, tr_tot = eval_year(1993, idxs)
print("[diag] VAL year 2017 ...", flush=True)
va_pv, va_am, va_tot = eval_year(2017, idxs)

print(f"\n{'var':10s} {'train_mse':>10s} {'val_mse':>10s} {'ratio':>8s} {'tr_|pred|max':>12s} {'val_|pred|max':>13s}")
allvars = [v for v in list(tr_pv) ]
for v in allvars:
    tr = np.mean(tr_pv[v]); va = np.mean(va_pv[v]); r = va/max(tr,1e-9)
    print(f"{v:10s} {tr:10.3f} {va:10.3f} {r:8.1f} {np.mean(tr_am[v]):12.2f} {np.mean(va_am[v]):13.2f}"
          + ("   <== VAL EXPLODES" if va > 5 and r > 5 else ""))
print(f"\nTOTAL   train={tr_tot:.2f}  val={va_tot:.2f}  ratio={va_tot/max(tr_tot,1e-9):.1f}")

# ---- Lean fp32-vs-bf16 test on the SAME few windows (training uses bf16) ----
from src.train.loss import next_step_loss
val_ds = Era5GlorysZarrDataset(
    [f"{xcfg.zarr_dir}/era5_glorys_2017.zarr"], cfg=xcfg,
    external_stats_path=str(xcfg.external_stats_path),
    ocean_mask_2d_path=str(xcfg.ocean_mask_2d_path),
    ocean_mask_3d_path=str(xcfg.ocean_mask_3d_path),
    normalise_inputs=True, normalise_targets=True)
wins = [0, 40, 120, 200, 300]
print("\n[diag] fp32 vs bf16 per-window total loss (val 2017):", flush=True)
print(f"  {'idx':>5s} {'fp32':>10s} {'bf16':>10s}")
mf = model.float()
for i in wins:
    inp,tgt = val_ds[i]; bi,bt = collate_xarray_aurora([(inp,tgt)])
    with torch.no_grad(): p32 = mf(bi)
    l32 = next_step_loss(p32, bt.to('cuda')).item()
    print(f"  {i:5d} {l32:10.3f} {'...':>10s}", flush=True)
mb = model.bfloat16()
print("  --- bf16 pass ---", flush=True)
for i in wins:
    inp,tgt = val_ds[i]; bi,bt = collate_xarray_aurora([(inp,tgt)])
    with torch.no_grad(): pb = mb(bi)
    lb = next_step_loss(pb.float(), bt.to('cuda').float()).item()
    print(f"  {i:5d} {'':>10s} {lb:10.3f}", flush=True)
