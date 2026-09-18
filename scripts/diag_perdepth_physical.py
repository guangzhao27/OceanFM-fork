"""Per-depth + physical-unit diagnostic for oasis_d26_S_run01.

For the 3D vars (thetao, so, uo, vo): normalized MSE AND physical-unit RMSE per
depth level. For all ocean vars: physical-unit RMSE. Uses the newest checkpoint.

Physical conversion: data is z-scored x_norm=(x-mean)/std, so
  MSE_phys = MSE_norm * std^2  ->  RMSE_phys = sqrt(MSE_norm) * std
(std is per-depth for 3D vars). Runs fp32 on a few val (2017) + train (1993)
windows. Single GPU, no DeepSpeed.
"""
import sys, os
from pathlib import Path
from collections import defaultdict
repo = Path(__file__).resolve().parent.parent
sys.path.append(str(repo))
import numpy as np, torch
from omegaconf import OmegaConf
from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
from src.models.oasis_wrappers import build_oasis_model
from src.models.oasis import Batch as OB
from src.data.era5_glorys_dataset import Era5GlorysZarrDataset
from src.data.loaders import collate_xarray_aurora
from src.train.loss import _crop_to_pred

CKPT = "checkpoints/oasis_d26_S_run01"
TAG = os.environ.get("DIAG_TAG") or "global_step" + str(
    max(int(p.name.replace("global_step", "")) for p in Path(CKPT).glob("global_step*")))
UNITS = {"thetao":"degC","so":"PSU","uo":"m/s","vo":"m/s","zos":"m","mlotst":"m",
         "bottomT":"degC","sithick":"m","siconc":"frac","usi":"m/s","vsi":"m/s"}
VARS3D = ["thetao","so","uo","vo"]
VARS2D = ["zos","mlotst","bottomT","sithick","siconc","usi","vsi"]

cfg = OmegaConf.load("configs/oasis_era5_glorys_config.yaml"); xcfg = cfg.xarray
OB.normalise = lambda self, surf_stats=None: self
OB.unnormalise = lambda self, surf_stats=None: self

print(f"[diag] loading {CKPT}/{TAG}", flush=True)
model = build_oasis_model(xcfg, cfg.model_stages[cfg.aurora_model.stage], use_small_model=False)
sd = get_fp32_state_dict_from_zero_checkpoint(CKPT, tag=TAG)
def _fix(k):
    k = k.replace("._checkpoint_wrapped_module", "")
    for p in ("module.", "_forward_module."):
        if k.startswith(p): k = k[len(p):]
    return k
miss, unexp = model.load_state_dict({_fix(k): v for k, v in sd.items()}, strict=False)
assert len(miss) == 0, f"missing keys {len(miss)} -> weights not loaded!"
model = model.float().cuda().eval()

def accum(year, idxs):
    ds = Era5GlorysZarrDataset(
        [f"{xcfg.zarr_dir}/era5_glorys_{year}.zarr"], cfg=xcfg,
        external_stats_path=str(xcfg.external_stats_path),
        ocean_mask_2d_path=str(xcfg.ocean_mask_2d_path),
        ocean_mask_3d_path=str(xcfg.ocean_mask_3d_path),
        normalise_inputs=True, normalise_targets=True)
    levels = np.array(ds.levels)                          # (26,) depth in m
    std3d = {v: np.asarray(ds.stats_3d[v]["std"]) for v in VARS3D}   # (26,)
    std2d = {v: float(ds.stats_2d[v]["std"]) for v in VARS2D}
    L = len(levels)
    s3 = {v: np.zeros(L) for v in VARS3D}; n3 = {v: np.zeros(L) for v in VARS3D}
    s2 = defaultdict(float); n2 = defaultdict(float)
    for i in idxs:
        inp, tgt = ds[i]; bi, bt = collate_xarray_aurora([(inp, tgt)])
        with torch.no_grad(): pred = model(bi)
        bt = bt.to("cuda")
        for v in VARS2D:
            p = pred.surf_vars[v]; t = _crop_to_pred(bt.surf_vars[v], p)
            m = torch.isfinite(t); d2 = ((p-t)**2).masked_fill(~m,0.)
            s2[v] += d2.sum().item(); n2[v] += m.sum().item()
        for v in VARS3D:
            p = pred.atmos_vars[v]; t = _crop_to_pred(bt.atmos_vars[v], p)  # (B,1,L,H,W)
            m = torch.isfinite(t); d2 = ((p-t)**2).masked_fill(~m,0.)
            s3[v] += d2.sum(dim=(0,1,3,4)).cpu().numpy(); n3[v] += m.sum(dim=(0,1,3,4)).cpu().numpy()
    for k in ("_shared_stats_2d","_shared_stats_3d","_shared_mask_2d","_shared_mask_3d"):
        setattr(Era5GlorysZarrDataset, k, None)
    mse2 = {v: s2[v]/max(n2[v],1) for v in VARS2D}
    mse3 = {v: s3[v]/np.maximum(n3[v],1) for v in VARS3D}    # per-level norm MSE
    return levels, std3d, std2d, mse2, mse3

idxs = [0, 60, 150, 240, 330]
print(f"[diag] VAL 2017 ({len(idxs)} windows) ...", flush=True)
levels, std3d, std2d, v_mse2, v_mse3 = accum(2017, idxs)
print(f"[diag] TRAIN 1993 ({len(idxs)} windows) ...", flush=True)
_, _, _, t_mse2, t_mse3 = accum(1993, idxs)

print("\n===== 2D ocean vars: normalized MSE + physical RMSE (val 2017) =====")
print(f"{'var':9s} {'unit':6s} {'val_normMSE':>11s} {'val_RMSE_phys':>14s} {'train_normMSE':>13s}")
for v in VARS2D:
    rmse_phys = np.sqrt(v_mse2[v]) * std2d[v]
    print(f"{v:9s} {UNITS[v]:6s} {v_mse2[v]:11.3f} {rmse_phys:14.4g} {t_mse2[v]:13.3f}")

print("\n===== 3D ocean vars per depth: physical RMSE (val 2017) =====")
hdr = "depth(m)  " + "  ".join(f"{v}({UNITS[v]})" for v in VARS3D)
print(hdr)
for li in range(len(levels)):
    row = f"{levels[li]:8.1f}  "
    for v in VARS3D:
        rmse = np.sqrt(v_mse3[v][li]) * std3d[v][li]
        row += f"{rmse:12.4g}  "
    print(row)

print("\n===== 3D vars: surface vs deep summary (physical RMSE, val) =====")
print(f"{'var':8s} {'unit':5s} {'surf(0m)':>10s} {'~100m':>10s} {'~1000m':>10s} {'deepest':>10s} {'depthavg_normMSE':>16s}")
def near(levels, target): return int(np.argmin(np.abs(levels-target)))
i0, i100, i1000, ideep = 0, near(levels,100), near(levels,1000), len(levels)-1
for v in VARS3D:
    rp = np.sqrt(v_mse3[v]) * std3d[v]
    print(f"{v:8s} {UNITS[v]:5s} {rp[i0]:10.4g} {rp[i100]:10.4g} {rp[i1000]:10.4g} {rp[ideep]:10.4g} {v_mse3[v].mean():16.3f}")
