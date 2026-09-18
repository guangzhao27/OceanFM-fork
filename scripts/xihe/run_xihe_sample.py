"""Next-1 of the XiHe comparison: run XiHe on its own 2019-01-01 sample.

Records output shapes, GPU memory and time per lead, then scores each lead's
forecast against GLORYS truth from our zarr next to persistence (a sanity
check, not the benchmark: 2019 is XiHe's own test year and the metric here is a
plain cos(lat)-weighted mean, not the pinned volume-weighted one).

Also runs a sensitivity variant with the two inputs our zarr cannot reproduce
swapped in: SST := GLORYS thetao level 0 (XiHe was fed OSTIA) and u10/v10 :=
our ERA5 remap. If variant-vs-original differences are small next to the
forecast error, the benchmark can build XiHe inputs purely from our zarr.

Preprocessing is XiHe's own `process_data` (external/xihe/src), unchanged.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

import numpy as np
import torch  # noqa: F401  (loads the CUDA/cuDNN libs onnxruntime-gpu needs)
import onnxruntime as ort
import xarray as xr

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
XIHE = os.path.join(REPO, "external", "xihe")
sys.path.insert(0, os.path.join(XIHE, "src"))
from data_process import process_data  # noqa: E402

ZARR = "/global/cfs/cdirs/m4259/OFM/ERA5_GLORY/era5_glorys_{year}.zarr"
SURF_LV = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 21]  # GLORYS indices, "1to22" file
DEEP_LV = list(range(22, 33))                         # "23to33" file
FILL = -32767.0
# Full-res activations are ~5 GB per tensor; the default power-of-two arena growth
# OOM'd a 40 GB A100 (job 58540917), so grow the arena only by what is requested.
CUDA_PROVIDERS = [("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested",
                                              "cudnn_conv_algo_search": "HEURISTIC"}),
                  "CPUExecutionProvider"]


def gpu_mem_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.split()
    return int(out[0]) if out else -1


def wmae(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    ww = np.broadcast_to(w, a.shape)[m]
    return float((np.abs(a[m] - b[m]) * ww).sum() / ww.sum())


def truth_fields(ds: xr.Dataset, t: int) -> dict[str, np.ndarray]:
    d = ds.isel(time=t)
    out = {"zos": d.zos.values}
    for v in ("thetao", "so", "uo", "vo"):
        out[v] = d[v].isel(depth=slice(0, 33)).values[SURF_LV + DEEP_LV]  # (23, H, W)
    return out


def split_output(ys: np.ndarray, yd: np.ndarray) -> dict[str, np.ndarray]:
    """ys: (50,H,W) = zos, sst, 12 lv x (th,so,uo,vo); yd: (44,H,W) = 11 lv x 4."""
    out = {"zos": ys[0], "sst": ys[1]}
    for j, v in enumerate(("thetao", "so", "uo", "vo")):
        out[v] = np.concatenate([ys[2 + j::4], yd[j::4]])  # (23, H, W)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--leads", type=int, nargs="+", default=list(range(1, 11)))
    p.add_argument("--no-variant", action="store_true")
    args = p.parse_args()

    xs = np.load(os.path.join(XIHE, "input_data/input_surface_data/input_surface_20190101.npy")).astype(np.float32)
    xd = np.load(os.path.join(XIHE, "input_data/input_deep_data/input_deep_20190101.npy")).astype(np.float32)
    ds = xr.open_zarr(ZARR.format(year=2019))
    w = np.cos(np.deg2rad(ds.lat.values))[:, None].astype(np.float64)
    t0 = truth_fields(ds, 0)

    inputs = {"orig": (xs, xd)}
    if not args.no_variant:
        th0 = t0["thetao"][0]
        sst = np.where(np.isfinite(th0), th0, FILL).astype(np.float32)
        d0 = ds.isel(time=0)
        vs, vd = xs.copy(), xd.copy()
        for x in (vs, vd):
            x[0, 3] = sst
            x[0, 1] = np.nan_to_num(d0.u10.values, nan=0.0)
            x[0, 2] = np.nan_to_num(d0.v10.values, nan=0.0)
        inputs["ours"] = (vs, vd)

    prep = {layer: process_data(os.path.join(XIHE, "src/data.yaml"),
                                f"variables_{layer}", f"input_{layer}", f"output_{layer}")
            for layer in ("1to22", "23to33")}
    # NB: process_data.out_transforms is the output NORMALISER; XiHe's inference.py
    # denormalises with get_denormalize() (applying out_transforms re-normalised
    # the output: job 58541408 scored thetao at ~19.7 degC MAE).
    denorm = {layer: pr.get_denormalize() for layer, pr in prep.items()}
    masks = {"1to22": np.load(os.path.join(XIHE, "src/mask_surface.npy"))[0],
             "23to33": np.load(os.path.join(XIHE, "src/mask_deep.npy"))[0]}
    print(f"ort {ort.__version__}, providers available {ort.get_available_providers()}", flush=True)
    print(f"GPU mem idle: {gpu_mem_mib()} MiB", flush=True)

    rows = []
    for lead in args.leads:
        truth = truth_fields(ds, lead)
        preds = {}
        for name, (a_s, a_d) in inputs.items():
            ys_yd = []
            for layer, x in (("1to22", a_s), ("23to33", a_d)):
                onnx = os.path.join(XIHE, f"models/xihe_{layer}_{lead}day.onnx")
                tb = time.time()
                sess = ort.InferenceSession(onnx, providers=CUDA_PROVIDERS)
                tl = time.time() - tb
                xin = prep[layer].read_data(torch.from_numpy(x.copy()))
                tr = time.time()
                y = sess.run(None, {"input": xin})[0]
                tr = time.time() - tr
                mem = gpu_mem_mib()
                y = denorm[layer](torch.from_numpy(y)).numpy()[0]
                y[masks[layer]] = np.nan
                if name == "orig":
                    print(f"lead {lead:2d} {layer}: in {tuple(xin.shape)} out {tuple(y.shape)} "
                          f"load {tl:.1f}s run {tr:.1f}s gpu {mem} MiB providers {sess.get_providers()[0]}",
                          flush=True)
                ys_yd.append(y)
                del sess
            preds[name] = split_output(*ys_yd)

        for v in ("zos", "thetao", "so", "uo", "vo"):
            lv = [0] if v == "zos" else [0, 11, 22]  # surface, 92 m, 643 m
            for k in lv:
                sel = (lambda f: f) if v == "zos" else (lambda f, k=k: f[k])
                r = {"lead": lead, "var": v, "depth": 0.494 if v == "zos" else [0.494, 92.3, 643.6][lv.index(k)],
                     "persist": wmae(sel(t0[v]), sel(truth[v]), w),
                     "xihe": wmae(sel(preds["orig"][v]), sel(truth[v]), w)}
                if "ours" in preds:
                    r["xihe_ours"] = wmae(sel(preds["ours"][v]), sel(truth[v]), w)
                    r["orig_vs_ours"] = wmae(sel(preds["ours"][v]), sel(preds["orig"][v]), w)
                rows.append(r)
                print("  " + "  ".join(f"{a}={b:.5g}" if isinstance(b, float) else f"{a}={b}" for a, b in r.items()),
                      flush=True)

    import csv
    out = os.path.join(REPO, "Agent Report/Experiment data/xihe/xihe_sample_20190101_sanity.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader(); wr.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
