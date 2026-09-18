"""
Reconstruct the TRUE validation-loss curve for an OASIS run.

Why this exists: the val loss recorded during training (and therefore the whole
wandb curve) predates commit 1a33e27 and is meaningless — it included the 8
unconstrained ERA5 forcing outputs, so it climbed 48 -> 343 while the model was
in fact fine. The only way to get a real curve is to re-evaluate the stored
checkpoints with the corrected loss.

Cost note — the loop is inverted on purpose. Reading one ERA5+GLORYS window from
zarr costs ~20 s and dominates everything; a forward pass is a few seconds. So
the OUTER loop is over samples and the INNER loop is over checkpoints: each
window is read once and then scored by every checkpoint. The naive ordering
(outer=checkpoint) would re-read the whole subset 26 times — hours of pure I/O.

All 26 state dicts are reconstructed once up front and parked on the CPU in
bf16 (~0.26 GB each), then swapped into a single GPU model per evaluation.

Usage:
    python scripts/eval_oasis_val_curve.py \
        --checkpoint checkpoints/oasis_d26_S_run01 --n-samples 20
"""
import argparse
import gc
import re
import sys
from collections import defaultdict
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
sys.path.append(str(repo_root))

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint

from src.models.oasis_wrappers import build_oasis_model
from src.models.oasis import Batch as OASISBatch
from src.data.era5_glorys_dataset import Era5GlorysZarrDataset
from src.data.loaders import collate_xarray_aurora
from src.train.loss import _crop_to_pred

# The level set every checkpoint in this run was trained on (includes native
# level 49, which carries no ocean — harmless here, it just contributes nothing).
LEGACY_D26 = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
              32, 34, 36, 38, 40, 42, 44, 46, 48, 49]


def patch_oasis_batch():
    """Dataset owns normalisation; keep lat/lon fp32 under bf16. Same as training."""
    OASISBatch.normalise = lambda self, surf_stats=None: self
    OASISBatch.unnormalise = lambda self, surf_stats=None: self

    def _type_data_only(self, t):
        _c = lambda x: x.type(t) if torch.is_floating_point(x) else x
        return OASISBatch(
            surf_vars={k: _c(v) for k, v in self.surf_vars.items()},
            static_vars={k: _c(v) for k, v in self.static_vars.items()},
            atmos_vars={k: _c(v) for k, v in self.atmos_vars.items()},
            metadata=self.metadata,
        )
    OASISBatch.type = _type_data_only


def _fix_key(k):
    k = k.replace("._checkpoint_wrapped_module", "")
    for p in ("module.", "_forward_module."):
        if k.startswith(p):
            k = k[len(p):]
    return k


def masked_mse(pred, tgt, dim, valid):
    diff2 = (pred - tgt).pow(2).masked_fill(~valid, 0.0)
    return diff2.sum(dim=dim) / valid.sum(dim=dim).clamp_min(1)


def list_tags(ckpt_dir, spec):
    """'all' | 'every:N' | explicit comma-separated steps or tags."""
    tags = sorted(
        (p.name for p in Path(ckpt_dir).iterdir()
         if p.is_dir() and p.name.startswith("global_step")),
        key=lambda t: int(t.replace("global_step", "")),
    )
    if spec == "all":
        return tags
    if spec.startswith("every:"):
        return tags[::int(spec.split(":", 1)[1])]
    want = [s.strip() for s in spec.split(",") if s.strip()]
    want = [w if w.startswith("global_step") else f"global_step{w}" for w in want]
    missing = [w for w in want if w not in tags]
    if missing:
        raise ValueError(f"no such checkpoint in {ckpt_dir}: {missing}")
    return sorted(want, key=lambda t: int(t.replace("global_step", "")))


def parse_train_loss(log_dir):
    """Average train loss per global_step from the SLURM logs.

    Every rank prints its own line, so the same step appears up to 4 times;
    those are averaged. Returns a DataFrame(step, train_loss).
    """
    pat = re.compile(r"step (\d+) \| step loss [\d.]+ \| avg loss ([\d.]+)")
    acc = defaultdict(list)
    for f in Path(log_dir).glob("oasis_era5_glorys_*.out"):
        for line in f.read_text(errors="ignore").splitlines():
            for step, loss in pat.findall(line):
                acc[int(step)].append(float(loss))
    if not acc:
        return None
    return pd.DataFrame(
        [{"step": s, "train_loss": float(np.mean(v))} for s, v in sorted(acc.items())]
    )


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/oasis_era5_glorys_config.yaml")
    ap.add_argument("--checkpoint", default="checkpoints/oasis_d26_S_run01")
    ap.add_argument("--tags", default="all", help="'all' or 'every:N'")
    ap.add_argument("--n-samples", type=int, default=20)
    ap.add_argument("--val-seed", type=int, default=4321)
    ap.add_argument("--output-dir", default="Agent Report/high-res")
    ap.add_argument(
        "--data-dir", default="Agent Report/Experiment data/high-res",
        help="Where CSV/NPZ go. Kept separate from --output-dir (figures) "
             "because the bulk arrays are large and git-ignored, while the "
             "PNGs are report figures that DO get committed.")
    ap.add_argument("--log-dir", default="logs")
    args = ap.parse_args()

    cfg = OmegaConf.load(args.config)
    xcfg = cfg.xarray
    model_cfg = cfg.model_stages[cfg.aurora_model.stage]
    # Evaluate on the geometry the checkpoints were trained with, and keep the
    # targets finite so the ocean mask can be applied explicitly below.
    xcfg.depth_indices = LEGACY_D26
    xcfg.mask_land_in_targets = False

    exclude = set(xcfg.get("exclude_vars_from_loss", []) or [])
    ocean_2d = [v for v in xcfg.var_2d_names if v not in exclude]
    ocean_3d = list(xcfg.var_3d_names)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    tags = list_tags(args.checkpoint, args.tags)
    print(f"Checkpoints: {len(tags)}  ({tags[0]} .. {tags[-1]})")
    patch_oasis_batch()

    print(f"\nBuilding val dataset (years {list(xcfg.val_years)}) ...")
    val_paths = [str(Path(xcfg.zarr_dir) / xcfg.zarr_pattern.format(year=y))
                 for y in sorted(xcfg.val_years)]
    val_ds = Era5GlorysZarrDataset(
        val_paths, cfg=xcfg,
        external_stats_path=str(xcfg.external_stats_path),
        ocean_mask_2d_path=str(xcfg.ocean_mask_2d_path),
        ocean_mask_3d_path=str(xcfg.ocean_mask_3d_path),
        normalise_inputs=True, normalise_targets=True,
    )
    g = torch.Generator().manual_seed(args.val_seed)
    idxs = torch.randperm(len(val_ds), generator=g)[:args.n_samples].tolist()
    print(f"val_ds {len(val_ds)} windows -> scoring {len(idxs)} "
          f"(seed {args.val_seed}, the subset training validated on)")

    # ---- Reconstruct every checkpoint once, park on CPU in bf16 ----
    print(f"\nReconstructing {len(tags)} checkpoints (one-time) ...")
    states = {}
    for i, tag in enumerate(tags, 1):
        sd = get_fp32_state_dict_from_zero_checkpoint(args.checkpoint, tag=tag)
        states[tag] = {_fix_key(k): v.to(torch.bfloat16) for k, v in sd.items()}
        del sd
        gc.collect()
        print(f"  [{i}/{len(tags)}] {tag}")

    model = build_oasis_model(xcfg, model_cfg, use_small_model=False)
    model = model.to(device).to(torch.bfloat16).eval()

    m2d = val_ds.ocean_mask_2d.to(device)
    m3d = val_ds.ocean_mask_3d.to(device)

    # ---- Outer: samples (expensive to read). Inner: checkpoints (cheap). ----
    tot_all = defaultdict(float)
    tot_ocean = defaultdict(float)
    for si, idx in enumerate(idxs, 1):
        inp, tgt = val_ds[idx]
        batch_in, batch_tgt = collate_xarray_aurora([(inp, tgt)])
        batch_tgt = batch_tgt.to(device)

        for tag in tags:
            model.load_state_dict(states[tag], strict=False)
            pred = model(batch_in)
            l_all = l_oc = 0.0
            for name in ocean_2d:
                p = pred.surf_vars[name].float()
                t = _crop_to_pred(batch_tgt.surf_vars[name], p).float()
                ov = _crop_to_pred(m2d, p).bool().expand_as(t)
                l_all += float(masked_mse(p, t, (-2, -1), torch.isfinite(t)).mean())
                l_oc += float(masked_mse(p, t, (-2, -1), ov).mean())
            for name in ocean_3d:
                p = pred.atmos_vars[name].float()
                t = _crop_to_pred(batch_tgt.atmos_vars[name], p).float()
                ov = _crop_to_pred(m3d, p).bool().expand_as(t)
                l_all += float(masked_mse(p, t, (-3, -2, -1), torch.isfinite(t)).mean())
                l_oc += float(masked_mse(p, t, (-3, -2, -1), ov).mean())
            tot_all[tag] += l_all
            tot_ocean[tag] += l_oc
            del pred
        del batch_in, batch_tgt
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  [sample {si}/{len(idxs)}] scored by all {len(tags)} checkpoints",
              flush=True)

    n = len(idxs)
    df = pd.DataFrame([
        {"tag": t, "step": int(t.replace("global_step", "")),
         "val_loss_all_grid": tot_all[t] / n, "val_loss_ocean": tot_ocean[t] / n}
        for t in tags
    ]).sort_values("step").reset_index(drop=True)

    csv = data_dir / "val_curve_true.csv"
    df.to_csv(csv, index=False)
    print(f"\n{df.to_string(index=False)}")
    print(f"[table] wrote {csv}")

    best = df.loc[df["val_loss_ocean"].idxmin()]
    print(f"\n*** best by TRUE ocean-only val loss: {best['tag']} "
          f"({best['val_loss_ocean']:.4f}) ***")
    print(f"    latest checkpoint: {df.iloc[-1]['tag']} "
          f"({df.iloc[-1]['val_loss_ocean']:.4f})")

    # ---- Plot, with the training-loss curve for context ----
    train = parse_train_loss(args.log_dir)
    fig, ax = plt.subplots(figsize=(10, 6))
    if train is not None:
        ax.plot(train["step"], train["train_loss"], lw=0.8, alpha=0.45,
                color="gray", label="train loss (all-grid, from logs)")
    ax.plot(df["step"], df["val_loss_all_grid"], marker="o", ms=4,
            label="val loss, all-grid (comparable to train)")
    ax.plot(df["step"], df["val_loss_ocean"], marker="s", ms=4,
            label="val loss, ocean-only")
    ax.axvline(best["step"], ls=":", c="k", lw=1)
    ax.annotate(f"best ocean-only\n{best['tag']}", xy=(best["step"], best["val_loss_ocean"]),
                xytext=(8, 18), textcoords="offset points", fontsize=8)
    ax.set_xlabel("global step")
    ax.set_ylabel("loss (z-score MSE, ocean variables)")
    ax.set_title("OASIS oasis_d26_S_run01 — TRUE validation curve\n"
                 "recomputed with exclude_vars; the wandb curve (48→343) was a metric bug",
                 fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    png = out_dir / "val_curve_true.png"
    fig.savefig(png, dpi=140)
    plt.close(fig)
    print(f"[plot] wrote {png}")


if __name__ == "__main__":
    main()
