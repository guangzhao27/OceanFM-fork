#!/usr/bin/env python3
"""
Multi-step autoregressive rollout RMSE evaluation for OceanFM.

Loads a DeepSpeed ZeRO checkpoint and computes per-variable RMSE for
forecast lead times 1-12 steps on the held-out test dataset.

Usage (via the companion shell script):
    python scripts/IC2/eval_multistep_rmse.py \
        xarray.external_stats_path=... \
        xarray.ocean_mask_2d_path=... \
        xarray.ocean_mask_3d_path=... \
        "xarray.heldout_test_path=[...]" \
        aurora_model.stage=S \
        training.resume_checkpoint_path=<parent_dir> \
        training.checkpoint_tag=global_step56000 \
        training.max_rollout_steps=12 \
        training.rollout_stride=1
"""

import sys
import os
import copy
from pathlib import Path
from datetime import datetime, timedelta, timezone

# Add repo root to sys.path before any local imports
repo_root = Path(__file__).resolve().parent.parent.parent
print(f"Repo root: {repo_root}")
sys.path.append(str(repo_root))

import numpy as np
import torch
from omegaconf import OmegaConf, DictConfig
import hydra
import pandas as pd

from src.models.oasis import Batch, Metadata
from src.models.aurora_wrappers import build_aurora_model
from src.data.loaders import collate_xarray_aurora
from src.data.dataset import MultiXarrayNextStep
from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def rmse_ignore_nan(pred: torch.Tensor, tgt: torch.Tensor) -> float:
    """Compute RMSE over all positions where the target is finite."""
    mask = torch.isfinite(tgt)
    if not mask.any():
        return float("nan")
    diff2 = (pred - tgt).pow(2).masked_fill(~mask, 0.0)
    return torch.sqrt(diff2.sum() / mask.sum()).item()


def compute_per_var_rmse(
    pred: Batch,
    tgt: Batch,
    stats_2d: dict = None,
    stats_3d: dict = None,
) -> dict:
    """
    Return {var_key: rmse} for all surface and atmospheric variables.

    If stats_2d / stats_3d are provided the tensors are de-normalised before
    computing RMSE so the result is in physical units (e.g. °C, psu, m/s).
    Otherwise the RMSE is in normalised (z-score) units.

    De-normalisation for 2-D vars:   x_phys = x_norm * std + mean
    De-normalisation for 3-D vars:   x_phys[..., l, :, :] = x_norm[..., l, :, :] * std[l] + mean[l]
    (mean cancels in the difference so only std scales the RMSE)
    """
    metrics = {}
    for name, p in pred.surf_vars.items():
        if name in tgt.surf_vars:
            t = tgt.surf_vars[name]
            if stats_2d and name in stats_2d:
                std  = float(stats_2d[name]["std"])
                mean = float(stats_2d[name]["mean"])
                p = p * std + mean
                t = t * std + mean
            metrics[f"surf_{name}"] = rmse_ignore_nan(p, t)
    for name, p in pred.atmos_vars.items():
        if name in tgt.atmos_vars:
            t = tgt.atmos_vars[name]
            if stats_3d and name in stats_3d:
                std_arr  = torch.from_numpy(
                    np.asarray(stats_3d[name]["std"],  dtype=np.float32)
                ).to(p.device).reshape(1, 1, -1, 1, 1)   # (1,1,L,1,1)
                mean_arr = torch.from_numpy(
                    np.asarray(stats_3d[name]["mean"], dtype=np.float32)
                ).to(p.device).reshape(1, 1, -1, 1, 1)
                p = p * std_arr + mean_arr
                t = t * std_arr + mean_arr
            metrics[f"atmos_{name}"] = rmse_ignore_nan(p, t)
    return metrics


def batch_to_device(batch: Batch, device: torch.device) -> Batch:
    """Move all tensor fields of a Batch to *device*."""
    surf   = {k: v.to(device) for k, v in batch.surf_vars.items()}
    atmos  = {k: v.to(device) for k, v in batch.atmos_vars.items()}
    static = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in batch.static_vars.items()
    }
    return Batch(surf_vars=surf, atmos_vars=atmos,
                 static_vars=static, metadata=batch.metadata)


def advance_batch(current_in: Batch, pred: Batch) -> Batch:
    """
    Shift the history window forward by one step for autoregressive rollout.

    For history size H (e.g. H=2, frames at [t-1, t]):
        new input = [frames[1:], prediction]  → [t, t+1_pred]

    Args:
        current_in: the current input Batch with H history frames
        pred:       the model prediction (1 time step output)

    Returns:
        A new Batch ready to be fed as input for the next rollout step.
    """
    # Shift along the time dimension (dim=1 for both 2-D and 3-D variables)
    new_surf = {
        k: torch.cat([v[:, 1:], pred.surf_vars[k]], dim=1)
        for k, v in current_in.surf_vars.items()
    }
    new_atmos = {
        k: torch.cat([v[:, 1:], pred.atmos_vars[k]], dim=1)
        for k, v in current_in.atmos_vars.items()
    }

    # Advance metadata timestamps by ~1 month (ocean data is monthly)
    one_month = timedelta(days=30)
    new_times = tuple(t + one_month for t in current_in.metadata.time)
    new_meta = Metadata(
        lat=current_in.metadata.lat,
        lon=current_in.metadata.lon,
        time=new_times,
        atmos_levels=current_in.metadata.atmos_levels,
    )
    return Batch(
        surf_vars=new_surf,
        atmos_vars=new_atmos,
        static_vars=current_in.static_vars,
        metadata=new_meta,
    )


# ---------------------------------------------------------------------------
# Core evaluation loop
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_multistep_eval(
    model,
    dataset: MultiXarrayNextStep,
    test_indices: list,
    device: torch.device,
    max_steps: int = 12,
    stride: int = 1,
    use_bf16: bool = True,
    max_samples: int = 0,
    stats_2d: dict = None,
    stats_3d: dict = None,
) -> dict:
    """
    Autoregressive rollout evaluation over all starting points in *test_indices*.

    For a starting global index *g*, the ground-truth target at step *k* is the
    target field returned by dataset[g + k - 1], i.e.
        dataset[g + k - 1][1]  →  (inp_dummy, tgt_at_step_k)

    This relies on the fact that consecutive global indices within a single file
    correspond to consecutive time steps.

    Args:
        model:        model to evaluate (must be in model.eval() state)
        dataset:      MultiXarrayNextStep instance (full dataset, not a Subset)
        test_indices: list of global indices belonging to the test split
        device:       torch device
        max_steps:    number of forecast lead times to evaluate (default 12)
        stride:       stride between rollout starting points (default 1)
        use_bf16:     use bfloat16 autocast on CUDA
        max_samples:  cap the number of starting points processed (0 = no cap)

    Returns:
        dict  {step (int): {var_key (str): mean_rmse (float)}}
    """
    model.eval()

    # Accumulate RMSE values: step -> var_key -> [float, ...]
    step_accum: dict = {s: {} for s in range(1, max_steps + 1)}

    starting_points = test_indices[::stride]
    if max_samples and max_samples > 0:
        starting_points = starting_points[:max_samples]
    n_total = len(starting_points)
    print_every = max(1, n_total // 20)
    print(
        f"Evaluating {n_total} rollout starting points "
        f"(test_size={len(test_indices)}, stride={stride}, max_samples={max_samples or 'all'})"
    )

    n_dataset = len(dataset)

    for i_sp, g in enumerate(starting_points):
        if i_sp % print_every == 0:
            print(f"  [{i_sp:4d}/{n_total}]  global_idx={g}")

        # Ensure enough room for the full rollout within the dataset
        if g + max_steps - 1 >= n_dataset:
            continue

        # Check that all indices g … g+max_steps-1 belong to the same file.
        # This avoids spurious cross-file rollouts where time is discontinuous.
        file_idx_start, _ = dataset._index[g]
        file_idx_end,   _ = dataset._index[g + max_steps - 1]
        if file_idx_start != file_idx_end:
            continue

        # Load initial condition: inp = [X_{t-1}, X_t], tgt = X_{t+1}
        try:
            inp_dict, tgt_dict_1 = dataset[g]
        except Exception as exc:
            print(f"  Skip g={g}: {exc}")
            continue

        # Collate into batch-of-1 Batch objects
        batch_in, _ = collate_xarray_aurora([(inp_dict, tgt_dict_1)])
        current_in  = batch_to_device(batch_in, device)

        # ----------------------------------------------------------------
        # Autoregressive rollout for steps 1 … max_steps
        # ----------------------------------------------------------------
        for step in range(1, max_steps + 1):
            target_idx = g + step - 1

            # Fetch ground truth for this step
            try:
                _, tgt_dict_k = dataset[target_idx]
            except Exception as exc:
                print(f"  Step {step} skip, g={g}: {exc}")
                break

            # Build target Batch (inp_dict is reused as a dummy input)
            _, batch_tgt_k = collate_xarray_aurora([(inp_dict, tgt_dict_k)])
            batch_tgt_k = batch_to_device(batch_tgt_k, device)

            # Forward pass
            if use_bf16 and device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    pred = model(current_in)
            else:
                pred = model(current_in)

            # Accumulate per-variable RMSE (physical units when stats provided)
            rmse_dict = compute_per_var_rmse(pred, batch_tgt_k,
                                             stats_2d=stats_2d, stats_3d=stats_3d)
            for var, val in rmse_dict.items():
                if not (val != val):  # skip NaN
                    step_accum[step].setdefault(var, []).append(val)

            # Advance input window for next step
            current_in = advance_batch(current_in, pred)

    # Average accumulated RMSE values over all starting points
    results = {}
    for step, var_dict in step_accum.items():
        results[step] = {
            var: float(np.mean(vals))
            for var, vals in var_dict.items()
            if vals
        }
    return results


# ---------------------------------------------------------------------------
# Hydra entry point
# ---------------------------------------------------------------------------

@hydra.main(
    version_base=None,
    config_path="../../configs",
    config_name="deepspeed_config",
)
def main(cfg: DictConfig) -> None:
    print("=" * 80)
    print("OceanFM: Multi-Step Forecast RMSE Evaluation (Steps 1–12)")
    print("=" * 80)

    xcfg      = cfg.xarray
    model_cfg = cfg.model_stages[cfg.aurora_model.stage]
    train_cfg = cfg.training

    # ---- Resolve evaluation parameters ----
    checkpoint_parent = str(train_cfg.resume_checkpoint_path)
    checkpoint_tag    = str(getattr(train_cfg, "checkpoint_tag",    "global_step56000"))
    max_steps         = int(getattr(train_cfg, "max_rollout_steps", 12))
    rollout_stride    = int(getattr(train_cfg, "rollout_stride",    1))
    max_samples       = int(getattr(train_cfg, "max_rollout_samples", 0))
    output_dir        = str(getattr(train_cfg, "output_dir",        checkpoint_parent))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device          : {device}")
    print(f"Checkpoint dir  : {checkpoint_parent}")
    print(f"Checkpoint tag  : {checkpoint_tag}")
    print(f"Max rollout steps: {max_steps}")
    print(f"Rollout stride  : {rollout_stride}")
    print(f"Max samples     : {max_samples or 'all'}")
    print(f"Output dir      : {output_dir}")

    # ---- Build model ----
    print("\nBuilding model …")
    model = build_aurora_model(xcfg, model_cfg, use_small_model=False)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total_params / 1e6:.1f}M")

    # ---- Load checkpoint ----
    print(f"\nLoading checkpoint: {checkpoint_parent}  [tag={checkpoint_tag}]")
    try:
        state_dict = get_fp32_state_dict_from_zero_checkpoint(
            checkpoint_parent, tag=checkpoint_tag
        )
        model.load_state_dict(state_dict)
        print("  Loaded DeepSpeed ZeRO checkpoint successfully.")
    except Exception as exc:
        print(f"  ZeRO loading failed ({exc}). Trying pytorch_model.pt …")
        pt_path = os.path.join(checkpoint_parent, checkpoint_tag, "pytorch_model.pt")
        if not os.path.exists(pt_path):
            pt_path = os.path.join(checkpoint_parent, "model.pt")
        state_dict = torch.load(pt_path, map_location=device)
        model.load_state_dict(state_dict)
        print(f"  Loaded weights from {pt_path}")

    model = model.to(device)
    model.eval()

    # ---- Build held-out test dataset ----
    heldout_paths = list(xcfg.heldout_test_path)
    if not heldout_paths:
        raise ValueError(
            "xarray.heldout_test_path must be set to the list of test zarr/nc files."
        )
    print(f"\nHeld-out test files ({len(heldout_paths)}):")
    for p in heldout_paths:
        print(f"  {p}")

    # Use ALL data in the held-out files (train_frac=0, val_frac=0 → test split = 100%)
    xcfg_test = OmegaConf.merge(xcfg, {"train_frac": 0.0, "val_frac": 0.0})

    print("\nBuilding test dataset …")
    test_dataset = MultiXarrayNextStep(
        file_paths=heldout_paths,
        cfg=xcfg_test,
        external_stats_path=xcfg.external_stats_path,
        ocean_mask_2d_path=xcfg.ocean_mask_2d_path,
        ocean_mask_3d_path=xcfg.ocean_mask_3d_path,
        normalise_inputs=bool(xcfg.normalise_inputs),
        normalise_targets=bool(xcfg.normalise_targets),
    )
    test_indices = test_dataset.get_split("test")
    print(f"  Total dataset samples : {len(test_dataset)}")
    print(f"  Test split samples    : {len(test_indices)}")

    # ---- Extract per-variable stats for de-normalisation ----
    # Stats are shared across all files; grab from the first single dataset.
    stats_2d = test_dataset.single_datasets[0].stats_2d
    stats_3d = test_dataset.single_datasets[0].stats_3d
    print("  De-normalisation stats loaded (RMSE will be in physical units).")

    # ---- Run multi-step rollout evaluation ----
    print(f"\nRunning {max_steps}-step autoregressive rollout …")
    results = run_multistep_eval(
        model=model,
        dataset=test_dataset,
        test_indices=test_indices,
        device=device,
        max_steps=max_steps,
        stride=rollout_stride,
        use_bf16=bool(train_cfg.use_bf16),
        max_samples=max_samples,
        stats_2d=stats_2d,
        stats_3d=stats_3d,
    )

    # ---- Print per-variable, per-step RMSE ----
    print("\n" + "=" * 80)
    print("RESULTS: Per-Step RMSE (physical / de-normalised units)")
    print("=" * 80)

    all_var_keys = sorted(results.get(1, {}).keys())
    for var_key in all_var_keys:
        print(f"\n{var_key}:")
        for step in range(1, max_steps + 1):
            val = results.get(step, {}).get(var_key, float("nan"))
            print(f"  Step {step:2d}: {val:.6f}")

    # ---- Save results to CSV ----
    os.makedirs(output_dir, exist_ok=True)
    rows = []
    for step in range(1, max_steps + 1):
        row = {"step": step}
        row.update(results.get(step, {}))
        rows.append(row)

    df = pd.DataFrame(rows).set_index("step")
    csv_path = os.path.join(output_dir, f"multistep_rmse_{checkpoint_tag}.csv")
    df.to_csv(csv_path)
    print(f"\nResults saved to: {csv_path}")
    print("\n" + df.to_string())

    print("\n" + "=" * 80)
    print("Evaluation complete.")
    print("=" * 80)


if __name__ == "__main__":
    # Strip DeepSpeed's injected --local_rank argument so Hydra doesn't choke on it
    filtered_argv = []
    i = 0
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg.startswith("--local_rank"):
            i += 1
            if "=" not in arg and i < len(sys.argv) and not sys.argv[i].startswith("--"):
                i += 1
        else:
            filtered_argv.append(arg)
            i += 1
    sys.argv = filtered_argv
    main()
