from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from src.data.dataset import XarrayNextStepFromPath
from src.data.loaders import collate_xarray_aurora
from src.data.vertical_packing import FAMILY_SLICES, PACKED_LEVEL_COUNT
from src.data.vertical_packing import get_variable_family
from src.models.oasis import OASIS
from src.train.loss import next_step_loss


def _log(stage: str, payload: dict):
    print(json.dumps({"stage": stage, **payload}, default=str), flush=True)


def _set_seed(seed: int = 7):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_first_data_path(xcfg) -> str:
    paths = list(xcfg.get("data_paths", []) or [])
    if paths:
        return str(paths[0])

    train_list = Path("/hpcgpfs01/scratch/nmaheshwa/OASIS-zarr/train_file_list.txt")
    if not train_list.exists():
        raise FileNotFoundError(f"No xarray.data_paths configured and train list missing: {train_list}")
    rel = train_list.read_text().strip().splitlines()[0].strip()
    return str(Path("/hpcgpfs01/scratch/nmaheshwa/OASIS-zarr") / rel)


def _count_by_family(mask: torch.Tensor) -> dict[str, int]:
    out: dict[str, int] = {}
    for fam, sl in FAMILY_SLICES.items():
        out[fam] = int(mask[:, :, sl, :, :].sum().item())
    return out


def _check_target_mask_contract(name: str, mask: torch.Tensor) -> None:
    if int(mask.shape[2]) != PACKED_LEVEL_COUNT:
        raise ValueError(f"Target mask for {name} must have C=34; got {mask.shape}")
    family = get_variable_family(name)
    sl = FAMILY_SLICES[family]
    outside = torch.ones(PACKED_LEVEL_COUNT, dtype=torch.bool, device=mask.device)
    outside[sl] = False
    if torch.any(mask[:, :, outside, :, :]):
        raise ValueError(
            f"Target mask for variable '{name}' (family={family}) has valid cells outside its family slice."
        )


def main() -> int:
    _set_seed(7)

    cfg = OmegaConf.load("configs/deepspeed_config.yaml")
    xcfg = cfg.xarray
    stage_cfg = cfg.model_stages[cfg.aurora_model.stage]

    data_path = _resolve_first_data_path(xcfg)
    _log("config", {
        "data_path": data_path,
        "external_stats_path": str(xcfg.external_stats_path),
        "target_var_2d_names": list(xcfg.get("target_var_2d_names", []) or []),
        "target_var_3d_names": list(xcfg.get("target_var_3d_names", []) or []),
        "input_var_2d_names": list(xcfg.get("input_var_2d_names", []) or []),
        "input_var_3d_names": list(xcfg.get("input_var_3d_names", []) or []),
        "target_loss_weights_2d": dict(xcfg.get("target_loss_weights_2d", {}) or {}),
        "target_loss_weights_3d": dict(xcfg.get("target_loss_weights_3d", {}) or {}),
    })

    dataset = XarrayNextStepFromPath(
        data_path=data_path,
        cfg=xcfg,
        external_stats_path=str(xcfg.external_stats_path),
        ocean_mask_2d_path=str(xcfg.ocean_mask_2d_path),
        ocean_mask_3d_path=str(xcfg.ocean_mask_3d_path),
        land_mask_2d_path=str(xcfg.land_mask_2d_path),
        land_mask_3d_path=str(xcfg.land_mask_3d_path),
        atmosphere_mask_2d_path=str(xcfg.atmosphere_mask_2d_path),
        atmosphere_mask_3d_path=str(xcfg.atmosphere_mask_3d_path),
        normalise_inputs=bool(xcfg.normalise_inputs),
        normalise_targets=bool(xcfg.normalise_targets),
        decode_times=False,
        lat_ascending=False,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_xarray_aurora)

    batch_in, batch_tgt = next(iter(loader))

    surf_inputs = tuple(getattr(xcfg, "input_var_2d_names", ()) or xcfg.var_2d_names)
    atmos_inputs = tuple(getattr(xcfg, "input_var_3d_names", ()) or xcfg.var_3d_names)

    model = OASIS(
        surf_vars=tuple(surf_inputs),
        static_vars=tuple(xcfg.static_names),
        atmos_vars=tuple(atmos_inputs),
        encoder_depths=tuple(stage_cfg.encoder_depths),
        decoder_depths=tuple(stage_cfg.decoder_depths),
        encoder_num_heads=tuple(stage_cfg.encoder_num_heads),
        decoder_num_heads=tuple(stage_cfg.decoder_num_heads),
        latent_levels=int(stage_cfg.latent_levels),
        patch_size=int(stage_cfg.patch_size),
        embed_dim=int(stage_cfg.embed_dim),
        num_heads=int(stage_cfg.num_heads),
        bf16_mode=False,
        max_history_size=int(stage_cfg.max_history_size),
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.train()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    batch_in = batch_in.to(device)
    batch_tgt = batch_tgt.to(device)

    before_payload = {
        "device": str(device),
        "dtype": str(next(model.parameters()).dtype),
        "input_var_names_2d": sorted(batch_in.surf_vars.keys()),
        "input_var_names_3d": sorted(batch_in.atmos_vars.keys()),
        "target_var_names_2d": sorted(batch_tgt.surf_vars.keys()),
        "target_var_names_3d": sorted(batch_tgt.atmos_vars.keys()),
        "surface_shapes": {k: list(v.shape) for k, v in batch_in.surf_vars.items()},
        "packed_3d_shapes": {k: list(v.shape) for k, v in batch_in.atmos_vars.items()},
        "mask_shapes": {k: list(v.shape) for k, v in (batch_in.atmos_masks or {}).items()},
        "valid_counts_per_family_input": {
            k: _count_by_family(m) for k, m in (batch_in.atmos_masks or {}).items()
        },
    }
    if torch.cuda.is_available():
        before_payload["gpu_mem_allocated_bytes"] = int(torch.cuda.memory_allocated(device))
        before_payload["gpu_mem_reserved_bytes"] = int(torch.cuda.memory_reserved(device))
    _log("before_forward", before_payload)

    # Validate target mask contract by variable family.
    for name, m in (batch_tgt.atmos_masks or {}).items():
        _check_target_mask_contract(name, m)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    opt.zero_grad(set_to_none=True)

    pred = model(batch_in)

    before_loss_per_var = {}
    for name, t in batch_tgt.surf_vars.items():
        p = pred.surf_vars[name]
        m = batch_tgt.surf_masks[name]
        before_loss_per_var[name] = {
            "prediction_shape": list(p.shape),
            "target_shape": list(t.shape),
            "target_mask_shape": list(m.shape),
            "valid_elements": int(m.sum().item()),
            "finite_prediction": bool(torch.isfinite(p).all()),
            "finite_target": bool(torch.isfinite(t).all()),
            "family_slice": "surface",
        }
    for name, t in batch_tgt.atmos_vars.items():
        p = pred.atmos_vars[name]
        m = batch_tgt.atmos_masks[name]
        before_loss_per_var[name] = {
            "prediction_shape": list(p.shape),
            "target_shape": list(t.shape),
            "target_mask_shape": list(m.shape),
            "valid_elements": int(m.sum().item()),
            "finite_prediction": bool(torch.isfinite(p).all()),
            "finite_target": bool(torch.isfinite(t).all()),
            "family_slice": get_variable_family(name),
        }

    after_fwd_payload = {
        "prediction_var_names_2d": sorted(pred.surf_vars.keys()),
        "prediction_var_names_3d": sorted(pred.atmos_vars.keys()),
        "prediction_shapes_2d": {k: list(v.shape) for k, v in pred.surf_vars.items()},
        "prediction_shapes_3d": {k: list(v.shape) for k, v in pred.atmos_vars.items()},
        "target_shapes_2d": {k: list(v.shape) for k, v in batch_tgt.surf_vars.items()},
        "target_shapes_3d": {k: list(v.shape) for k, v in batch_tgt.atmos_vars.items()},
        "finite_pred": {k: bool(torch.isfinite(v).all()) for k, v in pred.atmos_vars.items()},
        "finite_tgt": {k: bool(torch.isfinite(v).all()) for k, v in batch_tgt.atmos_vars.items()},
        "before_loss_per_variable": before_loss_per_var,
    }
    _log("after_forward", after_fwd_payload)

    loss_weights = {
        "surface": dict(xcfg.get("target_loss_weights_2d", {}) or {}),
        "atmos": dict(xcfg.get("target_loss_weights_3d", {}) or {}),
    }
    loss, breakdown = next_step_loss(pred, batch_tgt, loss_weights=loss_weights, return_breakdown=True)
    _log(
        "after_loss",
        {
            "finite": bool(torch.isfinite(loss)),
            "losses": breakdown,
        },
    )

    loss.backward()
    first_bad = None
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        if not torch.isfinite(param.grad).all():
            first_bad = name
            break
    _log("after_backward", {"all_grads_finite": first_bad is None, "first_bad_grad_param": first_bad})

    opt.step()
    peak_mem = None
    if torch.cuda.is_available():
        peak_mem = int(torch.cuda.max_memory_allocated(device))
    _log("after_optimizer_step", {"completed": True, "peak_gpu_mem_allocated_bytes": peak_mem})

    # Decoder currently still emits heads for all input vars; loss ignores non-target vars.
    extra_pred_3d = sorted(set(pred.atmos_vars.keys()) - set(batch_tgt.atmos_vars.keys()))
    extra_pred_2d = sorted(set(pred.surf_vars.keys()) - set(batch_tgt.surf_vars.keys()))
    _log("decoder_efficiency_note", {
        "extra_prediction_heads_2d": extra_pred_2d,
        "extra_prediction_heads_3d": extra_pred_3d,
        "note": "Non-target heads currently produced but excluded from loss.",
    })

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
