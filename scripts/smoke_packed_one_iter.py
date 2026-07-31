from __future__ import annotations

import json
import random
import tempfile
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
import xarray as xr
from torch.utils.data import DataLoader

from configs.xarray_config import XarrayConfig
from src.data.dataset import XarrayNextStep, open_xarray
from src.data.loaders import collate_xarray_aurora
from src.data.vertical_packing import FAMILY_SLICES, PACKED_LEVEL_COUNT
from src.models.oasis import OASIS
from src.train.loss import next_step_loss


def _log(stage: str, payload: dict[str, Any]) -> None:
    print(json.dumps({"stage": stage, **payload}, default=str), flush=True)


def _set_seed(seed: int = 7) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _reset_shared_masks() -> None:
    XarrayNextStep._shared_ocean_mask_2d = None
    XarrayNextStep._shared_ocean_mask_3d = None
    XarrayNextStep._shared_land_mask_2d = None
    XarrayNextStep._shared_land_mask_3d = None
    XarrayNextStep._shared_atmosphere_mask_2d = None
    XarrayNextStep._shared_atmosphere_mask_3d = None


def _build_real_on_disk_batch(tmp: Path):
    ocean_levels = np.arange(20, dtype=np.float32)
    soil_levels = np.array([0.01, 0.09, 0.58, 1.36, 3.58], dtype=np.float32)
    pressure_levels = np.array([1000, 925, 850, 700, 600, 500, 400, 300, 200], dtype=np.float32)

    ds = xr.Dataset(
        data_vars={
            "thetao": (("time", "ocean_depth", "lat", "lon"), np.full((3, 20, 64, 128), 12.0, dtype=np.float32)),
            "tsl": (("time", "soil_depth", "lat", "lon"), np.full((3, 5, 64, 128), 15.0, dtype=np.float32)),
            "ua": (("time", "pressure", "lat", "lon"), np.full((3, 9, 64, 128), 20.0, dtype=np.float32)),
            "tos": (("time", "lat", "lon"), np.full((3, 64, 128), 5.0, dtype=np.float32)),
        },
        coords={
            "time": np.array([0, 1, 2], dtype=np.int32),
            "ocean_depth": ocean_levels,
            "soil_depth": soil_levels,
            "pressure": pressure_levels,
            "lat": np.linspace(60, -60, 64, dtype=np.float32),
            "lon": np.linspace(0, 360 - (360 / 128), 128, dtype=np.float32),
        },
    )
    data_path = tmp / "sample.nc"
    ds.to_netcdf(data_path)

    mask2d_path = tmp / "mask2d.nc"
    ocean3d_path = tmp / "ocean3d.nc"
    land3d_path = tmp / "land3d.nc"
    atmos3d_path = tmp / "atmos3d.nc"

    xr.Dataset({"mask": (("lat", "lon"), np.ones((64, 128), dtype=np.int8))}).to_netcdf(mask2d_path)
    xr.Dataset({"mask": (("ocean_depth", "lat", "lon"), np.ones((20, 64, 128), dtype=np.int8))}, coords={"ocean_depth": ocean_levels}).to_netcdf(ocean3d_path)
    xr.Dataset({"mask": (("soil_depth", "lat", "lon"), np.ones((5, 64, 128), dtype=np.int8))}, coords={"soil_depth": soil_levels}).to_netcdf(land3d_path)
    xr.Dataset({"mask": (("pressure", "lat", "lon"), np.ones((9, 64, 128), dtype=np.int8))}, coords={"pressure": pressure_levels}).to_netcdf(atmos3d_path)

    cfg = XarrayConfig(
        var_2d_names=("tos",),
        var_3d_names=("thetao", "tsl", "ua"),
        land_var_3d_names=("tsl",),
        atmosphere_var_3d_names=("ua",),
        select_levels=[int(v) for v in pressure_levels.tolist()],
        static_names=(),
        history=2,
        horizon=1,
        step=1,
    )

    stats3d = {
        "thetao": {"mean": np.full(20, 10.0, dtype=np.float32), "std": np.full(20, 2.0, dtype=np.float32), "levels": ocean_levels},
        "tsl": {"mean": np.full(5, 5.0, dtype=np.float32), "std": np.full(5, 5.0, dtype=np.float32), "levels": soil_levels},
        "ua": {"mean": np.full(9, 2.0, dtype=np.float32), "std": np.full(9, 2.0, dtype=np.float32), "levels": pressure_levels},
    }

    ds_disk = open_xarray(str(data_path), decode_times=False, lat_ascending=False)
    dataset = XarrayNextStep(
        ds_disk,
        cfg,
        external_stats_2d={"tos": {"mean": 0.0, "std": 1.0}},
        external_stats_3d=stats3d,
        ocean_mask_2d_path=str(mask2d_path),
        ocean_mask_3d_path=str(ocean3d_path),
        land_mask_3d_path=str(land3d_path),
        atmosphere_mask_3d_path=str(atmos3d_path),
        normalise_inputs=True,
        normalise_targets=True,
    )

    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_xarray_aurora)
    return next(iter(loader))


def _classify_failure(tb: str) -> str:
    if "stack expects each tensor to be equal size" in tb:
        return "1. Encoder stacking failure"
    if "levels_expansion" in tb or "atmos_levels_embed" in tb:
        return "2. Level-embedding failure"
    if "aggregate_levels" in tb or "patch" in tb:
        return "3. Encoder aggregation or patching failure"
    if "Height (1) must be larger than 1" in tb or "swin3d.py" in tb:
        return "3. Encoder aggregation or patching failure"
    if "decoder" in tb:
        return "4. Decoder failure"
    if "LOSS_MASK_EXCLUSION_FAILURE" in tb or "next_step_loss" in tb:
        return "5. Loss failure"
    if "backward" in tb or "grad" in tb:
        return "6. Backward failure"
    if "deepspeed" in tb or "optimizer" in tb:
        return "7. Optimizer or DeepSpeed failure"
    return "Unclassified"


def _family_valid_counts(mask: torch.Tensor) -> dict[str, int]:
    counts: dict[str, int] = {}
    for fam, sl in FAMILY_SLICES.items():
        counts[fam] = int(mask[:, :, sl, :, :].sum().item())
    return counts


def main() -> int:
    _set_seed(7)
    _reset_shared_masks()

    with tempfile.TemporaryDirectory(prefix="packed_smoke_") as td:
        batch_in, batch_tgt = _build_real_on_disk_batch(Path(td))

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        _log("runtime", {"device": str(device), "cuda_available": torch.cuda.is_available()})

        model = OASIS(
            surf_vars=tuple(batch_in.surf_vars.keys()),
            static_vars=tuple(batch_in.static_vars.keys()),
            atmos_vars=tuple(batch_in.atmos_vars.keys()),
            embed_dim=64,
            num_heads=4,
            encoder_depths=(1, 1, 1),
            encoder_num_heads=(2, 4, 8),
            decoder_depths=(1, 1, 1),
            decoder_num_heads=(8, 4, 2),
            latent_levels=4,
            patch_size=4,
            max_history_size=2,
            window_size=(2, 2, 2),
        ).to(device)
        model.train()

        # ---- boundary diagnostics hooks ----
        def encoder_prehook(_module, args):
            b = args[0]
            payload = {
                "packed_mode": b.metadata.packed_3d_pre_normalised,
                "atmos_levels": list(b.metadata.atmos_levels),
                "atmos_levels_len": len(b.metadata.atmos_levels),
                "surface_vars": {k: list(v.shape) for k, v in b.surf_vars.items()},
                "vars_3d": {k: list(v.shape) for k, v in b.atmos_vars.items()},
                "mask_shapes": {k: list(v.shape) for k, v in (b.atmos_masks or {}).items()},
                "mask_bool": {k: bool(v.dtype == torch.bool) for k, v in (b.atmos_masks or {}).items()},
                "finite": {k: bool(torch.isfinite(v).all()) for k, v in b.atmos_vars.items()},
                "minmax": {k: [float(v.min().item()), float(v.max().item())] for k, v in b.atmos_vars.items()},
                "slots_34": {k: int(v.shape[2]) == 34 for k, v in b.atmos_vars.items()},
            }
            _log("before_encoder", payload)

        def token_embed_prehook(_module, args):
            x = args[0]
            _log("after_stack_before_level_embed", {"stacked_3d_shape": list(x.shape), "finite": bool(torch.isfinite(x).all())})

        def levels_embed_hook(_module, _args, output):
            _log("after_level_embedding_linear", {"level_embed_shape": list(output.shape), "finite": bool(torch.isfinite(output).all())})

        orig_aggregate = model.encoder.aggregate_levels

        def aggregate_wrapper(x: torch.Tensor) -> torch.Tensor:
            out = orig_aggregate(x)
            _log(
                "after_level_aggregation",
                {
                    "input_level_count": int(x.shape[1]),
                    "input_shape": list(x.shape),
                    "aggregated_shape": list(out.shape),
                    "finite": bool(torch.isfinite(out).all()),
                },
            )
            return out

        model.encoder.aggregate_levels = aggregate_wrapper  # type: ignore[assignment]

        def backbone_hook(_module, _args, output):
            _log("after_backbone", {"latent_shape": list(output.shape), "finite": bool(torch.isfinite(output).all())})

        def decoder_hook(_module, _args, output):
            payload = {
                "output_vars_2d": sorted(list(output.surf_vars.keys())),
                "output_vars_3d": sorted(list(output.atmos_vars.keys())),
                "output_shapes_3d": {k: list(v.shape) for k, v in output.atmos_vars.items()},
                "finite": {k: bool(torch.isfinite(v).all()) for k, v in output.atmos_vars.items()},
                "slots_34": {k: (int(v.shape[2]) == 34) for k, v in output.atmos_vars.items()},
            }
            _log("after_decoder", payload)

        h1 = model.encoder.register_forward_pre_hook(encoder_prehook)
        h2 = model.encoder.atmos_token_embeds.register_forward_pre_hook(token_embed_prehook)
        h3 = model.encoder.atmos_levels_embed.register_forward_hook(levels_embed_hook)
        h4 = model.backbone.register_forward_hook(backbone_hook)
        h5 = model.decoder.register_forward_hook(decoder_hook)

        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

        try:
            batch_in = batch_in.to(device)
            batch_tgt = batch_tgt.to(device)

            opt.zero_grad(set_to_none=True)
            pred = model(batch_in)

            before_loss_payload: dict[str, Any] = {
                "pred_shapes_2d": {k: list(v.shape) for k, v in pred.surf_vars.items()},
                "tgt_shapes_2d": {k: list(v.shape) for k, v in batch_tgt.surf_vars.items()},
                "pred_shapes_3d": {k: list(v.shape) for k, v in pred.atmos_vars.items()},
                "tgt_shapes_3d": {k: list(v.shape) for k, v in batch_tgt.atmos_vars.items()},
                "tgt_mask_shapes_3d": {k: list(v.shape) for k, v in (batch_tgt.atmos_masks or {}).items()},
                "valid_target_counts": {},
                "valid_by_family": {},
            }
            for name, t in batch_tgt.atmos_vars.items():
                mask = batch_tgt.atmos_masks[name]
                before_loss_payload["valid_target_counts"][name] = int(mask.sum().item())
                before_loss_payload["valid_by_family"][name] = _family_valid_counts(mask)
            _log("before_loss", before_loss_payload)

            loss = next_step_loss(pred, batch_tgt)
            _log("after_loss", {"loss": float(loss.item()), "finite": bool(torch.isfinite(loss))})

            # Explicit check that padded slots are excluded from loss arithmetic.
            masked_loss = torch.tensor(0.0, device=device)
            for name, p in pred.surf_vars.items():
                t = batch_tgt.surf_vars[name]
                valid = torch.isfinite(t)
                diff2 = (p - t).pow(2).masked_fill(~valid, 0.0)
                denom = valid.sum(dim=(-2, -1)).clamp_min(1)
                masked_loss = masked_loss + (diff2.sum(dim=(-2, -1)) / denom).mean()
            for name, p in pred.atmos_vars.items():
                t = batch_tgt.atmos_vars[name]
                valid = batch_tgt.atmos_masks[name] & torch.isfinite(t)
                diff2 = (p - t).pow(2).masked_fill(~valid, 0.0)
                denom = valid.sum(dim=(-3, -2, -1)).clamp_min(1)
                masked_loss = masked_loss + (diff2.sum(dim=(-3, -2, -1)) / denom).mean()
            if not torch.allclose(loss, masked_loss, rtol=1e-6, atol=1e-6):
                raise RuntimeError(
                    f"LOSS_MASK_EXCLUSION_FAILURE: current_loss={float(loss.item())} "
                    f"masked_loss={float(masked_loss.item())}"
                )

            loss.backward()
            bad_grad = None
            for n, p in model.named_parameters():
                if p.grad is None:
                    continue
                if not torch.isfinite(p.grad).all():
                    bad_grad = n
                    break
            _log("after_backward", {"all_grads_finite": bad_grad is None, "first_bad_grad_param": bad_grad})

            opt.step()
            _log("after_optimizer_step", {"completed": True})
            return 0

        except Exception:
            tb = traceback.format_exc()
            _log(
                "failure",
                {
                    "category": _classify_failure(tb),
                    "traceback": tb,
                },
            )
            return 1

        finally:
            h1.remove()
            h2.remove()
            h3.remove()
            h4.remove()
            h5.remove()


if __name__ == "__main__":
    raise SystemExit(main())
