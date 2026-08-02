"""Shape-correctness tests for the OASIS model.

OASIS is a port of Aurora that additionally accepts 2D-only or 3D-only input and 2D-or-3D static
variables. These tests build a tiny model (CPU, no data) and check the output keys/shapes for four
cases: both modalities, 2D-only, 3D-only, and a 3D static variable. Fast; no GPU.
"""
import datetime as dt

import pytest
import torch

from src.models.oasis import OASIS, Batch, Metadata
from src.models.oasis.normalisation import locations, scales

H = W = 16
P = 4
LEVELS = (1, 2, 3)          # physical atmospheric/depth levels
C = len(LEVELS)
B, T = 1, 2

# Register trivial (location 0, scale 1) stats so normalise() doesn't KeyError on synthetic vars.
for _n in ("a", "b", "ocean_mask_2d", "ocean_mask_3d"):
    locations[_n] = 0.0
    scales[_n] = 1.0
for _lv in LEVELS:
    locations[f"x_{_lv}"] = 0.0
    scales[f"x_{_lv}"] = 1.0


def make_model(surf_vars, atmos_vars, static_vars=("ocean_mask_2d",), static3d_vars=()):
    return OASIS(
        surf_vars=tuple(surf_vars),
        atmos_vars=tuple(atmos_vars),
        static_vars=tuple(static_vars),
        static3d_vars=tuple(static3d_vars),
        embed_dim=64,
        num_heads=4,
        encoder_depths=(1, 1, 1),
        encoder_num_heads=(2, 4, 8),
        decoder_depths=(1, 1, 1),
        decoder_num_heads=(8, 4, 2),
        latent_levels=4,
        patch_size=P,
        max_history_size=T,
        window_size=(2, 2, 2),
    ).eval()


def make_batch(surf_vars, atmos_vars, static3d_vars=()):
    lat = torch.linspace(60, -60, H)       # strictly decreasing, in [-90, 90]
    lon = torch.linspace(0, 337.5, W)      # strictly increasing, in [0, 360)
    surf = {k: torch.randn(B, T, H, W) for k in surf_vars}
    atmos = {k: torch.randn(B, T, C, H, W) for k in atmos_vars}
    static = {"ocean_mask_2d": torch.ones(H, W)}
    for k in static3d_vars:
        static[k] = torch.ones(C, H, W)
    meta = Metadata(
        lat=lat,
        lon=lon,
        time=tuple(dt.datetime(2000, 1, 1) for _ in range(B)),
        atmos_levels=LEVELS if (atmos_vars or static3d_vars) else (),
    )
    return Batch(surf_vars=surf, static_vars=static, atmos_vars=atmos, metadata=meta)


def _run(surf_vars, atmos_vars, static3d_vars=()):
    model = make_model(surf_vars, atmos_vars, static3d_vars=static3d_vars)
    batch = make_batch(surf_vars, atmos_vars, static3d_vars=static3d_vars)
    with torch.no_grad():
        pred = model(batch)
    return pred


def _check_surf(pred, names):
    assert set(pred.surf_vars) == set(names)
    for v in pred.surf_vars.values():
        assert tuple(v.shape) == (B, 1, H, W), v.shape


def _check_atmos(pred, names):
    assert set(pred.atmos_vars) == set(names)
    for v in pred.atmos_vars.values():
        assert tuple(v.shape) == (B, 1, C, H, W), v.shape


def test_both_modalities():
    pred = _run(("a", "b"), ("x",))
    _check_surf(pred, ("a", "b"))
    _check_atmos(pred, ("x",))


def test_two_dimensional_only():
    # Surface variables only; atmospheric variables absent.
    pred = _run(("a", "b"), ())
    _check_surf(pred, ("a", "b"))
    assert pred.atmos_vars == {}


def test_three_dimensional_only():
    # Atmospheric variables only; surface variables absent (the 2D static still feeds the encoder).
    pred = _run((), ("x",))
    assert pred.surf_vars == {}
    _check_atmos(pred, ("x",))


def test_three_dimensional_static():
    # A 3D static variable (e.g. a 3D ocean mask) is accepted as input alongside 3D variables.
    pred = _run(("a",), ("x",), static3d_vars=("ocean_mask_3d",))
    _check_surf(pred, ("a",))
    _check_atmos(pred, ("x",))  # the 3D static is input-only; not predicted


def test_normalisation_dicts_are_shared_with_data_module():
    # The data pipeline registers ocean stats into these dicts; the model reads them. They must be
    # the same dict objects.
    import src.data.dataset as dataset

    assert dataset.locations is locations
    assert dataset.scales is scales


def test_batch_normalise_only_applies_to_pressure_level_atmos_vars():
    for level in LEVELS:
        locations[f"ua_{level}"] = 10.0
        scales[f"ua_{level}"] = 2.0

    batch = Batch(
        surf_vars={"a": torch.full((B, T, H, W), 5.0)},
        static_vars={"ocean_mask_2d": torch.ones(H, W)},
        atmos_vars={
            "ua": torch.full((B, T, C, H, W), 14.0),
            "tsl": torch.full((B, T, C, H, W), 7.0),
        },
        metadata=Metadata(
            lat=torch.linspace(60, -60, H),
            lon=torch.linspace(0, 337.5, W),
            time=(dt.datetime(2000, 1, 1),),
            atmos_levels=LEVELS,
        ),
    )

    normalised = batch.normalise(surf_stats={"a": (5.0, 1.0), "ocean_mask_2d": (0.0, 1.0)})
    restored = normalised.unnormalise(surf_stats={"a": (5.0, 1.0), "ocean_mask_2d": (0.0, 1.0)})

    assert torch.allclose(normalised.atmos_vars["ua"], torch.full((B, T, C, H, W), 2.0))
    assert torch.allclose(normalised.atmos_vars["tsl"], torch.full((B, T, C, H, W), 7.0))
    assert torch.allclose(restored.atmos_vars["ua"], torch.full((B, T, C, H, W), 14.0))
    assert torch.allclose(restored.atmos_vars["tsl"], torch.full((B, T, C, H, W), 7.0))
