"""Tests that the OMIP dataset exposes the 3D ocean mask as a static variable.

`XarrayNextStep` (src/data/dataset.py) loads a 3D land/ocean mask and uses it to NaN-mask the
3D fields, but it must *also* publish it into `static_vars` so the OASIS encoder can route it into
the 3D path (via `xarray.static3d_names=['ocean_mask_3d']`). These tests build a tiny synthetic
in-memory dataset + mask files (CPU, no zarr, no GPU) and check the static is present with the
right rank/shape. See .github/copilot-instructions.md (Oasis static3d_names).
"""
import numpy as np
import pytest
import xarray as xr

from configs.xarray_config import XarrayConfig
from src.data.dataset import XarrayNextStep

T, L, H, W = 4, 3, 4, 4  # time, level, lat, lon


@pytest.fixture
def synthetic(tmp_path):
    """Tiny all-ocean dataset + 2D/3D mask .nc files; returns (ds, cfg, mask2d_path, mask3d_path)."""
    lat = np.linspace(60, -60, H, dtype="float32")   # strictly decreasing
    lon = np.linspace(0, 270, W, dtype="float32")
    lev = np.arange(L)
    time = np.arange(T)

    ds = xr.Dataset(
        {
            "a": (("time", "lat", "lon"), np.random.rand(T, H, W).astype("float32")),
            "x": (("time", "level", "lat", "lon"), np.random.rand(T, L, H, W).astype("float32")),
        },
        coords={"time": time, "lat": lat, "lon": lon, "level": lev},
    )

    # All-ocean masks (no NaNs to trip the in-mask finite check), correct ranks.
    mask2d_path = tmp_path / "mask2d.nc"
    mask3d_path = tmp_path / "mask3d.nc"
    xr.Dataset({"mask": (("lat", "lon"), np.ones((H, W), dtype=bool))},
               coords={"lat": lat, "lon": lon}).to_netcdf(mask2d_path)
    xr.Dataset({"mask": (("level", "lat", "lon"), np.ones((L, H, W), dtype=bool))},
               coords={"level": lev, "lat": lat, "lon": lon}).to_netcdf(mask3d_path)

    cfg = XarrayConfig(
        var_2d_names=("a",), var_3d_names=("x",),
        static_names=("ocean_mask_2d",), static3d_names=("ocean_mask_3d",),
        history=2, horizon=1, step=1,
    )
    return ds, cfg, str(mask2d_path), str(mask3d_path)


def _make_dataset(synthetic, cfg=None):
    ds, default_cfg, mask2d_path, mask3d_path = synthetic
    cfg = cfg if cfg is not None else default_cfg
    # Masks are cached on the class; clear so our fixture files are loaded.
    XarrayNextStep._shared_ocean_mask_2d = None
    XarrayNextStep._shared_ocean_mask_3d = None
    return XarrayNextStep(
        ds=ds,
        cfg=cfg,
        external_stats_2d={},
        external_stats_3d={},
        ocean_mask_2d_path=mask2d_path,
        ocean_mask_3d_path=mask3d_path,
        normalise_inputs=False,
        normalise_targets=False,
    )


def test_static_vars_np_has_3d_mask(synthetic):
    d = _make_dataset(synthetic)
    assert "ocean_mask_3d" in d.static_vars_np
    assert d.static_vars_np["ocean_mask_3d"].shape == (L, H, W)
    # 2D mask still present and one rank lower.
    assert d.static_vars_np["ocean_mask_2d"].shape == (H, W)


def test_3d_mask_flows_into_batch_static_vars(synthetic):
    d = _make_dataset(synthetic)
    inp, _tgt = d[0]
    static = inp["static_vars"]
    assert "ocean_mask_3d" in static
    # Rank matters: the encoder routes 5D (B,T,L,H,W) statics to the 3D path. Pre-collate the 3D
    # static must be 3-dim (L,H,W) so model.forward can expand it; the 2D static is 2-dim (H,W).
    assert static["ocean_mask_3d"].dim() == 3
    assert tuple(static["ocean_mask_3d"].shape) == (L, H, W)
    assert static["ocean_mask_2d"].dim() == 2


def test_3d_mask_level_count_matches_3d_vars(synthetic):
    d = _make_dataset(synthetic)
    inp, _tgt = d[0]
    # The static 3D mask must carry the same level count as the 3D variables it gates.
    var_3d = inp["var_3ds"]["x"]            # (1, T, L, H, W)
    static_levels = inp["static_vars"]["ocean_mask_3d"].shape[0]
    assert static_levels == var_3d.shape[2]


def test_masks_gated_off_when_not_requested(synthetic):
    # Static emission is config-driven: with empty static lists, neither mask is published as a
    # batch static (the model then uses its absent-surface placeholder). The masks are still loaded
    # internally for NaN-masking the data fields.
    _ds, _cfg, m2, m3 = synthetic
    cfg = XarrayConfig(
        var_2d_names=("a",), var_3d_names=("x",),
        static_names=(), static3d_names=(),
        history=2, horizon=1, step=1,
    )
    d = _make_dataset(synthetic, cfg=cfg)
    assert d.static_vars_np == {}
    inp, _tgt = d[0]
    assert inp["static_vars"] == {}
    # Internal masks are still available for gating the fields.
    assert d.ocean_mask_2d is not None and d.ocean_mask_3d is not None
