import numpy as np
import pytest
import torch
import xarray as xr

from configs.xarray_config import XarrayConfig
from src.data.dataset import XarrayNextStep


def _reset_shared_masks() -> None:
    XarrayNextStep._shared_ocean_mask_2d = None
    XarrayNextStep._shared_ocean_mask_3d = None
    XarrayNextStep._shared_land_mask_2d = None
    XarrayNextStep._shared_land_mask_3d = None
    XarrayNextStep._shared_atmosphere_mask_2d = None
    XarrayNextStep._shared_atmosphere_mask_3d = None


def test_dataset_uses_vertical_levels_in_metadata(tmp_path):
    _reset_shared_masks()
    ocean_levels = np.arange(20, dtype=np.float32)

    ds = xr.Dataset(
        data_vars={
            "thetao": (
                ("time", "ocean_depth", "lat", "lon"),
                np.arange(2 * 20 * 2 * 2, dtype=np.float32).reshape(2, 20, 2, 2),
            ),
            "tos": (
                ("time", "lat", "lon"),
                np.arange(2 * 2 * 2, dtype=np.float32).reshape(2, 2, 2),
            ),
        },
        coords={
            "time": np.array([0, 1], dtype=np.int32),
            "ocean_depth": ocean_levels,
            "lat": np.array([10.0, 0.0]),
            "lon": np.array([0.0, 1.0]),
        },
    )

    cfg = XarrayConfig(
        var_2d_names=("tos",),
        var_3d_names=("thetao",),
        history=1,
        horizon=1,
        step=1,
    )

    mask2d_path = tmp_path / "mask2d.nc"
    ocean3d_path = tmp_path / "ocean3d.nc"
    xr.Dataset({"mask": (("lat", "lon"), np.ones((2, 2), dtype=np.int8))}).to_netcdf(mask2d_path)
    xr.Dataset(
        {"mask": (("ocean_depth", "lat", "lon"), np.ones((20, 2, 2), dtype=np.int8))},
        coords={"ocean_depth": ocean_levels},
    ).to_netcdf(ocean3d_path)

    dataset = XarrayNextStep(
        ds,
        cfg,
        external_stats_2d={"tos": {"mean": 0.0, "std": 1.0}},
        external_stats_3d={
            "thetao": {
                "mean": np.zeros(20, dtype=np.float32),
                "std": np.ones(20, dtype=np.float32),
                "levels": ocean_levels,
            }
        },
        ocean_mask_2d_path=str(mask2d_path),
        ocean_mask_3d_path=str(ocean3d_path),
    )

    inp, tgt = dataset[0]

    assert inp["metadata"]["levels"] == tuple(ocean_levels.tolist())
    assert tgt["metadata"]["levels"] == tuple(ocean_levels.tolist())
    assert inp["var_3ds"]["thetao"].shape == (1, 1, 34, 2, 2)
    assert tgt["var_3ds"]["thetao"].shape == (1, 1, 34, 2, 2)


def test_dataset_handles_multiple_vertical_dim_names(tmp_path):
    _reset_shared_masks()
    ocean_levels = np.arange(20, dtype=np.float32)
    pressure_levels = np.array([1000, 925, 850, 700, 600, 500, 400, 300, 200], dtype=np.float32)

    ds = xr.Dataset(
        data_vars={
            "thetao": (
                ("time", "ocean_depth", "lat", "lon"),
                np.ones((2, 20, 2, 2), dtype=np.float32),
            ),
            "ua": (
                ("time", "pressure", "lat", "lon"),
                np.ones((2, 9, 2, 2), dtype=np.float32),
            ),
            "tas": (
                ("time", "lat", "lon"),
                np.ones((2, 2, 2), dtype=np.float32),
            ),
        },
        coords={
            "time": np.array([0, 1], dtype=np.int32),
            "ocean_depth": ocean_levels,
            "pressure": pressure_levels,
            "lat": np.array([10.0, 0.0]),
            "lon": np.array([0.0, 1.0]),
        },
    )

    cfg = XarrayConfig(
        var_2d_names=("tas",),
        var_3d_names=("thetao", "ua"),
        atmosphere_var_3d_names=("ua",),
        history=1,
        horizon=1,
        step=1,
    )

    mask2d_path = tmp_path / "mask2d.nc"
    ocean3d_path = tmp_path / "ocean3d.nc"
    atmos3d_path = tmp_path / "atmos3d.nc"
    xr.Dataset({"mask": (("lat", "lon"), np.ones((2, 2), dtype=np.int8))}).to_netcdf(mask2d_path)
    xr.Dataset(
        {"mask": (("ocean_depth", "lat", "lon"), np.ones((20, 2, 2), dtype=np.int8))},
        coords={"ocean_depth": ocean_levels},
    ).to_netcdf(ocean3d_path)
    xr.Dataset(
        {"mask": (("pressure", "lat", "lon"), np.ones((9, 2, 2), dtype=np.int8))},
        coords={"pressure": pressure_levels},
    ).to_netcdf(atmos3d_path)

    dataset = XarrayNextStep(
        ds,
        cfg,
        external_stats_2d={"tas": {"mean": 0.0, "std": 1.0}},
        external_stats_3d={
            "thetao": {
                "mean": np.zeros(20, dtype=np.float32),
                "std": np.ones(20, dtype=np.float32),
                "levels": ocean_levels,
            },
            "ua": {
                "mean": np.zeros(9, dtype=np.float32),
                "std": np.ones(9, dtype=np.float32),
                "levels": pressure_levels,
            },
        },
        ocean_mask_2d_path=str(mask2d_path),
        ocean_mask_3d_path=str(ocean3d_path),
        atmosphere_mask_3d_path=str(atmos3d_path),
    )

    inp, tgt = dataset[0]

    assert inp["metadata"]["levels"] == tuple(pressure_levels.tolist())
    assert tgt["metadata"]["levels"] == tuple(pressure_levels.tolist())
    assert inp["var_3ds"]["thetao"].shape == (1, 1, 34, 2, 2)
    assert inp["var_3ds"]["ua"].shape == (1, 1, 34, 2, 2)
    assert tgt["var_3ds"]["thetao"].shape == (1, 1, 34, 2, 2)
    assert tgt["var_3ds"]["ua"].shape == (1, 1, 34, 2, 2)


def test_dataset_native_normalisation_happens_before_packing(tmp_path):
    _reset_shared_masks()
    ocean_levels = np.arange(20, dtype=np.float32)
    pressure_levels = np.array([1000, 925, 850, 700, 600, 500, 400, 300, 200], dtype=np.float32)

    ds = xr.Dataset(
        data_vars={
            "thetao": (
                ("time", "ocean_depth", "lat", "lon"),
                np.full((2, 20, 2, 2), 12.0, dtype=np.float32),
            ),
            "ua": (
                ("time", "pressure", "lat", "lon"),
                np.full((2, 9, 2, 2), 11.0, dtype=np.float32),
            ),
            "tos": (
                ("time", "lat", "lon"),
                np.full((2, 2, 2), 5.0, dtype=np.float32),
            ),
        },
        coords={
            "time": np.array([0, 1], dtype=np.int32),
            "ocean_depth": ocean_levels,
            "pressure": pressure_levels,
            "lat": np.array([10.0, 0.0]),
            "lon": np.array([0.0, 1.0]),
        },
    )

    cfg = XarrayConfig(
        var_2d_names=("tos",),
        var_3d_names=("thetao", "ua"),
        atmosphere_var_3d_names=("ua",),
        history=1,
        horizon=1,
        step=1,
    )

    mask2d_path = tmp_path / "mask2d.nc"
    ocean3d_path = tmp_path / "ocean3d.nc"
    atmos3d_path = tmp_path / "atmos3d.nc"
    xr.Dataset({"mask": (("lat", "lon"), np.ones((2, 2), dtype=np.int8))}).to_netcdf(mask2d_path)
    xr.Dataset(
        {"mask": (("ocean_depth", "lat", "lon"), np.ones((20, 2, 2), dtype=np.int8))},
        coords={"ocean_depth": ocean_levels},
    ).to_netcdf(ocean3d_path)
    xr.Dataset(
        {"mask": (("pressure", "lat", "lon"), np.ones((9, 2, 2), dtype=np.int8))},
        coords={"pressure": pressure_levels},
    ).to_netcdf(atmos3d_path)

    dataset = XarrayNextStep(
        ds,
        cfg,
        external_stats_2d={"tos": {"mean": 0.0, "std": 1.0}},
        external_stats_3d={
            "thetao": {
                "mean": np.full(20, 10.0, dtype=np.float32),
                "std": np.full(20, 2.0, dtype=np.float32),
                "levels": ocean_levels,
            },
            "ua": {
                "mean": np.full(9, 1.0, dtype=np.float32),
                "std": np.full(9, 2.0, dtype=np.float32),
                "levels": pressure_levels,
            },
        },
        ocean_mask_2d_path=str(mask2d_path),
        ocean_mask_3d_path=str(ocean3d_path),
        atmosphere_mask_3d_path=str(atmos3d_path),
    )

    inp, _ = dataset[0]
    thetao = inp["var_3ds"]["thetao"][0, 0]
    ua = inp["var_3ds"]["ua"][0, 0]

    assert torch.allclose(thetao[0:20], torch.full((20, 2, 2), 1.0))
    assert torch.allclose(ua[25:34], torch.full((9, 2, 2), 5.0))
    assert torch.all(thetao[20:34] == 0)
    assert torch.all(ua[0:25] == 0)


def test_one_level_atmosphere_is_rejected_in_dataset_path(tmp_path):
    _reset_shared_masks()
    ocean_levels = np.arange(20, dtype=np.float32)

    ds = xr.Dataset(
        data_vars={
            "thetao": (
                ("time", "ocean_depth", "lat", "lon"),
                np.ones((2, 20, 2, 2), dtype=np.float32),
            ),
            "ua": (
                ("time", "pressure", "lat", "lon"),
                np.ones((2, 1, 2, 2), dtype=np.float32),
            ),
            "tos": (
                ("time", "lat", "lon"),
                np.ones((2, 2, 2), dtype=np.float32),
            ),
        },
        coords={
            "time": np.array([0, 1], dtype=np.int32),
            "ocean_depth": ocean_levels,
            "pressure": np.array([1000], dtype=np.float32),
            "lat": np.array([10.0, 0.0]),
            "lon": np.array([0.0, 1.0]),
        },
    )

    cfg = XarrayConfig(
        var_2d_names=("tos",),
        var_3d_names=("thetao", "ua"),
        atmosphere_var_3d_names=("ua",),
        history=1,
        horizon=1,
        step=1,
    )

    mask2d_path = tmp_path / "mask2d.nc"
    ocean3d_path = tmp_path / "ocean3d.nc"
    atmos3d_path = tmp_path / "atmos3d.nc"
    xr.Dataset({"mask": (("lat", "lon"), np.ones((2, 2), dtype=np.int8))}).to_netcdf(mask2d_path)
    xr.Dataset(
        {"mask": (("ocean_depth", "lat", "lon"), np.ones((20, 2, 2), dtype=np.int8))},
        coords={"ocean_depth": ocean_levels},
    ).to_netcdf(ocean3d_path)
    xr.Dataset(
        {"mask": (("pressure", "lat", "lon"), np.ones((1, 2, 2), dtype=np.int8))},
        coords={"pressure": np.array([1000], dtype=np.float32)},
    ).to_netcdf(atmos3d_path)

    dataset = XarrayNextStep(
        ds,
        cfg,
        external_stats_2d={"tos": {"mean": 0.0, "std": 1.0}},
        external_stats_3d={
            "thetao": {
                "mean": np.zeros(20, dtype=np.float32),
                "std": np.ones(20, dtype=np.float32),
                "levels": ocean_levels,
            },
            "ua": {
                "mean": np.array([0.0], dtype=np.float32),
                "std": np.array([1.0], dtype=np.float32),
                "levels": np.array([1000], dtype=np.float32),
            },
        },
        ocean_mask_2d_path=str(mask2d_path),
        ocean_mask_3d_path=str(ocean3d_path),
        atmosphere_mask_3d_path=str(atmos3d_path),
    )

    with pytest.raises(ValueError, match="expected 9"):
        _ = dataset[0]
