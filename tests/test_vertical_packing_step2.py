import numpy as np
import pytest
import torch
import xarray as xr
from torch.utils.data import DataLoader

from configs.xarray_config import XarrayConfig
from src.data.dataset import XarrayNextStep, open_xarray
from src.data.loaders import collate_xarray_aurora
from src.data.vertical_packing import FAMILY_SLICES
from src.data.vertical_packing import PACKED_LEVEL_COORDS


def _reset_shared_masks() -> None:
    XarrayNextStep._shared_ocean_mask_2d = None
    XarrayNextStep._shared_ocean_mask_3d = None
    XarrayNextStep._shared_land_mask_2d = None
    XarrayNextStep._shared_land_mask_3d = None
    XarrayNextStep._shared_atmosphere_mask_2d = None
    XarrayNextStep._shared_atmosphere_mask_3d = None


def _build_synthetic_ds():
    ocean_levels = np.arange(20, dtype=np.float32)
    soil_levels = np.array([0.01, 0.09, 0.58, 1.36, 3.58], dtype=np.float32)
    pressure_levels = np.array([1000, 925, 850, 700, 600, 500, 400, 300, 200], dtype=np.float32)

    ds = xr.Dataset(
        data_vars={
            "thetao": (
                ("time", "ocean_depth", "lat", "lon"),
                np.full((3, 20, 4, 6), 12.0, dtype=np.float32),
            ),
            "tsl": (
                ("time", "soil_depth", "lat", "lon"),
                np.full((3, 5, 4, 6), 15.0, dtype=np.float32),
            ),
            "ua": (
                ("time", "pressure", "lat", "lon"),
                np.full((3, 9, 4, 6), 20.0, dtype=np.float32),
            ),
            "tos": (
                ("time", "lat", "lon"),
                np.full((3, 4, 6), 5.0, dtype=np.float32),
            ),
        },
        coords={
            "time": np.array([0, 1, 2], dtype=np.int32),
            "ocean_depth": ocean_levels,
            "soil_depth": soil_levels,
            "pressure": pressure_levels,
            "lat": np.array([30.0, 10.0, -10.0, -30.0], dtype=np.float32),
            "lon": np.array([0, 60, 120, 180, 240, 300], dtype=np.float32),
        },
    )
    return ds, ocean_levels, soil_levels, pressure_levels


def _write_masks(tmp_path, ocean_levels, soil_levels, pressure_levels):
    mask2d_path = tmp_path / "mask2d.nc"
    ocean3d_path = tmp_path / "ocean3d.nc"
    land3d_path = tmp_path / "land3d.nc"
    atmos3d_path = tmp_path / "atmos3d.nc"

    mask2d = np.ones((4, 6), dtype=np.int8)
    ocean3d = np.ones((20, 4, 6), dtype=np.int8)
    land3d = np.ones((5, 4, 6), dtype=np.int8)
    atmos3d = np.ones((9, 4, 6), dtype=np.int8)

    ocean3d[0, 0, 0] = 0
    land3d[1, 1, 1] = 0
    atmos3d[2, 2, 2] = 0

    xr.Dataset({"mask": (("lat", "lon"), mask2d)}).to_netcdf(mask2d_path)
    xr.Dataset(
        {"mask": (("ocean_depth", "lat", "lon"), ocean3d)},
        coords={"ocean_depth": ocean_levels},
    ).to_netcdf(ocean3d_path)
    xr.Dataset(
        {"mask": (("soil_depth", "lat", "lon"), land3d)},
        coords={"soil_depth": soil_levels},
    ).to_netcdf(land3d_path)
    xr.Dataset(
        {"mask": (("pressure", "lat", "lon"), atmos3d)},
        coords={"pressure": pressure_levels},
    ).to_netcdf(atmos3d_path)

    return mask2d_path, ocean3d_path, land3d_path, atmos3d_path


def _build_cfg(pressure_levels):
    return XarrayConfig(
        var_2d_names=("tos",),
        var_3d_names=("thetao", "tsl", "ua"),
        land_var_3d_names=("tsl",),
        atmosphere_var_3d_names=("ua",),
        select_levels=[int(v) for v in pressure_levels.tolist()],
        history=2,
        horizon=1,
        step=1,
    )


def _build_stats(ocean_levels, soil_levels, pressure_levels):
    return {
        "thetao": {
            "mean": np.full(20, 10.0, dtype=np.float32),
            "std": np.full(20, 2.0, dtype=np.float32),
            "levels": ocean_levels,
        },
        "tsl": {
            "mean": np.full(5, 5.0, dtype=np.float32),
            "std": np.full(5, 5.0, dtype=np.float32),
            "levels": soil_levels,
        },
        "ua": {
            "mean": np.full(9, 2.0, dtype=np.float32),
            "std": np.full(9, 2.0, dtype=np.float32),
            "levels": pressure_levels,
        },
    }


def test_mixed_item_packs_all_3d_vars_and_masks(tmp_path):
    _reset_shared_masks()
    ds, ocean_levels, soil_levels, pressure_levels = _build_synthetic_ds()
    mask2d, ocean3d, land3d, atmos3d = _write_masks(tmp_path, ocean_levels, soil_levels, pressure_levels)
    cfg = _build_cfg(pressure_levels)

    dataset = XarrayNextStep(
        ds,
        cfg,
        external_stats_2d={"tos": {"mean": 0.0, "std": 1.0}},
        external_stats_3d=_build_stats(ocean_levels, soil_levels, pressure_levels),
        ocean_mask_2d_path=str(mask2d),
        ocean_mask_3d_path=str(ocean3d),
        land_mask_3d_path=str(land3d),
        atmosphere_mask_3d_path=str(atmos3d),
    )

    inp, tgt = dataset[0]
    for split in (inp, tgt):
        assert split["var_3ds"]["thetao"].shape == (1, 2 if split is inp else 1, 34, 4, 6)
        assert split["var_3ds"]["tsl"].shape == (1, 2 if split is inp else 1, 34, 4, 6)
        assert split["var_3ds"]["ua"].shape == (1, 2 if split is inp else 1, 34, 4, 6)
        assert split["var_3d_masks"]["thetao"].shape == split["var_3ds"]["thetao"].shape
        assert split["var_3d_masks"]["tsl"].shape == split["var_3ds"]["tsl"].shape
        assert split["var_3d_masks"]["ua"].shape == split["var_3ds"]["ua"].shape


def test_masks_and_padded_slices_are_correct(tmp_path):
    _reset_shared_masks()
    ds, ocean_levels, soil_levels, pressure_levels = _build_synthetic_ds()
    mask2d, ocean3d, land3d, atmos3d = _write_masks(tmp_path, ocean_levels, soil_levels, pressure_levels)
    cfg = _build_cfg(pressure_levels)

    dataset = XarrayNextStep(
        ds,
        cfg,
        external_stats_2d={"tos": {"mean": 0.0, "std": 1.0}},
        external_stats_3d=_build_stats(ocean_levels, soil_levels, pressure_levels),
        ocean_mask_2d_path=str(mask2d),
        ocean_mask_3d_path=str(ocean3d),
        land_mask_3d_path=str(land3d),
        atmosphere_mask_3d_path=str(atmos3d),
    )

    inp, _ = dataset[0]
    thetao = inp["var_3ds"]["thetao"][0]
    tsl = inp["var_3ds"]["tsl"][0]
    ua = inp["var_3ds"]["ua"][0]

    m_thetao = inp["var_3d_masks"]["thetao"][0]
    m_tsl = inp["var_3d_masks"]["tsl"][0]
    m_ua = inp["var_3d_masks"]["ua"][0]

    assert torch.all(thetao[:, FAMILY_SLICES["land"], :, :] == 0)
    assert torch.all(thetao[:, FAMILY_SLICES["atmosphere"], :, :] == 0)
    assert torch.all(tsl[:, FAMILY_SLICES["ocean"], :, :] == 0)
    assert torch.all(tsl[:, FAMILY_SLICES["atmosphere"], :, :] == 0)
    assert torch.all(ua[:, FAMILY_SLICES["ocean"], :, :] == 0)
    assert torch.all(ua[:, FAMILY_SLICES["land"], :, :] == 0)

    assert not torch.any(m_thetao[:, FAMILY_SLICES["land"], :, :])
    assert not torch.any(m_thetao[:, FAMILY_SLICES["atmosphere"], :, :])
    assert not torch.any(m_tsl[:, FAMILY_SLICES["ocean"], :, :])
    assert not torch.any(m_tsl[:, FAMILY_SLICES["atmosphere"], :, :])
    assert not torch.any(m_ua[:, FAMILY_SLICES["ocean"], :, :])
    assert not torch.any(m_ua[:, FAMILY_SLICES["land"], :, :])


def test_native_normalisation_happens_before_packing(tmp_path):
    _reset_shared_masks()
    ds, ocean_levels, soil_levels, pressure_levels = _build_synthetic_ds()
    mask2d, ocean3d, land3d, atmos3d = _write_masks(tmp_path, ocean_levels, soil_levels, pressure_levels)
    cfg = _build_cfg(pressure_levels)

    dataset = XarrayNextStep(
        ds,
        cfg,
        external_stats_2d={"tos": {"mean": 0.0, "std": 1.0}},
        external_stats_3d=_build_stats(ocean_levels, soil_levels, pressure_levels),
        ocean_mask_2d_path=str(mask2d),
        ocean_mask_3d_path=str(ocean3d),
        land_mask_3d_path=str(land3d),
        atmosphere_mask_3d_path=str(atmos3d),
    )

    inp, _ = dataset[0]
    thetao = inp["var_3ds"]["thetao"][0, 0]
    tsl = inp["var_3ds"]["tsl"][0, 0]
    ua = inp["var_3ds"]["ua"][0, 0]

    assert torch.allclose(thetao[FAMILY_SLICES["ocean"]][1:], torch.full((19, 4, 6), 1.0))
    assert torch.allclose(tsl[FAMILY_SLICES["land"]][2:], torch.full((3, 4, 6), 2.0))
    assert torch.allclose(ua[FAMILY_SLICES["atmosphere"]][3:], torch.full((6, 4, 6), 9.0))


def test_one_level_atmosphere_is_rejected_before_collate(tmp_path):
    _reset_shared_masks()
    ds, ocean_levels, soil_levels, _ = _build_synthetic_ds()
    pressure_levels = np.array([1000], dtype=np.float32)
    ds = ds.drop_vars("ua").drop_dims("pressure")
    ds["ua"] = (("time", "pressure", "lat", "lon"), np.ones((3, 1, 4, 6), dtype=np.float32))
    ds = ds.assign_coords({"pressure": pressure_levels})

    mask2d = tmp_path / "mask2d.nc"
    ocean3d = tmp_path / "ocean3d.nc"
    land3d = tmp_path / "land3d.nc"
    atmos3d = tmp_path / "atmos3d.nc"

    xr.Dataset({"mask": (("lat", "lon"), np.ones((4, 6), dtype=np.int8))}).to_netcdf(mask2d)
    xr.Dataset(
        {"mask": (("ocean_depth", "lat", "lon"), np.ones((20, 4, 6), dtype=np.int8))},
        coords={"ocean_depth": ocean_levels},
    ).to_netcdf(ocean3d)
    xr.Dataset(
        {"mask": (("soil_depth", "lat", "lon"), np.ones((5, 4, 6), dtype=np.int8))},
        coords={"soil_depth": soil_levels},
    ).to_netcdf(land3d)
    xr.Dataset(
        {"mask": (("pressure", "lat", "lon"), np.ones((1, 4, 6), dtype=np.int8))},
        coords={"pressure": pressure_levels},
    ).to_netcdf(atmos3d)

    cfg = XarrayConfig(
        var_2d_names=("tos",),
        var_3d_names=("thetao", "tsl", "ua"),
        land_var_3d_names=("tsl",),
        atmosphere_var_3d_names=("ua",),
        select_levels=[1000],
        history=2,
        horizon=1,
        step=1,
    )

    dataset = XarrayNextStep(
        ds,
        cfg,
        external_stats_2d={"tos": {"mean": 0.0, "std": 1.0}},
        external_stats_3d={
            "thetao": {"mean": np.zeros(20, dtype=np.float32), "std": np.ones(20, dtype=np.float32), "levels": ocean_levels},
            "tsl": {"mean": np.zeros(5, dtype=np.float32), "std": np.ones(5, dtype=np.float32), "levels": soil_levels},
            "ua": {"mean": np.zeros(1, dtype=np.float32), "std": np.ones(1, dtype=np.float32), "levels": pressure_levels},
        },
        ocean_mask_2d_path=str(mask2d),
        ocean_mask_3d_path=str(ocean3d),
        land_mask_3d_path=str(land3d),
        atmosphere_mask_3d_path=str(atmos3d),
    )

    with pytest.raises(ValueError, match="expected 9"):
        _ = dataset[0]


def test_real_on_disk_sample_loads_and_collates_without_aurora(tmp_path):
    _reset_shared_masks()
    ds, ocean_levels, soil_levels, pressure_levels = _build_synthetic_ds()
    nc_path = tmp_path / "sample.nc"
    ds.to_netcdf(nc_path)

    ds_from_disk = open_xarray(str(nc_path), decode_times=False, lat_ascending=False)
    mask2d, ocean3d, land3d, atmos3d = _write_masks(tmp_path, ocean_levels, soil_levels, pressure_levels)
    cfg = _build_cfg(pressure_levels)

    dataset = XarrayNextStep(
        ds_from_disk,
        cfg,
        external_stats_2d={"tos": {"mean": 0.0, "std": 1.0}},
        external_stats_3d=_build_stats(ocean_levels, soil_levels, pressure_levels),
        ocean_mask_2d_path=str(mask2d),
        ocean_mask_3d_path=str(ocean3d),
        land_mask_3d_path=str(land3d),
        atmosphere_mask_3d_path=str(atmos3d),
    )

    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_xarray_aurora)
    batch_in, batch_tgt = next(iter(loader))

    for batch in (batch_in, batch_tgt):
        assert hasattr(batch, "atmos_masks")
        assert batch.metadata.packed_3d_pre_normalised
        assert tuple(float(v) for v in batch.metadata.atmos_levels) == PACKED_LEVEL_COORDS
        for name, tensor in batch.atmos_vars.items():
            assert tensor.shape[2] == 34
            assert torch.isfinite(tensor).all()
            assert batch.atmos_masks[name].shape == tensor.shape
            assert batch.atmos_masks[name].dtype == torch.bool
