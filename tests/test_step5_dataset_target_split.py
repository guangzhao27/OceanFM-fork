import numpy as np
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


def test_dataset_builds_all_domain_inputs_and_all_domain_targets(tmp_path):
    _reset_shared_masks()
    ocean_levels = np.arange(20, dtype=np.float32)
    soil_levels = np.array([0.01, 0.09, 0.58, 1.36, 3.58], dtype=np.float32)
    pressure_levels = np.array([1000, 925, 850, 700, 600, 500, 400, 300, 200], dtype=np.float32)

    ds = xr.Dataset(
        data_vars={
            "thetao": (("time", "ocean_depth", "lat", "lon"), np.ones((2, 20, 4, 6), dtype=np.float32)),
            "tsl": (("time", "soil_depth", "lat", "lon"), np.ones((2, 5, 4, 6), dtype=np.float32)),
            "ua": (("time", "pressure", "lat", "lon"), np.ones((2, 9, 4, 6), dtype=np.float32)),
            "tos": (("time", "lat", "lon"), np.ones((2, 4, 6), dtype=np.float32)),
            "zos": (("time", "lat", "lon"), np.ones((2, 4, 6), dtype=np.float32)),
            "mrsos": (("time", "lat", "lon"), np.ones((2, 4, 6), dtype=np.float32)),
            "tas": (("time", "lat", "lon"), np.ones((2, 4, 6), dtype=np.float32)),
        },
        coords={
            "time": np.array([0, 1], dtype=np.int32),
            "ocean_depth": ocean_levels,
            "soil_depth": soil_levels,
            "pressure": pressure_levels,
            "lat": np.array([30.0, 10.0, -10.0, -30.0], dtype=np.float32),
            "lon": np.array([0, 60, 120, 180, 240, 300], dtype=np.float32),
        },
    )

    mask2d_path = tmp_path / "mask2d.nc"
    ocean3d_path = tmp_path / "ocean3d.nc"
    land3d_path = tmp_path / "land3d.nc"
    atmos3d_path = tmp_path / "atmos3d.nc"

    xr.Dataset({"mask": (("lat", "lon"), np.ones((4, 6), dtype=np.int8))}).to_netcdf(mask2d_path)
    xr.Dataset({"mask": (("ocean_depth", "lat", "lon"), np.ones((20, 4, 6), dtype=np.int8))}, coords={"ocean_depth": ocean_levels}).to_netcdf(ocean3d_path)
    xr.Dataset({"mask": (("soil_depth", "lat", "lon"), np.ones((5, 4, 6), dtype=np.int8))}, coords={"soil_depth": soil_levels}).to_netcdf(land3d_path)
    xr.Dataset({"mask": (("pressure", "lat", "lon"), np.ones((9, 4, 6), dtype=np.int8))}, coords={"pressure": pressure_levels}).to_netcdf(atmos3d_path)

    cfg = XarrayConfig(
        var_2d_names=("tos", "zos", "mrsos", "tas"),
        var_3d_names=("thetao", "tsl", "ua"),
        input_var_2d_names=("tos", "zos", "mrsos", "tas"),
        input_var_3d_names=("thetao", "tsl", "ua"),
        target_var_2d_names=("tos", "zos", "mrsos", "tas"),
        target_var_3d_names=("thetao", "tsl", "ua"),
        land_var_3d_names=("tsl",),
        land_var_2d_names=("mrsos",),
        atmosphere_var_2d_names=("tas",),
        atmosphere_var_3d_names=("ua",),
        history=1,
        horizon=1,
        step=1,
    )

    stats3d = {
        "thetao": {"mean": np.zeros(20, dtype=np.float32), "std": np.ones(20, dtype=np.float32), "levels": ocean_levels},
        "tsl": {"mean": np.zeros(5, dtype=np.float32), "std": np.ones(5, dtype=np.float32), "levels": soil_levels},
        "ua": {"mean": np.zeros(9, dtype=np.float32), "std": np.ones(9, dtype=np.float32), "levels": pressure_levels},
    }

    dataset = XarrayNextStep(
        ds,
        cfg,
        external_stats_2d={k: {"mean": 0.0, "std": 1.0} for k in cfg.var_2d_names},
        external_stats_3d=stats3d,
        ocean_mask_2d_path=str(mask2d_path),
        ocean_mask_3d_path=str(ocean3d_path),
        land_mask_3d_path=str(land3d_path),
        atmosphere_mask_3d_path=str(atmos3d_path),
    )

    inp, tgt = dataset[0]

    assert set(inp["var_3ds"].keys()) == {"thetao", "tsl", "ua"}
    assert set(tgt["var_3ds"].keys()) == {"thetao", "tsl", "ua"}
    assert set(inp["var_2ds"].keys()) == {"tos", "zos", "mrsos", "tas"}
    assert set(tgt["var_2ds"].keys()) == {"tos", "zos", "mrsos", "tas"}

    # Family-specific packed 3D target masks.
    m_thetao = tgt["var_3d_masks"]["thetao"]
    assert m_thetao[..., 0:20, :, :].any()
    assert not m_thetao[..., 20:34, :, :].any()

    m_tsl = tgt["var_3d_masks"]["tsl"]
    assert not m_tsl[..., 0:20, :, :].any()
    assert m_tsl[..., 20:25, :, :].any()
    assert not m_tsl[..., 25:34, :, :].any()

    m_ua = tgt["var_3d_masks"]["ua"]
    assert not m_ua[..., 0:25, :, :].any()
    assert m_ua[..., 25:34, :, :].any()

    # Surface target masks follow mask-routing convention.
    assert tgt["var_2d_masks"]["tos"].any()      # ocean surface mask
    assert tgt["var_2d_masks"]["zos"].any()      # ocean surface mask
    assert tgt["var_2d_masks"]["mrsos"].any()    # land surface mask
    assert tgt["var_2d_masks"]["tas"].any()      # atmosphere/global mask
