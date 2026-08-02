import torch

from configs.xarray_config import XarrayConfig
from src.data.dataset import XarrayNextStep


def test_mask_selection_prefers_land_mask_for_land_vars():
    cfg = XarrayConfig(
        var_2d_names=("tos", "mrsos"),
        var_3d_names=("thetao", "tsl"),
        land_var_2d_names=("mrsos",),
        land_var_3d_names=("tsl",),
    )

    ds = object.__new__(XarrayNextStep)
    ds.cfg = cfg
    ds.ocean_mask_2d = torch.tensor([[True]], dtype=torch.bool)
    ds.land_mask_2d = torch.tensor([[False]], dtype=torch.bool)
    ds.ocean_mask_3d = torch.tensor([[[True]]], dtype=torch.bool)
    ds.land_mask_3d = torch.tensor([[[False]]], dtype=torch.bool)

    assert ds._resolve_mask("tos", is_3d=False).equal(ds.ocean_mask_2d)
    assert ds._resolve_mask("mrsos", is_3d=False).equal(ds.land_mask_2d)
    assert ds._resolve_mask("thetao", is_3d=True).equal(ds.ocean_mask_3d)
    assert ds._resolve_mask("tsl", is_3d=True).equal(ds.land_mask_3d)


def test_mask_selection_prefers_atmosphere_mask_for_atmosphere_vars():
    cfg = XarrayConfig(
        var_2d_names=("tas", "pr"),
        var_3d_names=("ua", "ta"),
        atmosphere_var_2d_names=("tas", "pr"),
        atmosphere_var_3d_names=("ua", "ta"),
    )

    ds = object.__new__(XarrayNextStep)
    ds.cfg = cfg
    ds.ocean_mask_2d = torch.tensor([[True]], dtype=torch.bool)
    ds.atmosphere_mask_2d = torch.tensor([[False]], dtype=torch.bool)
    ds.ocean_mask_3d = torch.tensor([[[True]]], dtype=torch.bool)
    ds.atmosphere_mask_3d = torch.tensor([[[False]]], dtype=torch.bool)

    assert ds._resolve_mask("tas", is_3d=False).equal(ds.atmosphere_mask_2d)
    assert ds._resolve_mask("pr", is_3d=False).equal(ds.atmosphere_mask_2d)
    assert ds._resolve_mask("ua", is_3d=True).equal(ds.atmosphere_mask_3d)
    assert ds._resolve_mask("ta", is_3d=True).equal(ds.atmosphere_mask_3d)
