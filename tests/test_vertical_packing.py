import pytest
import torch

from src.data.vertical_packing import (
    FAMILY_SLICES,
    PACKED_LEVEL_COUNT,
    get_variable_family,
    pack_native_mask,
    pack_native_tensor,
    unpack_native_tensor,
    validate_packed_tensor,
)


def _unused_channel_selector(variable_name: str) -> torch.Tensor:
    family = get_variable_family(variable_name)
    used = FAMILY_SLICES[family]
    selector = torch.ones(PACKED_LEVEL_COUNT, dtype=torch.bool)
    selector[used] = False
    return selector


def test_ocean_tensor_packs_to_expected_shape() -> None:
    x = torch.randn(2, 2, 20, 8, 16)
    packed = pack_native_tensor(x, "thetao")
    assert packed.shape == (2, 2, 34, 8, 16)


def test_land_tensor_packs_into_land_slice() -> None:
    x = torch.arange(2 * 1 * 5 * 3 * 4, dtype=torch.float32).reshape(2, 1, 5, 3, 4)
    packed = pack_native_tensor(x, "tsl")
    restored = unpack_native_tensor(packed, "tsl")
    assert torch.equal(restored, x)
    assert torch.equal(packed[..., 20:25, :, :], x)


def test_atmos_tensor_packs_into_atmos_slice() -> None:
    x = torch.randn(1, 2, 9, 6, 7)
    packed = pack_native_tensor(x, "ua")
    assert torch.equal(packed[..., 25:34, :, :], x)


def test_unused_tensor_slots_are_zero() -> None:
    x = torch.randn(2, 2, 20, 4, 5)
    packed = pack_native_tensor(x, "thetao")
    outside = _unused_channel_selector("thetao")
    assert torch.all(packed[..., outside, :, :] == 0)


def test_unused_mask_slots_are_false() -> None:
    m = torch.rand(2, 2, 5, 4, 5) > 0.5
    packed = pack_native_mask(m, "tsl")
    outside = _unused_channel_selector("tsl")
    assert not torch.any(packed[..., outside, :, :])


def test_pack_then_unpack_recovers_tensor_and_mask() -> None:
    x = torch.randn(2, 2, 9, 4, 4)
    m = torch.rand(2, 2, 9, 4, 4) > 0.5
    packed_x = pack_native_tensor(x, "zg")
    packed_m = pack_native_mask(m, "zg")
    assert torch.equal(unpack_native_tensor(packed_x, "zg"), x)
    assert torch.equal(unpack_native_tensor(packed_m, "zg"), m)


def test_incorrect_native_level_count_raises_informative_error() -> None:
    x = torch.randn(2, 2, 19, 8, 16)
    with pytest.raises(ValueError, match="expected 20"):
        pack_native_tensor(x, "thetao")


def test_one_level_atmospheric_tensor_is_rejected() -> None:
    x = torch.randn(2, 2, 1, 8, 16)
    with pytest.raises(ValueError, match="expected 9"):
        pack_native_tensor(x, "ua")


def test_nan_in_packed_input_is_rejected() -> None:
    x = torch.randn(2, 2, 20, 4, 4)
    packed = pack_native_tensor(x, "so")
    packed[..., 0, 0, 0] = torch.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        validate_packed_tensor(packed, "so")


def test_unknown_variable_name_is_rejected() -> None:
    x = torch.randn(2, 2, 20, 8, 16)
    with pytest.raises(ValueError, match="Unsupported variable"):
        pack_native_tensor(x, "unknown_var")


def test_validate_packed_tensor_checks_nonzero_outside_slice() -> None:
    x = torch.randn(2, 2, 20, 3, 3)
    packed = pack_native_tensor(x, "vo")
    packed[..., 21, :, :] = 1.0
    with pytest.raises(ValueError, match="non-zero values"):
        validate_packed_tensor(packed, "vo")


def test_validate_packed_tensor_checks_mask_outside_slice() -> None:
    x = torch.randn(1, 1, 5, 3, 3)
    packed_x = pack_native_tensor(x, "tsl")
    packed_m = pack_native_mask(torch.ones_like(x, dtype=torch.bool), "tsl")
    packed_m[..., 0, :, :] = True
    with pytest.raises(ValueError, match="True values"):
        validate_packed_tensor(packed_x, "tsl", mask=packed_m)
