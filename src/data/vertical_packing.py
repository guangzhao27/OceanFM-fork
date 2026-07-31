from __future__ import annotations

import torch

PACKED_LEVEL_COUNT = 34
PACKED_LEVEL_COORDS = tuple(float(i) for i in range(PACKED_LEVEL_COUNT))

FAMILY_SLICES = {
    "ocean": slice(0, 20),
    "land": slice(20, 25),
    "atmosphere": slice(25, 34),
}

EXPECTED_NATIVE_LEVEL_COUNTS = {
    "ocean": 20,
    "land": 5,
    "atmosphere": 9,
}

VARIABLE_TO_FAMILY = {
    "thetao": "ocean",
    "so": "ocean",
    "uo": "ocean",
    "vo": "ocean",
    "tsl": "land",
    "ua": "atmosphere",
    "va": "atmosphere",
    "ta": "atmosphere",
    "hus": "atmosphere",
    "zg": "atmosphere",
}


def get_variable_family(variable_name: str) -> str:
    """Return the packing family for a supported variable name."""
    try:
        return VARIABLE_TO_FAMILY[variable_name]
    except KeyError as exc:
        supported = ", ".join(sorted(VARIABLE_TO_FAMILY))
        raise ValueError(
            f"Unsupported variable '{variable_name}'. Supported variables: {supported}."
        ) from exc


def _check_vertical_rank(tensor: torch.Tensor, tensor_name: str) -> None:
    if tensor.dim() < 3:
        raise ValueError(
            f"{tensor_name} must have at least 3 dimensions with vertical axis at index -3; "
            f"got shape {tuple(tensor.shape)}."
        )


def _validate_native_level_count(
    tensor: torch.Tensor,
    variable_name: str,
    tensor_name: str,
) -> str:
    family = get_variable_family(variable_name)
    expected = EXPECTED_NATIVE_LEVEL_COUNTS[family]
    found = int(tensor.shape[-3])
    if found != expected:
        raise ValueError(
            f"{tensor_name} for variable '{variable_name}' has {found} levels; "
            f"expected {expected} for family '{family}'."
        )
    return family


def pack_native_tensor(
    tensor: torch.Tensor,
    variable_name: str,
    fill_value: int | float = 0,
) -> torch.Tensor:
    """Pack a native 3D variable tensor into the shared 34-level layout."""
    _check_vertical_rank(tensor, "tensor")
    family = _validate_native_level_count(tensor, variable_name, "tensor")

    out_shape = list(tensor.shape)
    out_shape[-3] = PACKED_LEVEL_COUNT
    packed = torch.full(
        out_shape,
        fill_value=fill_value,
        dtype=tensor.dtype,
        device=tensor.device,
    )
    packed[..., FAMILY_SLICES[family], :, :] = tensor
    return packed


def pack_native_mask(mask: torch.Tensor, variable_name: str) -> torch.Tensor:
    """Pack a native 3D variable validity mask into the shared 34-level layout."""
    _check_vertical_rank(mask, "mask")
    family = _validate_native_level_count(mask, variable_name, "mask")

    out_shape = list(mask.shape)
    out_shape[-3] = PACKED_LEVEL_COUNT
    packed = torch.zeros(out_shape, dtype=torch.bool, device=mask.device)
    packed[..., FAMILY_SLICES[family], :, :] = mask.to(dtype=torch.bool)
    return packed


def unpack_native_tensor(packed_tensor: torch.Tensor, variable_name: str) -> torch.Tensor:
    """Unpack a variable-specific native level block from the shared 34-level layout."""
    _check_vertical_rank(packed_tensor, "packed_tensor")
    family = get_variable_family(variable_name)
    packed_levels = int(packed_tensor.shape[-3])
    if packed_levels != PACKED_LEVEL_COUNT:
        raise ValueError(
            f"packed_tensor for variable '{variable_name}' has {packed_levels} packed levels; "
            f"expected {PACKED_LEVEL_COUNT}."
        )
    return packed_tensor[..., FAMILY_SLICES[family], :, :]


def validate_packed_tensor(
    tensor: torch.Tensor,
    variable_name: str,
    mask: torch.Tensor | None = None,
) -> None:
    """Validate that a packed tensor follows the canonical layout for one variable."""
    _check_vertical_rank(tensor, "tensor")
    family = get_variable_family(variable_name)

    packed_levels = int(tensor.shape[-3])
    if packed_levels != PACKED_LEVEL_COUNT:
        raise ValueError(
            f"Packed tensor for variable '{variable_name}' has {packed_levels} packed levels; "
            f"expected {PACKED_LEVEL_COUNT}."
        )

    if not torch.isfinite(tensor).all():
        raise ValueError(f"Packed tensor for variable '{variable_name}' contains NaN or Inf.")

    outside = torch.ones(PACKED_LEVEL_COUNT, dtype=torch.bool, device=tensor.device)
    outside[FAMILY_SLICES[family]] = False
    if not torch.all(tensor[..., outside, :, :] == 0):
        raise ValueError(
            f"Packed tensor for variable '{variable_name}' has non-zero values "
            "outside its assigned family slice."
        )

    if mask is not None:
        _check_vertical_rank(mask, "mask")
        if mask.shape != tensor.shape:
            raise ValueError(
                f"mask shape {tuple(mask.shape)} must match tensor shape {tuple(tensor.shape)}."
            )
        if mask.dtype != torch.bool:
            raise ValueError("mask must have dtype torch.bool.")
        if torch.any(mask[..., outside, :, :]):
            raise ValueError(
                f"Packed mask for variable '{variable_name}' has True values "
                "outside its assigned family slice."
            )
