import datetime as dt

import pytest
import torch

from src.data.vertical_packing import PACKED_LEVEL_COORDS, PACKED_LEVEL_COUNT
from src.models.oasis import Batch, Metadata, OASIS


def _make_packed_batch(h: int = 8, w: int = 8) -> Batch:
    b, t, c = 1, 2, PACKED_LEVEL_COUNT
    lat = torch.linspace(60, -60, h)
    lon = torch.linspace(0, 360 - 360 / w, w)

    surf = {"tos": torch.full((b, t, h, w), 1.25)}
    atmos = {
        "thetao": torch.zeros((b, t, c, h, w)),
        "tsl": torch.zeros((b, t, c, h, w)),
        "ua": torch.zeros((b, t, c, h, w)),
    }
    masks = {k: torch.zeros_like(v, dtype=torch.bool) for k, v in atmos.items()}

    atmos["thetao"][:, :, 0:20] = 2.0
    atmos["tsl"][:, :, 20:25] = 3.0
    atmos["ua"][:, :, 25:34] = 4.0

    masks["thetao"][:, :, 0:20] = True
    masks["tsl"][:, :, 20:25] = True
    masks["ua"][:, :, 25:34] = True

    meta = Metadata(
        lat=lat,
        lon=lon,
        time=(dt.datetime(2000, 1, 1),),
        atmos_levels=PACKED_LEVEL_COORDS,
        packed_3d_pre_normalised=True,
    )
    return Batch(
        surf_vars=surf,
        static_vars={},
        atmos_vars=atmos,
        metadata=meta,
        atmos_masks=masks,
    )


def test_packed_metadata_has_34_levels():
    batch = _make_packed_batch()
    assert len(batch.metadata.atmos_levels) == 34
    assert tuple(float(v) for v in batch.metadata.atmos_levels) == PACKED_LEVEL_COORDS


def test_normalise_leaves_packed_3d_and_surface_unchanged():
    batch = _make_packed_batch()
    before_surf = batch.surf_vars["tos"].clone()
    before_atmos = {k: v.clone() for k, v in batch.atmos_vars.items()}
    normed = batch.normalise(surf_stats={"tos": (9.0, 2.0)})

    assert torch.equal(normed.surf_vars["tos"], before_surf)
    for k in before_atmos:
        assert torch.equal(normed.atmos_vars[k], before_atmos[k])


def test_packed_normalise_does_not_call_pressure_normaliser(monkeypatch):
    batch = _make_packed_batch()

    def _boom(*_args, **_kwargs):
        raise AssertionError("normalise_atmos_var should not be called in packed mode")

    monkeypatch.setattr("src.models.oasis.batch.normalise_atmos_var", _boom)
    _ = batch.normalise(surf_stats={"tos": (0.0, 1.0)})


def test_unnormalise_raises_for_packed_mode():
    batch = _make_packed_batch()
    with pytest.raises(NotImplementedError, match="Packed 3D tensors"):
        _ = batch.unnormalise(surf_stats={"tos": (0.0, 1.0)})


def test_to_device_preserves_packed_masks_bool_dtype_and_shapes():
    batch = _make_packed_batch()
    moved = batch.to("cpu")
    for k, mask in moved.atmos_masks.items():
        assert mask.dtype == torch.bool
        assert mask.shape == moved.atmos_vars[k].shape
        assert moved.atmos_vars[k].shape[2] == 34


def test_crop_preserves_mask_alignment_and_34_levels():
    batch = _make_packed_batch(h=17, w=8)
    cropped = batch.crop(patch_size=4)
    for k, v in cropped.atmos_vars.items():
        assert v.shape[2] == 34
        assert cropped.atmos_masks[k].shape == v.shape
        assert cropped.atmos_masks[k].dtype == torch.bool


def test_invalid_packed_metadata_length_is_rejected():
    batch = _make_packed_batch()
    batch_bad = Batch(
        surf_vars=batch.surf_vars,
        static_vars=batch.static_vars,
        atmos_vars=batch.atmos_vars,
        atmos_masks=batch.atmos_masks,
        metadata=Metadata(
            lat=batch.metadata.lat,
            lon=batch.metadata.lon,
            time=batch.metadata.time,
            atmos_levels=(0.0, 1.0),
            packed_3d_pre_normalised=True,
        ),
    )
    with pytest.raises(ValueError, match="requires 34 metadata levels"):
        batch_bad.validate_packed_inputs()


def test_packed_batch_reaches_encoder_boundary_without_preprocess_errors():
    batch = _make_packed_batch(h=16, w=16)

    model = OASIS(
        surf_vars=("tos",),
        static_vars=(),
        atmos_vars=("thetao", "tsl", "ua"),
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
    ).eval()

    def _hook(_module, args):
        incoming = args[0]
        assert incoming.metadata.packed_3d_pre_normalised
        assert len(incoming.metadata.atmos_levels) == 34
        assert incoming.atmos_masks is not None
        for name, tensor in incoming.atmos_vars.items():
            assert tensor.shape[2] == 34
            assert torch.isfinite(tensor).all()
            assert incoming.atmos_masks[name].shape == tensor.shape
            assert incoming.atmos_masks[name].dtype == torch.bool
        raise RuntimeError("ENCODER_BOUNDARY_REACHED")

    handle = model.encoder.register_forward_pre_hook(_hook)
    try:
        with pytest.raises(RuntimeError, match="ENCODER_BOUNDARY_REACHED"):
            with torch.no_grad():
                _ = model(batch)
    finally:
        handle.remove()
