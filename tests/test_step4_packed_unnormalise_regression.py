import datetime as dt

import torch

from src.data.vertical_packing import PACKED_LEVEL_COORDS, PACKED_LEVEL_COUNT
from src.models.oasis import Batch, Metadata, OASIS


class _FakeEncoder(torch.nn.Module):
    def __init__(self, patch_size: int = 4, latent_levels: int = 4, embed_dim: int = 8):
        super().__init__()
        self.patch_size = patch_size
        self.latent_levels = latent_levels
        self._embed_dim = embed_dim

    def forward(self, batch, lead_time):
        _ = lead_time
        b = next(iter(batch.surf_vars.values())).shape[0]
        h, w = batch.spatial_shape
        l_spatial = (h // self.patch_size) * (w // self.patch_size)
        return torch.zeros((b, self.latent_levels * l_spatial, self._embed_dim), device=batch.metadata.lat.device)


class _FakeBackbone(torch.nn.Module):
    def forward(self, x, **kwargs):
        _ = kwargs
        return x


class _FakeDecoder(torch.nn.Module):
    def forward(self, x, batch, patch_res, lead_time):
        _ = x, patch_res, lead_time
        b = next(iter(batch.surf_vars.values())).shape[0]
        h, w = batch.spatial_shape
        surf = {k: torch.zeros((b, h, w), device=batch.metadata.lat.device) for k in batch.surf_vars.keys()}
        atmos = {
            k: torch.zeros((b, PACKED_LEVEL_COUNT, h, w), device=batch.metadata.lat.device)
            for k in batch.atmos_vars.keys()
        }
        return Batch(
            surf_vars=surf,
            static_vars=batch.static_vars,
            atmos_vars=atmos,
            metadata=Metadata(
                lat=batch.metadata.lat,
                lon=batch.metadata.lon,
                time=batch.metadata.time,
                atmos_levels=batch.metadata.atmos_levels,
                rollout_step=batch.metadata.rollout_step + 1,
                packed_3d_pre_normalised=batch.metadata.packed_3d_pre_normalised,
            ),
        )


def test_model_forward_skips_unnormalise_in_packed_mode(monkeypatch):
    b, t, h, w = 1, 2, 16, 16

    mask = torch.zeros((b, t, PACKED_LEVEL_COUNT, h, w), dtype=torch.bool)
    mask[:, :, 25:34, :, :] = True

    batch = Batch(
        surf_vars={"tos": torch.zeros((b, t, h, w))},
        static_vars={},
        atmos_vars={"ua": torch.zeros((b, t, PACKED_LEVEL_COUNT, h, w))},
        metadata=Metadata(
            lat=torch.linspace(60, -60, h),
            lon=torch.linspace(0, 337.5, w),
            time=(dt.datetime(2000, 1, 1),),
            atmos_levels=PACKED_LEVEL_COORDS,
            packed_3d_pre_normalised=True,
        ),
        atmos_masks={"ua": mask},
    )

    model = OASIS(
        surf_vars=("tos",),
        static_vars=(),
        atmos_vars=("ua",),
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

    model.encoder = _FakeEncoder()
    model.backbone = _FakeBackbone()
    model.decoder = _FakeDecoder()
    model._dummy_param = torch.nn.Parameter(torch.zeros(1))

    def _boom(*args, **kwargs):
        _ = args, kwargs
        raise AssertionError("Batch.unnormalise must not be called in packed mode")

    monkeypatch.setattr(Batch, "unnormalise", _boom)

    with torch.no_grad():
        pred = model(batch)

    assert pred.metadata.packed_3d_pre_normalised
    assert pred.atmos_vars["ua"].shape == (b, 1, PACKED_LEVEL_COUNT, h, w)
