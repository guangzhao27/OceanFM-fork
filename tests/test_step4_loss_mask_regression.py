import datetime as dt

import torch

from src.models.oasis import Batch, Metadata
from src.train.loss import next_step_loss


def test_next_step_loss_excludes_padded_slots_with_atmos_masks():
    b, t, c, h, w = 1, 1, 34, 1, 1
    levels = tuple(float(i) for i in range(c))

    pred = torch.zeros((b, t, c, h, w), dtype=torch.float32)
    tgt = torch.zeros((b, t, c, h, w), dtype=torch.float32)

    # Put error only in padded region for an ocean variable.
    pred[:, :, 25:34, :, :] = 10.0

    ocean_mask = torch.zeros((b, t, c, h, w), dtype=torch.bool)
    ocean_mask[:, :, 0:20, :, :] = True

    meta = Metadata(
        lat=torch.tensor([0.0]),
        lon=torch.tensor([0.0]),
        time=(dt.datetime(2000, 1, 1),),
        atmos_levels=levels,
        packed_3d_pre_normalised=True,
    )

    pred_batch = Batch(
        surf_vars={},
        static_vars={},
        atmos_vars={"thetao": pred},
        metadata=meta,
        atmos_masks={"thetao": ocean_mask},
    )
    tgt_batch = Batch(
        surf_vars={},
        static_vars={},
        atmos_vars={"thetao": tgt},
        metadata=meta,
        atmos_masks={"thetao": ocean_mask},
    )

    loss = next_step_loss(pred_batch, tgt_batch)

    # Error exists only in masked-out padded channels, so loss should be exactly zero.
    assert torch.allclose(loss, torch.tensor(0.0, dtype=loss.dtype))
