import torch
from datetime import datetime

from src.models.oasis.batch import Batch, Metadata
from src.train.loss import next_step_loss


def _meta() -> Metadata:
    return Metadata(
        lat=torch.linspace(90.0, -90.0, 2),
        lon=torch.linspace(0.0, 1.0, 2),
        time=(datetime(2000, 1, 1),),
        atmos_levels=(1000.0, 925.0),
        rollout_step=0,
        packed_3d_pre_normalised=True,
    )


def test_step5_all_target_loss_uses_surface_and_3d_masks_and_weights():
    # Shapes: surf (B,T,H,W), atmos (B,T,C,H,W)
    shp2d = (1, 1, 2, 2)
    shp3d = (1, 1, 34, 2, 2)

    pred = Batch(
        surf_vars={
            "tos": torch.zeros(shp2d),
            "mrsos": torch.zeros(shp2d),
            "tas": torch.zeros(shp2d),
        },
        static_vars={},
        atmos_vars={
            "thetao": torch.zeros(shp3d),
            "tsl": torch.zeros(shp3d),
            "ua": torch.zeros(shp3d),
        },
        metadata=_meta(),
        surf_masks={
            "tos": torch.ones(shp2d, dtype=torch.bool),
            "mrsos": torch.ones(shp2d, dtype=torch.bool),
            "tas": torch.ones(shp2d, dtype=torch.bool),
        },
        atmos_masks={
            "thetao": torch.zeros(shp3d, dtype=torch.bool),
            "tsl": torch.zeros(shp3d, dtype=torch.bool),
            "ua": torch.zeros(shp3d, dtype=torch.bool),
        },
    )

    tgt = Batch(
        surf_vars={
            "tos": torch.ones(shp2d) * 1.0,   # mse=1
            "mrsos": torch.ones(shp2d) * 2.0, # mse=4
            "tas": torch.ones(shp2d) * 3.0,   # mse=9
        },
        static_vars={},
        atmos_vars={
            "thetao": torch.ones(shp3d) * 4.0, # mse=16 at valid cells
            "tsl": torch.ones(shp3d) * 5.0,    # mse=25 at valid cells
            "ua": torch.ones(shp3d) * 6.0,     # mse=36 at valid cells
        },
        metadata=_meta(),
        surf_masks={
            "tos": torch.ones(shp2d, dtype=torch.bool),
            "mrsos": torch.ones(shp2d, dtype=torch.bool),
            "tas": torch.ones(shp2d, dtype=torch.bool),
        },
        atmos_masks={
            "thetao": torch.zeros(shp3d, dtype=torch.bool),
            "tsl": torch.zeros(shp3d, dtype=torch.bool),
            "ua": torch.zeros(shp3d, dtype=torch.bool),
        },
    )

    # Assign family-local validity windows to emulate packed contract.
    tgt.atmos_masks["thetao"][:, :, 0:20, :, :] = True
    tgt.atmos_masks["tsl"][:, :, 20:25, :, :] = True
    tgt.atmos_masks["ua"][:, :, 25:34, :, :] = True

    weights = {
        "surface": {"tos": 1.0, "mrsos": 2.0, "tas": 3.0},
        "atmos": {"thetao": 1.0, "tsl": 2.0, "ua": 3.0},
    }

    total, breakdown = next_step_loss(pred, tgt, loss_weights=weights, return_breakdown=True)

    # Weighted total = (1*1 + 2*4 + 3*9 + 1*16 + 2*25 + 3*36) / (1+2+3+1+2+3)
    expected_total = (1 + 8 + 27 + 16 + 50 + 108) / 12.0
    assert abs(float(total.item()) - expected_total) < 1e-6

    assert abs(breakdown["loss/tos"] - 1.0) < 1e-6
    assert abs(breakdown["loss/mrsos"] - 4.0) < 1e-6
    assert abs(breakdown["loss/tas"] - 9.0) < 1e-6
    assert abs(breakdown["loss/thetao"] - 16.0) < 1e-6
    assert abs(breakdown["loss/tsl"] - 25.0) < 1e-6
    assert abs(breakdown["loss/ua"] - 36.0) < 1e-6

    assert abs(breakdown["loss/ocean"] - 8.5) < 1e-6
    assert abs(breakdown["loss/land"] - 14.5) < 1e-6
    assert abs(breakdown["loss/atmosphere"] - 22.5) < 1e-6
    assert abs(breakdown["loss/surface"] - 6.0) < 1e-6
    assert abs(breakdown["loss/total"] - expected_total) < 1e-6


def test_step5_all_target_loss_respects_zero_weight_disabling():
    shp2d = (1, 1, 2, 2)
    shp3d = (1, 1, 34, 2, 2)

    pred = Batch(
        surf_vars={"tas": torch.zeros(shp2d)},
        static_vars={},
        atmos_vars={"ua": torch.zeros(shp3d)},
        metadata=_meta(),
        surf_masks={"tas": torch.ones(shp2d, dtype=torch.bool)},
        atmos_masks={"ua": torch.ones(shp3d, dtype=torch.bool)},
    )

    tgt = Batch(
        surf_vars={"tas": torch.ones(shp2d) * 10.0},
        static_vars={},
        atmos_vars={"ua": torch.ones(shp3d) * 10.0},
        metadata=_meta(),
        surf_masks={"tas": torch.ones(shp2d, dtype=torch.bool)},
        atmos_masks={"ua": torch.ones(shp3d, dtype=torch.bool)},
    )

    total, breakdown = next_step_loss(
        pred,
        tgt,
        loss_weights={"surface": {"tas": 0.0}, "atmos": {"ua": 1.0}},
        return_breakdown=True,
    )

    # tas excluded by zero weight, ua alone contributes mse=100
    assert abs(float(total.item()) - 100.0) < 1e-6
    assert "loss/tas" not in breakdown
    assert abs(breakdown["loss/ua"] - 100.0) < 1e-6
