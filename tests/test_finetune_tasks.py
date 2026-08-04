from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr
from omegaconf import OmegaConf

from src.finetune.config import load_finetuning_task_config
from src.finetune.dataset import RegionalFineTuneDataset
from src.finetune.losses import compute_finetune_loss
from src.finetune.model import (
    MultiRegionalFineTuningModel,
    RegionalCrossAttentionHead,
    RegionalFineTuningModel,
    build_three_head_regional_finetuning_model,
)
from src.finetune.train import load_finetune_checkpoint, save_finetune_checkpoint


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "deepspeed_config.yaml"
TASK_DIR = REPO_ROOT / "configs" / "finetuning" / "tasks"


@pytest.fixture
def synthetic_task_data(tmp_path):
    time = np.arange(30, dtype=np.int32)
    lat = np.array([50.0, 40.0, 30.0, 25.0, 20.0, 10.0, 4.5, 0.0, -4.5, -10.0, -20.0, -25.0, -50.0], dtype=np.float32)
    lon = np.array([0.0, 50.0, 100.0, 150.0, 190.5, 200.5, 210.5, 220.5, 230.5, 239.5, 250.0, 260.0, 270.0, 280.0, 290.0, 300.0, 350.0], dtype=np.float32)

    time_grid = time[:, None, None].astype(np.float32)
    lat_grid = lat[None, :, None]
    lon_grid = lon[None, None, :]

    tos = time_grid + lat_grid * 0.1 + lon_grid * 0.01
    uas = time_grid * 0.5 + lat_grid * 0.02
    vas = time_grid * -0.25 + lon_grid * 0.01
    psl = 1000.0 + time_grid * 2.0 + lat_grid * 0.2 + lon_grid * 0.05
    pr = np.where((lat_grid >= 25.0) & (lon_grid >= 239.5) & (lon_grid <= 290.0), (time_grid % 3) * 0.1, 0.0)

    ds = xr.Dataset(
        {
            "tos": (("time", "lat", "lon"), tos.astype(np.float32)),
            "uas": (("time", "lat", "lon"), uas.astype(np.float32)),
            "vas": (("time", "lat", "lon"), vas.astype(np.float32)),
            "psl": (("time", "lat", "lon"), psl.astype(np.float32)),
            "pr": (("time", "lat", "lon"), pr.astype(np.float32)),
        },
        coords={"time": time, "lat": lat, "lon": lon},
    )
    data_path = tmp_path / "synthetic_finetune.nc"
    ds.to_netcdf(data_path)

    ocean_mask = np.ones((lat.size, lon.size), dtype=np.int8)
    ocean_mask[np.where(lat == 4.5)[0][0], np.where(lon == 200.5)[0][0]] = 0
    ocean_mask[np.where(lat == 25.0)[0][0], np.where(lon == 250.0)[0][0]] = 0
    land_mask = np.zeros((lat.size, lon.size), dtype=np.int8)
    lat_sel = np.where((lat >= 25.0) & (lat <= 50.0))[0]
    lon_sel = np.where((lon >= 239.5) & (lon <= 290.0))[0]
    land_mask[np.ix_(lat_sel, lon_sel)] = 1

    ocean_mask_path = tmp_path / "ocean_mask.nc"
    land_mask_path = tmp_path / "land_mask.nc"
    ocean3d_path = tmp_path / "ocean3d_mask.nc"
    land3d_path = tmp_path / "land3d_mask.nc"
    xr.Dataset({"mask": (("lat", "lon"), ocean_mask)}, coords={"lat": lat, "lon": lon}).to_netcdf(ocean_mask_path)
    xr.Dataset({"mask": (("lat", "lon"), land_mask)}, coords={"lat": lat, "lon": lon}).to_netcdf(land_mask_path)
    xr.Dataset({"mask": (("level", "lat", "lon"), np.ones((1, lat.size, lon.size), dtype=np.int8))}, coords={"level": [0.0], "lat": lat, "lon": lon}).to_netcdf(ocean3d_path)
    xr.Dataset({"mask": (("level", "lat", "lon"), np.ones((1, lat.size, lon.size), dtype=np.int8))}, coords={"level": [0.0], "lat": lat, "lon": lon}).to_netcdf(land3d_path)

    stats_path = tmp_path / "stats.nc"
    xr.Dataset(
        {
            "tos_mean": xr.DataArray(10.0),
            "tos_std": xr.DataArray(2.0),
            "uas_mean": xr.DataArray(1.0),
            "uas_std": xr.DataArray(4.0),
            "vas_mean": xr.DataArray(-2.0),
            "vas_std": xr.DataArray(5.0),
            "psl_mean": xr.DataArray(1000.0),
            "psl_std": xr.DataArray(10.0),
            "pr_mean": xr.DataArray(0.2),
            "pr_std": xr.DataArray(0.5),
        }
    ).to_netcdf(stats_path)

    cfg = OmegaConf.load(CONFIG_PATH)
    cfg.xarray.data_paths = [str(data_path)]
    cfg.xarray.external_stats_path = str(stats_path)
    cfg.xarray.ocean_mask_2d_path = str(ocean_mask_path)
    cfg.xarray.ocean_mask_3d_path = str(ocean3d_path)
    cfg.xarray.land_mask_2d_path = str(land_mask_path)
    cfg.xarray.land_mask_3d_path = str(land3d_path)
    cfg.xarray.normalise_inputs = True
    cfg.xarray.normalise_targets = True
    return cfg


def _load_dataset(cfg, task_name: str, target_mask_override: str | None = None):
    task_cfg = load_finetuning_task_config(task_name, TASK_DIR)
    if target_mask_override is not None:
        task_cfg = replace(task_cfg, target_mask=target_mask_override)
    return RegionalFineTuneDataset(cfg.xarray.data_paths[0], cfg.xarray, task_cfg), task_cfg


def test_task_configs_are_single_variable():
    for task_name in ("nino34_sst", "north_america_psl", "north_america_precipitation", "north_america_pr"):
        task_cfg = load_finetuning_task_config(task_name, TASK_DIR)
        assert len(task_cfg.target_variables) == 1
        assert task_cfg.output_channels == 1


def test_legacy_precipitation_task_name_resolves_to_canonical_config():
    canonical = load_finetuning_task_config("north_america_pr", TASK_DIR)
    legacy = load_finetuning_task_config("north_america_precipitation", TASK_DIR)
    assert legacy.name == canonical.name
    assert legacy.target_variables == canonical.target_variables


def test_nino34_shape_and_ocean_mask(synthetic_task_data):
    dataset, task_cfg = _load_dataset(synthetic_task_data, "nino34_sst")
    sample = dataset[0]
    assert sample["targets"].shape == (task_cfg.horizon, 1, 3, 6)
    assert sample["target_mask"].shape == (task_cfg.horizon, 1, 3, 6)
    assert not bool(sample["target_mask"][0, 0, 0, 1].item())


def test_north_america_psl_geographic_and_land_override(synthetic_task_data):
    geographic_dataset, task_cfg = _load_dataset(synthetic_task_data, "north_america_psl")
    geographic_sample = geographic_dataset[0]
    assert geographic_sample["targets"].shape == (task_cfg.horizon, 1, 4, 6)
    assert bool(geographic_sample["target_mask"][0, 0, 0, 1].item())

    land_dataset, _ = _load_dataset(synthetic_task_data, "north_america_psl", target_mask_override="land")
    land_sample = land_dataset[0]
    assert not bool(land_sample["target_mask"][0, 0, 0, 1].item())


def test_precipitation_shape_land_mask_and_target_stats(synthetic_task_data):
    dataset, task_cfg = _load_dataset(synthetic_task_data, "north_america_precipitation")
    sample = dataset[0]
    assert sample["targets"].shape == (task_cfg.horizon, 1, 4, 6)
    assert sample["target_mask"].shape == (task_cfg.horizon, 1, 4, 6)
    assert bool(sample["target_mask"][0, 0, 0, 1].item())

    raw_value = 0.0
    expected = (raw_value - 0.2) / 0.5
    assert sample["targets"][0, 0, 0, 0].item() == pytest.approx(expected)


def test_psl_uses_psl_normalisation_stats(synthetic_task_data):
    dataset, _ = _load_dataset(synthetic_task_data, "north_america_psl")
    sample = dataset[0]
    raw_value = 1000.0 + 12.0 * 2.0 + 25.0 * 0.2 + 239.5 * 0.05
    expected = (raw_value - 1000.0) / 10.0
    assert sample["targets"][0, 0, 0, 0].item() == pytest.approx(expected)


def test_precipitation_log1p_loss_is_finite_with_dry_masked_cells(synthetic_task_data):
    dataset, task_cfg = _load_dataset(synthetic_task_data, "north_america_precipitation")
    sample = dataset[0]
    batch = {
        "targets": sample["targets"].unsqueeze(0),
        "target_mask": sample["target_mask"].unsqueeze(0),
        "target_latitudes": sample["target_latitudes"],
    }
    prediction = torch.zeros_like(batch["targets"])
    loss_cfg = OmegaConf.create({"type": "log1p_masked_mse", "huber_delta": 1.0, "nino34_index_weight": 0.0})
    loss = compute_finetune_loss(
        prediction,
        batch,
        task_cfg,
        loss_cfg,
        target_stats={"mean": 0.2, "std": 0.5},
        normalise_targets=True,
    )
    assert torch.isfinite(loss)


class _FakeBackbone(torch.nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))
        self.embed_dim = embed_dim

    def encode_tokens(self, batch):
        batch_size = next(iter(batch.surf_vars.values())).shape[0]
        token_count = 9
        base = torch.ones((batch_size, token_count, self.embed_dim), dtype=torch.float32)
        return base * self.scale


def test_forward_backward_and_frozen_backbone_no_grads():
    head = RegionalCrossAttentionHead(embed_dim=16, num_leads=12, target_height=4, target_width=6, dropout=0.0)
    backbone = _FakeBackbone(embed_dim=16)
    model = RegionalFineTuningModel(backbone=backbone, head=head, task_name="north_america_psl", target_variable="psl")
    model.freeze_backbone()

    class _Batch:
        def __init__(self):
            self.surf_vars = {"tos": torch.zeros((2, 12, 8, 8))}

    output = model({"inputs": _Batch()})
    assert output.predictions.shape == (2, 12, 1, 4, 6)
    loss = output.predictions.square().mean()
    loss.backward()
    assert backbone.scale.grad is None
    assert any(parameter.grad is not None for parameter in head.parameters())


def test_checkpoint_task_mismatch_is_rejected(tmp_path):
    head = RegionalCrossAttentionHead(embed_dim=16, num_leads=12, target_height=4, target_width=6, dropout=0.0)
    model = RegionalFineTuningModel(backbone=_FakeBackbone(embed_dim=16), head=head, task_name="north_america_psl", target_variable="psl")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    checkpoint_dir = tmp_path / "north_america_psl"
    metadata = {
        "task_name": "north_america_psl",
        "target_variable": "psl",
        "target_region": {},
        "backbone_stage": "S",
        "pretrained_checkpoint": None,
        "normalization_source": "stats.nc",
    }
    save_finetune_checkpoint(model, checkpoint_dir, epoch=1, metadata=metadata, optimizer=optimizer, is_best=True)

    expected_metadata = dict(metadata)
    expected_metadata["task_name"] = "north_america_precipitation"
    expected_metadata["target_variable"] = "pr"
    with pytest.raises(ValueError, match="Checkpoint metadata mismatch"):
        load_finetune_checkpoint(model, str(checkpoint_dir / "best.pt"), expected_metadata, device="cpu")


def test_three_head_model_has_exact_required_heads_and_separate_outputs():
    backbone = _FakeBackbone(embed_dim=16)
    heads = {
        "nino34_sst": RegionalCrossAttentionHead(embed_dim=16, num_leads=12, target_height=3, target_width=6, dropout=0.0),
        "north_america_psl": RegionalCrossAttentionHead(embed_dim=16, num_leads=12, target_height=4, target_width=6, dropout=0.0),
        "north_america_pr": RegionalCrossAttentionHead(embed_dim=16, num_leads=12, target_height=4, target_width=6, dropout=0.0),
    }
    model = MultiRegionalFineTuningModel(backbone=backbone, heads=heads)

    class _Batch:
        def __init__(self):
            self.surf_vars = {"tos": torch.zeros((2, 12, 8, 8))}

    output = model({"inputs": _Batch()})
    assert set(output.predictions.keys()) == {"nino34_sst", "north_america_psl", "north_america_pr"}
    assert output.predictions["nino34_sst"].shape == (2, 12, 1, 3, 6)
    assert output.predictions["north_america_psl"].shape == (2, 12, 1, 4, 6)
    assert output.predictions["north_america_pr"].shape == (2, 12, 1, 4, 6)


def test_three_head_model_rejects_missing_or_extra_head_names():
    backbone = _FakeBackbone(embed_dim=8)
    missing = {
        "nino34_sst": RegionalCrossAttentionHead(embed_dim=8, num_leads=12, target_height=3, target_width=6, dropout=0.0),
        "north_america_psl": RegionalCrossAttentionHead(embed_dim=8, num_leads=12, target_height=4, target_width=6, dropout=0.0),
    }
    with pytest.raises(ValueError, match="Missing required downstream head"):
        MultiRegionalFineTuningModel(backbone=backbone, heads=missing)

    extra = {
        "nino34_sst": RegionalCrossAttentionHead(embed_dim=8, num_leads=12, target_height=3, target_width=6, dropout=0.0),
        "north_america_psl": RegionalCrossAttentionHead(embed_dim=8, num_leads=12, target_height=4, target_width=6, dropout=0.0),
        "north_america_pr": RegionalCrossAttentionHead(embed_dim=8, num_leads=12, target_height=4, target_width=6, dropout=0.0),
        "other": RegionalCrossAttentionHead(embed_dim=8, num_leads=12, target_height=1, target_width=1, dropout=0.0),
    }
    with pytest.raises(ValueError, match="Unsupported downstream head name"):
        MultiRegionalFineTuningModel(backbone=backbone, heads=extra)


def test_three_head_builder_creates_independent_parameters():
    class _StubPart:
        def __init__(self, embed_dim: int):
            self.embed_dim = embed_dim

    class _StubOASIS(torch.nn.Module):
        def __init__(self, embed_dim: int):
            super().__init__()
            self.decoder = _StubPart(embed_dim)
            self.encoder = _StubPart(embed_dim)

    model = build_three_head_regional_finetuning_model(
        _StubOASIS(embed_dim=32),
        target_shapes={
            "nino34_sst": (3, 6),
            "north_america_psl": (4, 6),
            "north_america_pr": (4, 6),
        },
        num_leads=12,
        dropout=0.1,
    )
    assert isinstance(model, MultiRegionalFineTuningModel)

    assert model.heads["north_america_psl"].output_projection.weight is not model.heads["north_america_pr"].output_projection.weight
    assert model.heads["north_america_psl"].lead_queries is not model.heads["north_america_pr"].lead_queries