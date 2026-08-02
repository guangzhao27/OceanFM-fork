"""Tripwire tests for the OceanFM data contract in configs/deepspeed_config.yaml.

The safety rules pin variable ordering, masks, and normalization assumptions
across the whole pipeline. If someone reorders/renames variables or changes
level_num / temporal windowing, these fail loudly so the stats files, masks,
loss, and plotting code get updated in lockstep (see .github/copilot-instructions.md).
"""
from pathlib import Path

import pytest
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "deepspeed_config.yaml"

EXPECTED_VAR_2D = ["tos", "sos", "zos", "uas", "vas", "sithick", "siconc"]
EXPECTED_VAR_3D = ["thetao", "so", "uo", "vo"]
EXPECTED_STATIC = ["ocean_mask_2d"]
EXPECTED_LEVEL_NUM = 9


@pytest.fixture(scope="module")
def cfg():
    assert CONFIG_PATH.exists(), f"missing config: {CONFIG_PATH}"
    return OmegaConf.load(CONFIG_PATH)


# ----------------------------------------------------------- variable ordering
def test_var_2d_names_exact_order(cfg):
    assert list(cfg.xarray.var_2d_names) == EXPECTED_VAR_2D


def test_var_3d_names_exact_order(cfg):
    assert list(cfg.xarray.var_3d_names) == EXPECTED_VAR_3D


def test_static_names(cfg):
    assert list(cfg.xarray.static_names) == EXPECTED_STATIC


def test_exclude_vars_are_known_variables(cfg):
    known = set(cfg.xarray.var_2d_names) | set(cfg.xarray.var_3d_names)
    excluded = set(cfg.xarray.get("exclude_vars_from_loss", []) or [])
    assert excluded <= known, f"exclude_vars_from_loss references unknown vars: {excluded - known}"


# -------------------------------------------------------------- shapes / windows
def test_level_num(cfg):
    assert cfg.xarray.level_num == EXPECTED_LEVEL_NUM


def test_temporal_window_is_consistent(cfg):
    x = cfg.xarray
    assert x.history >= 1
    assert x.horizon >= 1
    assert x.step >= 1


# ------------------------------------------------------------------ model stages
def test_default_stage_exists(cfg):
    assert cfg.aurora_model.stage in cfg.model_stages


@pytest.mark.parametrize("required", [
    "encoder_depths", "decoder_depths", "encoder_num_heads",
    "decoder_num_heads", "embed_dim", "max_history_size",
])
def test_every_stage_has_required_keys(cfg, required):
    for name, stage in cfg.model_stages.items():
        assert required in stage, f"stage {name} missing {required}"


def test_stage_depth_and_head_list_lengths(cfg):
    for name, stage in cfg.model_stages.items():
        assert len(stage.encoder_depths) == 3, name
        assert len(stage.decoder_depths) == 3, name
        assert len(stage.encoder_num_heads) == 3, name
        assert len(stage.decoder_num_heads) == 3, name
        assert stage.embed_dim > 0, name


def test_stage_history_capacity_covers_config_history(cfg):
    # the model must be able to ingest at least `history` timesteps
    for name, stage in cfg.model_stages.items():
        assert stage.max_history_size >= cfg.xarray.history, name
