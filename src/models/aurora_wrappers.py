import xarray as xr
from aurora import Batch, Metadata, AuroraPretrained, AuroraSmallPretrained
import warnings

from src.models.flexible_model import FlexibleOceanModel


def build_flexible_model(xcfg, model_cfg) -> FlexibleOceanModel:
    """
    Build a FlexibleOceanModel from config.

    Works when either xcfg.var_2d_names or xcfg.var_3d_names is empty,
    unlike build_aurora_model which requires both.

    Args:
        xcfg:      XarrayConfig instance.
        model_cfg: FlexibleModelConfig instance (or any object with
                   hidden_channels and num_backbone_blocks attributes).
    """
    return FlexibleOceanModel(
        surf_vars=tuple(xcfg.var_2d_names),
        atmos_vars=tuple(xcfg.var_3d_names),
        static_vars=tuple(xcfg.static_names),
        history=int(xcfg.history),
        num_levels=int(getattr(xcfg, "level_num", 50)),
        hidden_channels=int(getattr(model_cfg, "hidden_channels", 256)),
        num_backbone_blocks=int(getattr(model_cfg, "num_backbone_blocks", 6)),
    )


def build_aurora_model(xcfg, model_cfg, use_small_model=False) -> AuroraPretrained:
    
    if use_small_model:
        warnings.warn("Using small Aurora model for testing")
        model = AuroraSmallPretrained(
            surf_vars = xcfg.var_2d_names,
            atmos_vars = xcfg.var_3d_names,
            static_vars = xcfg.static_names,
            bf16_mode=False, stabilise_level_agg=False, 
            max_history_size=model_cfg.max_history_size,
            )
    else:
        model = AuroraPretrained(
            surf_vars = xcfg.var_2d_names,
            atmos_vars = xcfg.var_3d_names,
            static_vars = xcfg.static_names,
            encoder_depths = model_cfg.encoder_depths,
            encoder_num_heads = model_cfg.encoder_num_heads,
            decoder_depths = model_cfg.decoder_depths,
            decoder_num_heads = model_cfg.decoder_num_heads,
            latent_levels = model_cfg.latent_levels,
            patch_size = model_cfg.patch_size,
            embed_dim = model_cfg.embed_dim,
            num_heads = model_cfg.num_heads,
            bf16_mode=model_cfg.bf_16_mode,
            stabilise_level_agg=False, 
            max_history_size=model_cfg.max_history_size,
            )
    return model