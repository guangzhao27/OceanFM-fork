import xarray as xr
from aurora import Batch, Metadata , AuroraPretrained, AuroraSmallPretrained
import warnings

def build_aurora_model(cfg, use_small_model=False) -> AuroraPretrained:
    
    if use_small_model:
        warnings.warn("Using small Aurora model for testing")
        model = AuroraSmallPretrained(
            surf_vars = cfg.var_2d_names,
            atmos_vars = cfg.var_3d_names,
            static_vars = cfg.static_names,
            bf16_mode=True, stabilise_level_agg=False
            )
    else:
        model = AuroraPretrained(
            surf_vars = cfg.var_2d_names,
            atmos_vars = cfg.var_3d_names,
            static_vars = cfg.static_names,
            encoder_depths = cfg.model.encoder_depths,
            encoder_num_heads = cfg.model.encoder_num_heads,
            decoder_depths = cfg.model.decoder_depths,
            decoder_num_heads = cfg.model.decoder_num_heads,
            latent_levels = cfg.model.latent_levels,
            patch_size = cfg.model.patch_size,
            embed_dim = cfg.model.embed_dim,
            num_heads = cfg.model.num_heads,
            bf16_mode=cfg.model.bf16_mode,
            stabilise_time_agg=cfg.model.stabilise_time_agg,
            )
    return model