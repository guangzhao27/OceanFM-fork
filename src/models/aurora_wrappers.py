import xarray as xr
import warnings
from src.models.oasis import OASIS, OASISPretrained, OASISSmallPretrained


def build_aurora_model(xcfg, model_cfg, use_small_model=False) -> OASIS:
    surf_inputs = tuple(getattr(xcfg, "input_var_2d_names", ()) or xcfg.var_2d_names)
    atmos_inputs = tuple(getattr(xcfg, "input_var_3d_names", ()) or xcfg.var_3d_names)
    static_inputs = tuple(xcfg.static_names)
    static3d_inputs = tuple(getattr(xcfg, "static3d_names", ()) or ())
    max_history_size = max(int(model_cfg.max_history_size), int(xcfg.history))
    
    if use_small_model:
        warnings.warn("Using small local OASIS model for testing")
        model = OASISSmallPretrained(
            surf_vars = surf_inputs,
            atmos_vars = atmos_inputs,
            static_vars = static_inputs,
            static3d_vars = static3d_inputs,
            bf16_mode=False, stabilise_level_agg=False, 
            max_history_size=max_history_size,
            )
    else:
        model = OASISPretrained(
            surf_vars = surf_inputs,
            atmos_vars = atmos_inputs,
            static_vars = static_inputs,
            static3d_vars = static3d_inputs,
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
            max_history_size=max_history_size,
            )

    print(
        "[build_aurora_model] Using local model class "
        f"{model.__class__.__module__}.{model.__class__.__name__}",
        flush=True,
    )
    return model