"""Builders for the OASIS model, mirroring `aurora_wrappers.build_aurora_model`.

OASIS is the in-repo ocean model (see `src/models/oasis/`). It accepts the same Hydra config keys
as the Aurora path, and additionally a `static3d_names` list for 3D static variables.
"""
import warnings

from src.models.oasis import OASIS, OASISPretrained, OASISSmallPretrained  # noqa: F401


def build_oasis_model(xcfg, model_cfg, use_small_model=False,
                      residual_prediction: bool = False) -> OASIS:
    """Construct an OASIS model from the xarray config and a model-stage config.

    Args:
        xcfg: The `cfg.xarray` config (variable names, static names, ...).
        model_cfg: The `cfg.model_stages[stage]` config (depths, heads, embed_dim, ...).
        use_small_model (bool): Build the small debug configuration.
        residual_prediction (bool): Predict the change from the last input frame,
            `prediction = x_t + decoder_output`, instead of the next state itself.
            See `OASIS._post_decoder_hook`. At initialisation this makes the model
            a persistence forecast rather than a climatological-mean one.
    """
    surf_vars = tuple(xcfg.var_2d_names)
    atmos_vars = tuple(xcfg.var_3d_names)
    static_vars = tuple(xcfg.static_names)
    # Optional 3D static variables (e.g. a 3D ocean mask). Absent in the default config.
    static3d_vars = tuple(getattr(xcfg, "static3d_names", ()) or ())

    if use_small_model:
        warnings.warn("Using small OASIS model for testing")
        model = OASISSmallPretrained(
            surf_vars=surf_vars,
            atmos_vars=atmos_vars,
            static_vars=static_vars,
            static3d_vars=static3d_vars,
            bf16_mode=False,
            stabilise_level_agg=False,
            max_history_size=model_cfg.max_history_size,
        )
    else:
        model = OASISPretrained(
            surf_vars=surf_vars,
            atmos_vars=atmos_vars,
            static_vars=static_vars,
            static3d_vars=static3d_vars,
            encoder_depths=model_cfg.encoder_depths,
            encoder_num_heads=model_cfg.encoder_num_heads,
            decoder_depths=model_cfg.decoder_depths,
            decoder_num_heads=model_cfg.decoder_num_heads,
            latent_levels=model_cfg.latent_levels,
            patch_size=model_cfg.patch_size,
            embed_dim=model_cfg.embed_dim,
            num_heads=model_cfg.num_heads,
            bf16_mode=model_cfg.bf_16_mode,
            stabilise_level_agg=False,
            max_history_size=model_cfg.max_history_size,
        )
    model.residual_prediction = bool(residual_prediction)
    return model
