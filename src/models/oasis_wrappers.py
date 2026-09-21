"""Builders for the OASIS model, mirroring `aurora_wrappers.build_aurora_model`.

OASIS is the in-repo ocean model (see `src/models/oasis/`). It accepts the same Hydra config keys
as the Aurora path, and additionally a `static3d_names` list for 3D static variables.
"""
import warnings
from typing import Optional, Sequence

from src.models.oasis import OASIS, OASISPretrained, OASISSmallPretrained  # noqa: F401


def _as_tuple(x) -> tuple:
    """Accept a plain sequence, an OmegaConf list, `None`, or a single string."""
    if x is None:
        return ()
    if isinstance(x, str):
        return (x,)
    return tuple(x)


def build_oasis_model(xcfg, model_cfg, use_small_model=False,
                      residual_prediction: bool = False,
                      levels: Optional[Sequence[float]] = None,
                      per_level_gain: bool = False,
                      level_condition: bool = False,
                      separate_perceiver=(),
                      modulation_head: bool = False,
                      positive_surf_vars=(),
                      positive_atmos_vars=(),
                      clamp_at_first_step: bool = False,
                      use_lora: bool = False,
                      lora_steps: int = 40,
                      lora_mode: str = "single") -> OASIS:
    """Construct an OASIS model from the xarray config and a model-stage config.

    Args:
        xcfg: The `cfg.xarray` config (variable names, static names, ...).
        model_cfg: The `cfg.model_stages[stage]` config (depths, heads, embed_dim, ...).
        use_small_model (bool): Build the small debug configuration.
        residual_prediction (bool): Predict the change from the last input frame,
            `prediction = x_t + decoder_output`, instead of the next state itself.
            See `OASIS._post_decoder_hook`. At initialisation this makes the model
            a persistence forecast rather than a climatological-mean one.
        levels (sequence of float, optional): The depth levels the model will see, in the
            batch's order. Required by `per_level_gain` and `level_condition`, which
            index their parameters by depth VALUE. Pass the dataset's own `levels` so
            they can never drift from the data.

    The remaining arguments are architecture levers that exist in `src/models/oasis/`
    but were previously unreachable from the config. They all default to off, so the
    model built with no extra arguments is byte-identical to the previous one.

    Args:
        per_level_gain (bool): Give every (3D variable, level) pair its own learnable
            output gain. The atmospheric decoder heads are shared across depth, so
            without this a level gets its own output bias but not its own output SCALE
            -- while the daily tendency in z units spans ~46x across depth. Costs
            `len(levels)` parameters per variable and is initialised to 1, so it is
            exactly equivalent to the model without it and warm-starts cleanly from a
            checkpoint that lacks it.
        level_condition (bool): Give every depth level its OWN patch embedding and
            output head. Expensive: multiplies the head parameters by `len(levels)`
            (~20.5M per 3D variable at patch 40 / embed 256, against 0.131B for the
            whole S model) and runs a Python loop over levels. `per_level_gain` is the
            cheap version of the same idea; prefer it unless it is demonstrably not
            enough.
        separate_perceiver (sequence of str): 3D variables to decode through a SECOND,
            independent level-decoder Perceiver. This is the built-in lever for
            variables whose vertical behaviour differs from the rest (e.g. splitting
            the tracers `thetao`/`so` from the momentum variables `uo`/`vo`). Only 3D
            variables are eligible.
        modulation_head (bool): Add a second head per variable ("modulation head").
        positive_surf_vars / positive_atmos_vars (sequence of str): Variables that are
            physically non-negative (e.g. `siconc`, `sithick`) and should be clamped.
        clamp_at_first_step (bool): Also clamp at the first roll-out step.
        use_lora / lora_steps / lora_mode: LoRA adaptation in the backbone, per
            roll-out step.
    """
    surf_vars = tuple(xcfg.var_2d_names)
    atmos_vars = tuple(xcfg.var_3d_names)
    static_vars = tuple(xcfg.static_names)
    # Optional 3D static variables (e.g. a 3D ocean mask). Absent in the default config.
    static3d_vars = tuple(getattr(xcfg, "static3d_names", ()) or ())

    separate_perceiver = _as_tuple(separate_perceiver)
    positive_surf_vars = _as_tuple(positive_surf_vars)
    positive_atmos_vars = _as_tuple(positive_atmos_vars)

    # `separate_perceiver` only exists on the 3D path, so a 2D name there would be
    # silently ignored -- exactly the kind of quiet no-op that costs a whole run.
    unknown = [v for v in separate_perceiver if v not in atmos_vars]
    if unknown:
        raise ValueError(
            f"separate_perceiver only applies to 3D variables; {unknown} are not in "
            f"var_3d_names={list(atmos_vars)}. (2D variables have no level decoder.)"
        )

    if (per_level_gain or level_condition) and not levels:
        raise ValueError(
            "per_level_gain and level_condition index their parameters by depth value, "
            "so build_oasis_model needs `levels=` (pass the dataset's own `levels`)."
        )
    level_tuple = tuple(float(l) for l in levels) if levels else None
    gain_levels = level_tuple if per_level_gain else None
    level_condition_arg = level_tuple if level_condition else None

    common = dict(
        surf_vars=surf_vars,
        atmos_vars=atmos_vars,
        static_vars=static_vars,
        static3d_vars=static3d_vars,
        gain_levels=gain_levels,
        level_condition=level_condition_arg,
        separate_perceiver=separate_perceiver,
        modulation_head=bool(modulation_head),
        positive_surf_vars=positive_surf_vars,
        positive_atmos_vars=positive_atmos_vars,
        clamp_at_first_step=bool(clamp_at_first_step),
        use_lora=bool(use_lora),
        lora_steps=int(lora_steps),
        lora_mode=lora_mode,
        stabilise_level_agg=False,
        max_history_size=model_cfg.max_history_size,
    )

    if use_small_model:
        warnings.warn("Using small OASIS model for testing")
        model = OASISSmallPretrained(bf16_mode=False, **common)
    else:
        model = OASISPretrained(
            encoder_depths=model_cfg.encoder_depths,
            encoder_num_heads=model_cfg.encoder_num_heads,
            decoder_depths=model_cfg.decoder_depths,
            decoder_num_heads=model_cfg.decoder_num_heads,
            latent_levels=model_cfg.latent_levels,
            patch_size=model_cfg.patch_size,
            embed_dim=model_cfg.embed_dim,
            num_heads=model_cfg.num_heads,
            bf16_mode=model_cfg.bf_16_mode,
            **common,
        )
    model.residual_prediction = bool(residual_prediction)
    return model


def describe_oasis_arch(model, **flags) -> str:
    """One-line summary of the architecture levers in force.

    Printed by every entry point that builds an OASIS model. The evaluation scripts
    have silently disagreed with training on `residual_prediction` and on the
    normalisation scheme before (see CLAUDE.md); a model that cannot say what it is
    cannot be compared against anything.
    """
    on = {k: v for k, v in flags.items() if v}
    n_gain = (
        sum(p.numel() for p in model.decoder.atmos_gain.values())
        if getattr(model.decoder, "atmos_gain", None) is not None
        else 0
    )
    if n_gain:
        on["per_level_gain_params"] = n_gain
    return "[arch] " + (", ".join(f"{k}={v}" for k, v in on.items()) or "all levers off (baseline)")
