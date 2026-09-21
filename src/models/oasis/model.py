"""OASIS model.

Ported from Microsoft Aurora (MIT license, Copyright (c) Microsoft Corporation) and adapted for
OceanFM: renamed to OASIS, pretrained-checkpoint loading and the air-pollution/wave/high-res
presets removed, and the encoder/decoder generalised to accept 2D-only or 3D-only input and
2D-or-3D static variables. The backbone architecture is unchanged.
"""

import contextlib
import dataclasses
import warnings
from datetime import timedelta
from typing import Optional

import torch
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    apply_activation_checkpointing,
)

from .batch import Batch
from .decoder import Perceiver3DDecoder
from .encoder import Perceiver3DEncoder
from .lora import LoRAMode
from .swin3d import Swin3DTransformerBackbone

__all__ = [
    "OASIS",
    "OASISPretrained",
    "OASISSmallPretrained",
]


class OASIS(torch.nn.Module):
    """The OASIS model.

    Defaults to the 1.3 B parameter configuration. Backbone identical to Aurora; trained from
    random initialisation (no pretrained checkpoint loading).
    """

    def __init__(
        self,
        *,
        surf_vars: tuple[str, ...] = ("2t", "10u", "10v", "msl"),
        static_vars: tuple[str, ...] = ("lsm", "z", "slt"),
        atmos_vars: tuple[str, ...] = ("z", "u", "v", "t", "q"),
        static3d_vars: tuple[str, ...] = (),
        window_size: tuple[int, int, int] = (2, 6, 12),
        encoder_depths: tuple[int, ...] = (6, 10, 8),
        encoder_num_heads: tuple[int, ...] = (8, 16, 32),
        decoder_depths: tuple[int, ...] = (8, 10, 6),
        decoder_num_heads: tuple[int, ...] = (32, 16, 8),
        latent_levels: int = 4,
        patch_size: int = 4,
        embed_dim: int = 512,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        drop_path: float = 0.0,
        drop_rate: float = 0.0,
        enc_depth: int = 1,
        dec_depth: int = 1,
        dec_mlp_ratio: float = 2.0,
        perceiver_ln_eps: float = 1e-5,
        max_history_size: int = 2,
        timestep: timedelta = timedelta(hours=6),
        stabilise_level_agg: bool = False,
        use_lora: bool = False,
        lora_steps: int = 40,
        lora_mode: LoRAMode = "single",
        surf_stats: Optional[dict[str, tuple[float, float]]] = None,
        bf16_mode: bool = False,
        level_condition: Optional[tuple[int | float, ...]] = None,
        dynamic_vars: bool = False,
        atmos_static_vars: bool = False,
        separate_perceiver: tuple[str, ...] = (),
        modulation_head: bool = False,
        gain_levels: Optional[tuple[int | float, ...]] = None,
        positive_surf_vars: tuple[str, ...] = (),
        positive_atmos_vars: tuple[str, ...] = (),
        clamp_at_first_step: bool = False,
        simulate_indexing_bug: bool = False,
    ) -> None:
        """Construct an instance of the model.

        Args:
            surf_vars (tuple[str, ...], optional): All surface-level (2D) variables supported by the
                model. May be empty for 3D-only models.
            static_vars (tuple[str, ...], optional): All 2D static variables supported by the model.
            atmos_vars (tuple[str, ...], optional): All atmospheric (3D) variables supported by the
                model. May be empty for 2D-only models.
            static3d_vars (tuple[str, ...], optional): Static variables that carry a level dimension
                (3D statics). These are routed through the atmospheric path. Defaults to none.
            window_size (tuple[int, int, int], optional): Vertical height, height, and width of the
                window of the underlying Swin transformer.
            encoder_depths (tuple[int, ...], optional): Number of blocks in each encoder layer.
            encoder_num_heads (tuple[int, ...], optional): Number of attention heads in each encoder
                layer.
            decoder_depths (tuple[int, ...], optional): Number of blocks in each decoder layer.
            decoder_num_heads (tuple[int, ...], optional): Number of attention heads in each decoder
                layer.
            latent_levels (int, optional): Number of latent pressure levels.
            patch_size (int, optional): Patch size.
            embed_dim (int, optional): Patch embedding dimension.
            num_heads (int, optional): Number of attention heads in the aggregation and
                deaggregation blocks.
            mlp_ratio (float, optional): Hidden dim. to embedding dim. ratio for MLPs.
            drop_rate (float, optional): Drop-out rate.
            drop_path (float, optional): Drop-path rate.
            enc_depth (int, optional): Number of Perceiver blocks in the encoder.
            dec_depth (int, optional): Number of Perceiver blocks in the decoder.
            dec_mlp_ratio (float, optional): Hidden dim. to embedding dim. ratio for MLPs in the
                decoder.
            perceiver_ln_eps (float, optional): Epsilon in the perceiver layer norm. layers.
            max_history_size (int, optional): Maximum number of history steps.
            timestep (timedelta, optional): Timestep of the model. Defaults to 6 hours.
            stabilise_level_agg (bool, optional): Stabilise the level aggregation by inserting an
                additional layer normalisation. Defaults to `False`.
            use_lora (bool, optional): Use LoRA adaptation. Defaults to `False`.
            lora_steps (int, optional): Use different LoRA adaptation for the first so-many roll-out
                steps.
            lora_mode (str, optional): LoRA mode. Defaults to `"single"`.
            surf_stats (dict[str, tuple[float, float]], optional): For these surface-level
                variables, adjust the normalisation to the given (location, scale).
            bf16_mode (bool, optional): Convert the tokens to BF16, run the backbone in pure BF16,
                and run the decoder in FP16 AMP.
            level_condition (tuple[int | float, ...], optional): Make the patch embeddings dependent
                on pressure level.
            dynamic_vars (bool, optional): Use dynamically generated static variables, like time of
                day. Defaults to `False`.
            atmos_static_vars (bool, optional): Also concatenate the static variables to the
                atmospheric variables. Defaults to `False`.
            separate_perceiver (tuple[str, ...], optional): In the decoder, use a separate Perceiver
                for specific atmospheric variables.
            modulation_head (bool, optional): Enable an additional modulation head. Defaults to
                `False`.
            gain_levels (tuple[int | float, ...], optional): Give every (atmospheric variable,
                level) pair its own learnable output gain, for this set of levels. The
                atmospheric decoder heads are shared across levels, so without this a level
                can have its own output bias but not its own output scale. Initialised to 1,
                so the model is exactly equivalent to one without it. Defaults to `None`.
            positive_surf_vars (tuple[str, ...], optional): Mark these surface-level variables as
                positive and clamp them.
            positive_atmos_vars (tuple[str, ...], optional): Mark these atmospheric variables as
                positive and clamp them.
            clamp_at_first_step (bool, optional): Clamp the positive variables for the first
                roll-out step. Defaults to `False`.
            simulate_indexing_bug (bool, optional): Simulate an indexing bug present in the air
                pollution version of Aurora. Defaults to `False`.
        """
        super().__init__()
        self.surf_vars = surf_vars
        self.atmos_vars = atmos_vars
        self.patch_size = patch_size
        self.surf_stats = surf_stats or dict()
        self.max_history_size = max_history_size
        # Predict the change from the last input frame instead of the next state.
        # Off by default; set by src/models/oasis_wrappers.py from the config.
        self.residual_prediction = False
        self.timestep = timestep
        self.use_lora = use_lora
        self.positive_surf_vars = positive_surf_vars
        self.positive_atmos_vars = positive_atmos_vars
        self.clamp_at_first_step = clamp_at_first_step

        if self.surf_stats:
            warnings.warn(
                f"The normalisation statics for the following surface-level variables are manually "
                f"adjusted: {', '.join(sorted(self.surf_stats.keys()))}. "
                f"Please ensure that this is right!",
                stacklevel=2,
            )

        self.encoder = Perceiver3DEncoder(
            surf_vars=surf_vars,
            static_vars=static_vars,
            atmos_vars=atmos_vars,
            static3d_vars=static3d_vars,
            patch_size=patch_size,
            embed_dim=embed_dim,
            num_heads=num_heads,
            drop_rate=drop_rate,
            mlp_ratio=mlp_ratio,
            head_dim=embed_dim // num_heads,
            depth=enc_depth,
            latent_levels=latent_levels,
            max_history_size=max_history_size,
            perceiver_ln_eps=perceiver_ln_eps,
            stabilise_level_agg=stabilise_level_agg,
            level_condition=level_condition,
            dynamic_vars=dynamic_vars,
            atmos_static_vars=atmos_static_vars,
            simulate_indexing_bug=simulate_indexing_bug,
        )

        self.backbone = Swin3DTransformerBackbone(
            window_size=window_size,
            encoder_depths=encoder_depths,
            encoder_num_heads=encoder_num_heads,
            decoder_depths=decoder_depths,
            decoder_num_heads=decoder_num_heads,
            embed_dim=embed_dim,
            mlp_ratio=mlp_ratio,
            drop_path_rate=drop_path,
            drop_rate=drop_rate,
            use_lora=use_lora,
            lora_steps=lora_steps,
            lora_mode=lora_mode,
        )

        self.decoder = Perceiver3DDecoder(
            surf_vars=surf_vars,
            atmos_vars=atmos_vars,
            patch_size=patch_size,
            # Concatenation at the backbone end doubles the dim.
            embed_dim=embed_dim * 2,
            head_dim=embed_dim * 2 // num_heads,
            num_heads=num_heads,
            depth=dec_depth,
            # Because of the concatenation, high ratios are expensive.
            # We use a lower ratio here to keep the memory in check.
            mlp_ratio=dec_mlp_ratio,
            perceiver_ln_eps=perceiver_ln_eps,
            level_condition=level_condition,
            separate_perceiver=separate_perceiver,
            modulation_head=modulation_head,
            gain_levels=gain_levels,
        )

        self.bf16_mode = bf16_mode

        if self.bf16_mode:
            # We run the backbone in pure BF16.
            self.backbone.to(torch.bfloat16)

    def forward(self, batch: Batch) -> Batch:
        """Forward pass.

        Args:
            batch (:class:`Batch`): Batch to run the model on.

        Returns:
            :class:`Batch`: Prediction for the batch.
        """
        batch = self.batch_transform_hook(batch)

        # Get the first parameter. We'll derive the data type and device from this parameter.
        p = next(self.parameters())
        batch = batch.type(p.dtype)
        batch = batch.normalise(surf_stats=self.surf_stats)
        batch = batch.crop(patch_size=self.patch_size)
        batch = batch.to(p.device)

        H, W = batch.spatial_shape
        patch_res = (
            self.encoder.latent_levels,
            H // self.encoder.patch_size,
            W // self.encoder.patch_size,
        )

        # Derive the batch and history dimensions from whichever modality is present. OASIS supports
        # 2D-only (`atmos_vars` empty) and 3D-only (`surf_vars` empty) batches.
        present = batch.surf_vars or batch.atmos_vars
        if not present:
            raise ValueError("Batch has neither surface nor atmospheric variables.")
        B, T = next(iter(present.values())).shape[:2]

        # Insert batch and history dimension for static variables. Works for both 2D statics
        # (H, W) -> (B, T, H, W) and 3D statics (C, H, W) -> (B, T, C, H, W).
        batch = dataclasses.replace(
            batch,
            static_vars={
                k: v[None, None].repeat(B, T, *([1] * v.dim()))
                for k, v in batch.static_vars.items()
            },
        )

        # Apply some transformations before feeding `batch` to the encoder. We'll later want to
        # refer to the original batch too, so rename the variable.
        transformed_batch = batch

        # Clamp positive variables.
        if self.positive_surf_vars:
            transformed_batch = dataclasses.replace(
                transformed_batch,
                surf_vars={
                    k: v.clamp(min=0) if k in self.positive_surf_vars else v
                    for k, v in batch.surf_vars.items()
                },
            )
        if self.positive_atmos_vars:
            transformed_batch = dataclasses.replace(
                transformed_batch,
                atmos_vars={
                    k: v.clamp(min=0) if k in self.positive_atmos_vars else v
                    for k, v in batch.atmos_vars.items()
                },
            )

        transformed_batch = self._pre_encoder_hook(transformed_batch)

        # The encoder is always just run.
        x = self.encoder(
            transformed_batch,
            lead_time=self.timestep,
        )

        # In BF16 mode, the backbone is run in pure BF16.
        if self.bf16_mode:
            x = x.to(torch.bfloat16)
        x = self.backbone(
            x,
            lead_time=self.timestep,
            patch_res=patch_res,
            rollout_step=batch.metadata.rollout_step,
        )

        # In BF16 mode, the decoder is run in AMP PF16, and the output is converted back to FP32.
        # We run in PF16 as opposed to BF16 for improved relative precision.
        if self.bf16_mode:
            context = torch.autocast(device_type="cuda", dtype=torch.float16)
            x = x.to(torch.float16)
        else:
            context = contextlib.nullcontext()
        with context:
            pred = self.decoder(
                x,
                batch,
                lead_time=self.timestep,
                patch_res=patch_res,
            )
        if self.bf16_mode:
            pred = dataclasses.replace(
                pred,
                surf_vars={k: v.float() for k, v in pred.surf_vars.items()},
                static_vars={k: v.float() for k, v in pred.static_vars.items()},
                atmos_vars={k: v.float() for k, v in pred.atmos_vars.items()},
            )

        # Remove batch and history dimension from static variables.
        pred = dataclasses.replace(
            pred,
            static_vars={k: v[0, 0] for k, v in batch.static_vars.items()},
        )

        # Insert history dimension in prediction. The time should already be right.
        pred = dataclasses.replace(
            pred,
            surf_vars={k: v[:, None] for k, v in pred.surf_vars.items()},
            atmos_vars={k: v[:, None] for k, v in pred.atmos_vars.items()},
        )

        pred = self._post_decoder_hook(batch, pred)

        # Clamp positive variables.
        clamp_at_rollout_step = (
            pred.metadata.rollout_step >= 1
            if self.clamp_at_first_step
            else pred.metadata.rollout_step > 1
        )
        if self.positive_surf_vars and clamp_at_rollout_step:
            pred = dataclasses.replace(
                pred,
                surf_vars={
                    k: v.clamp(min=0) if k in self.positive_surf_vars else v
                    for k, v in pred.surf_vars.items()
                },
            )
        if self.positive_atmos_vars and clamp_at_rollout_step:
            pred = dataclasses.replace(
                pred,
                atmos_vars={
                    k: v.clamp(min=0) if k in self.positive_atmos_vars else v
                    for k, v in pred.atmos_vars.items()
                },
            )

        pred = pred.unnormalise(surf_stats=self.surf_stats)

        return pred

    def batch_transform_hook(self, batch: Batch) -> Batch:
        """Transform the batch right after receiving it and before normalisation.

        This function should be idempotent.
        """
        return batch

    def _pre_encoder_hook(self, batch: Batch) -> Batch:
        """Transform the batch before it goes through the encoder."""
        return batch

    def _post_decoder_hook(self, batch: Batch, pred: Batch) -> Batch:
        """Transform the prediction right after the decoder.

        When ``self.residual_prediction`` is set, the decoder output is treated as
        the CHANGE from the last input frame rather than the next state itself::

            prediction = x_t + decoder_output

        This costs nothing at inference and changes what the network has to learn:
        at initialisation the heads emit ~0, so the model starts out reproducing
        its input, i.e. exactly a persistence forecast. Without it the model must
        reconstruct the entire ocean state through the encoder bottleneck before it
        can express any forecast at all, and day-to-day change is only ~0.1-1% of
        the field.

        The addition is forced to FP32. With DeepSpeed bf16 params the batch and
        the prediction are both bf16, whose spacing near 1.0 is ~0.0078 -- larger
        than the residual itself at depth (~0.0012 in z units), which therefore
        rounds away to exactly zero while training still appears to proceed
        normally. Shallow residuals survive but pick up 18-24% quantisation error.

        ``batch`` is already cropped (``Batch.crop`` runs before the encoder), so
        its spatial dims match ``pred`` with no alignment needed, and it still
        holds the ORIGINAL inputs -- the positive-variable clamps were applied to
        a separate ``transformed_batch``.
        """
        if not getattr(self, "residual_prediction", False):
            return pred

        def _add(p: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            # b is (B, T, ...); take the last history frame -> (B, 1, ...).
            return p.float() + b[:, -1:].float()

        return dataclasses.replace(
            pred,
            surf_vars={
                k: _add(v, batch.surf_vars[k]) for k, v in pred.surf_vars.items()
            },
            atmos_vars={
                k: _add(v, batch.atmos_vars[k]) for k, v in pred.atmos_vars.items()
            },
        )

    def configure_activation_checkpointing(self):
        """Configure activation checkpointing.

        This is required in order to compute gradients without running out of memory.
        """
        # Checkpoint these modules:
        module_names = (
            "Perceiver3DEncoder",
            "Swin3DTransformerBackbone",
            "Basic3DEncoderLayer",
            "Basic3DDecoderLayer",
            "Perceiver3DDecoder",
            "LinearPatchReconstruction",
        )

        def check(x: torch.nn.Module) -> bool:
            name = x.__class__.__name__
            return name in module_names

        apply_activation_checkpointing(self, check_fn=check)


class OASISPretrained(OASIS):
    """Default OASIS configuration (the name mirrors Aurora's preset; trained from scratch)."""

    def __init__(
        self,
        *,
        use_lora: bool = False,
        **kw_args,
    ) -> None:
        super().__init__(
            use_lora=use_lora,
            **kw_args,
        )


class OASISSmallPretrained(OASIS):
    """Small OASIS configuration. Should only be used for debugging."""

    def __init__(
        self,
        *,
        encoder_depths: tuple[int, ...] = (2, 6, 2),
        encoder_num_heads: tuple[int, ...] = (4, 8, 16),
        decoder_depths: tuple[int, ...] = (2, 6, 2),
        decoder_num_heads: tuple[int, ...] = (16, 8, 4),
        embed_dim: int = 256,
        num_heads: int = 8,
        use_lora: bool = False,
        **kw_args,
    ) -> None:
        super().__init__(
            encoder_depths=encoder_depths,
            encoder_num_heads=encoder_num_heads,
            decoder_depths=decoder_depths,
            decoder_num_heads=decoder_num_heads,
            embed_dim=embed_dim,
            num_heads=num_heads,
            use_lora=use_lora,
            **kw_args,
        )
