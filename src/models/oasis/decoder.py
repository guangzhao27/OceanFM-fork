"""Copyright (c) Microsoft Corporation. Licensed under the MIT license."""

from datetime import timedelta
from typing import Optional

import torch
from einops import rearrange
from torch import nn

from .batch import Batch, Metadata
from .fourier import levels_expansion
from .levelcond import LevelConditioned
from .normalisation import level_to_str
from .perceiver import PerceiverResampler
from .util import (
    check_lat_lon_dtype,
    init_weights,
    unpatchify,
)

__all__ = ["Perceiver3DDecoder"]


class LinearPatchReconstruction(nn.Linear):
    """Linear layer for patch reconstruction."""


class Perceiver3DDecoder(nn.Module):
    """Multi-scale multi-source multi-variable decoder based on the Perceiver architecture."""

    def __init__(
        self,
        surf_vars: tuple[str, ...],
        atmos_vars: tuple[str, ...],
        patch_size: int = 4,
        embed_dim: int = 1024,
        depth: int = 1,
        head_dim: int = 64,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.0,
        perceiver_ln_eps: float = 1e-5,
        level_condition: Optional[tuple[int | float, ...]] = None,
        separate_perceiver: tuple[str, ...] = (),
        modulation_head: bool = False,
        gain_levels: Optional[tuple[int | float, ...]] = None,
    ) -> None:
        """Initialise.

        Args:
            surf_vars (tuple[str, ...]): All supported surface-level variables.
            atmos_vars (tuple[str, ...]): All supported atmospheric variables.
            patch_size (int, optional): Patch size. Defaults to `4`.
            embed_dim (int, optional): Embedding dim.. Defaults to `1024`.
            depth (int, optional): Number of Perceiver cross-attention and feed-forward blocks.
                Defaults to `1`.
            head_dim (int, optional): Dimension of the attention heads used in the aggregation
                blocks. Defaults to `64`.
            num_heads (int, optional): Number of attention heads used in the aggregation blocks.
                Defaults to `8`.
            mlp_ratio (float, optional): Ratio of MLP hidden dimension to embedding dimensionality.
                Defaults to `4.0`.
            drop_rate (float, optional): Drop-out rate for input patches. Defaults to `0.0`.
            perceiver_ln_eps (float, optional): Layer norm. epsilon for the Perceiver blocks.
                Defaults to `1e-5`.
            level_condition (tuple[int | float, ...], optional): Make the patch embeddings dependent
                on pressure level. If you want to enable this feature, provide a tuple of all
                possible pressure levels.
            separate_perceiver (tuple[str, ...], optional): In the decoder, use a separate Perceiver
                for specific atmospheric variables. This can be helpful at fine-tuning time to deal
                with variables that have a significantly different behaviour. If you want to enable
                this features, set this to the collection of variables that should be run on a
                separate Perceiver.
            modulation_head (bool, optional): Enable an additional head, the so-called modulation
                head, that can be used to predict the difference. Defaults to `False`.
            gain_levels (tuple[int | float, ...], optional): Enable a per-(variable, level)
                output gain, for the given set of levels. See the comment at the gain's
                construction. Defaults to `None`, i.e. no gain.
        """
        super().__init__()

        # If additional modulation heads are required, simulate them as different variables with
        # the suffix `_mod`.
        if modulation_head:
            surf_vars += tuple(f"{name}_mod" for name in surf_vars)
            atmos_vars += tuple(f"{name}_mod" for name in atmos_vars)
            separate_perceiver += tuple(f"{name}_mod" for name in separate_perceiver)

        self.patch_size = patch_size
        self.surf_vars = surf_vars
        self.atmos_vars = atmos_vars
        self.embed_dim = embed_dim
        self.level_condition = level_condition
        self.separate_perceiver = separate_perceiver
        self.modulation_head = modulation_head

        self.level_decoder = PerceiverResampler(
            latent_dim=embed_dim,
            context_dim=embed_dim,
            depth=depth,
            head_dim=head_dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            drop=drop_rate,
            residual_latent=True,
            ln_eps=perceiver_ln_eps,
        )
        if self.separate_perceiver:
            self.level_decoder_alternate = PerceiverResampler(
                latent_dim=embed_dim,
                context_dim=embed_dim,
                depth=depth,
                head_dim=head_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                drop=drop_rate,
                residual_latent=True,
                ln_eps=perceiver_ln_eps,
            )

        self.surf_heads = nn.ParameterDict(
            {name: LinearPatchReconstruction(embed_dim, patch_size**2) for name in surf_vars}
        )
        if not self.level_condition:
            self.atmos_heads = nn.ParameterDict(
                {name: LinearPatchReconstruction(embed_dim, patch_size**2) for name in atmos_vars}
            )
        else:
            self.atmos_heads = nn.ParameterDict(
                {
                    name: LevelConditioned(
                        lambda: LinearPatchReconstruction(embed_dim, patch_size**2),
                        levels=self.level_condition,
                        levels_dim=-2,
                    )
                    for name in atmos_vars
                }
            )

        # Per-(variable, level) output gain.
        #
        # The atmospheric heads are SHARED across depth levels: one
        # `Linear(embed_dim, patch**2)` per variable serves every level. The additive
        # level embedding lets a level have its own output BIAS, but nothing gives it
        # its own output SCALE. Under residual prediction the head emits a z-space
        # tendency, and the daily tendency divided by the per-depth sigma spans a
        # factor of ~46 between the surface and the abyss in this dataset, so a single
        # weight matrix has to cover that whole range at once.
        #
        # The gain is `len(levels)` scalars per variable -- against ~20.5M parameters
        # per variable for a genuinely per-level head (`level_condition`).
        #
        # It is initialised to 1, which makes this model EXACTLY equivalent to one
        # built without the gain. A checkpoint trained without it therefore warm-starts
        # into this model (`strict=False`) and continues from an identical function,
        # which is what makes the change testable against an existing run.
        self.gain_levels = tuple(gain_levels) if gain_levels else ()
        if self.gain_levels:
            self._gain_index = {level_to_str(l): i for i, l in enumerate(self.gain_levels)}
            self.atmos_gain = nn.ParameterDict(
                {name: nn.Parameter(torch.ones(len(self.gain_levels))) for name in atmos_vars}
            )
        else:
            self._gain_index = {}
            self.atmos_gain = None

        self.atmos_levels_embed = nn.Linear(embed_dim, embed_dim)

        self.apply(init_weights)

    def level_gain(
        self, name: str, atmos_levels: tuple[int | float, ...], dtype: torch.dtype
    ) -> torch.Tensor:
        """Per-level output gain for variable `name`, aligned to `atmos_levels`.

        Indexed by the level VALUE rather than by position, so a batch carrying a
        subset of the training levels still picks up the right gains.
        """
        g = self.atmos_gain[name]
        try:
            idx = [self._gain_index[level_to_str(level)] for level in atmos_levels]
        except KeyError as e:
            raise ValueError(
                f"The per-level gain was built for levels {self.gain_levels}, but the "
                f"batch contains level {e.args[0]}. The gain is indexed by depth value, "
                f"so the evaluated level set must be a subset of the trained one."
            ) from None
        return g[torch.as_tensor(idx, device=g.device)].to(dtype).view(1, 1, -1, 1)

    def deaggregate_levels(
        self,
        level_embed: torch.Tensor,
        x: torch.Tensor,
        level_decoder: nn.Module,
    ) -> torch.Tensor:
        """Deaggregate pressure level information.

        Args:
            level_embed (torch.Tensor): Level embedding of shape `(B, L, C, D)`.
            x (torch.Tensor): Aggregated input of shape `(B, L, C', D)`.
            level_decoder (nn.Module): Pressure level decoder.

        Returns:
            torch.Tensor: Deaggregate output of shape `(B, L, C, D)`.
        """
        B, L, C, D = level_embed.shape
        level_embed = level_embed.flatten(0, 1)  # (BxL, C, D)
        x = x.flatten(0, 1)  # (BxL, C', D)
        _msg = f"Batch size mismatch. Found {level_embed.size(0)} and {x.size(0)}."
        assert level_embed.size(0) == x.size(0), _msg
        assert len(level_embed.shape) == 3, f"Expected 3 dims, found {level_embed.dims()}."
        assert x.dim() == 3, f"Expected 3 dims, found {x.dim()}."

        x = level_decoder(level_embed, x)  # (BxL, C, D)
        x = x.reshape(B, L, C, D)
        return x

    def forward(
        self,
        x: torch.Tensor,
        batch: Batch,
        patch_res: tuple[int, int, int],
        lead_time: timedelta,
    ) -> Batch:
        """Forward pass.

        Args:
            x (torch.Tensor): Backbone output of shape `(B, L, D)`.
            batch (:class:`aurora.batch.Batch`): Batch to make predictions for.
            patch_res (tuple[int, int, int]): Patch resolution
            lead_time (timedelta): Lead time.

        Returns:
            :class:`aurora.batch.Batch`: Prediction for `batch`.
        """
        surf_vars = tuple(batch.surf_vars.keys())
        atmos_vars = tuple(batch.atmos_vars.keys())
        atmos_levels = batch.metadata.atmos_levels

        # If additional modulation heads are required, simulate them as different variables with
        # the suffix `_mod`.
        if self.modulation_head:
            surf_vars += tuple(f"{name}_mod" for name in surf_vars)
            atmos_vars += tuple(f"{name}_mod" for name in atmos_vars)

        # Compress the latent dimension from the U-net skip concatenation.
        B, L, D = x.shape

        # Extract the lat, lon and convert to float32.
        lat, lon = batch.metadata.lat, batch.metadata.lon
        check_lat_lon_dtype(lat, lon)
        lat, lon = lat.to(dtype=torch.float32), lon.to(dtype=torch.float32)
        H, W = lat.shape[0], lon.shape[-1]

        # Unwrap the latent level dimension.
        x = rearrange(
            x,
            "B (C H W) D -> B (H W) C D",
            C=patch_res[0],
            H=patch_res[1],
            W=patch_res[2],
        )

        # Decode surface vars. Run the head for every surface-level variable. Skipped entirely for
        # 3D-only batches (no surface variables).
        if surf_vars:
            x_surf = torch.stack(
                [self.surf_heads[name](x[..., :1, :]) for name in surf_vars], dim=-1
            )
            x_surf = x_surf.reshape(*x_surf.shape[:3], -1)  # (B, L, 1, V_S*p*p)
            surf_preds = unpatchify(x_surf, len(surf_vars), H, W, self.patch_size)
            surf_preds = surf_preds.squeeze(2)  # (B, V_S, H, W)
            surf_out = {v: surf_preds[:, i] for i, v in enumerate(surf_vars)}
        else:
            surf_out = {}

        # Decode the atmospheric vars. Skipped entirely for 2D-only batches (no atmospheric
        # variables); the placeholder atmospheric latents from the encoder are simply ignored.
        if atmos_vars:
            # Embed the atmospheric levels.
            atmos_levels_encode = levels_expansion(
                torch.tensor(atmos_levels, device=x.device), self.embed_dim
            ).to(dtype=x.dtype)
            levels_embed = self.atmos_levels_embed(atmos_levels_encode)  # (C_A, D)

            # De-aggregate the hidden levels into the physical levels.
            levels_embed = levels_embed.expand(B, x.size(1), -1, -1)
            x_atmos = self.deaggregate_levels(
                levels_embed,
                x[..., 1:, :],
                self.level_decoder,
            )  # (B, L, C_A, D)
            if self.separate_perceiver:
                x_atmos_alternate = self.deaggregate_levels(
                    levels_embed,
                    x[..., 1:, :],
                    self.level_decoder_alternate,
                )
            else:
                # `x_atmos_alternate` won't be used, but we define the variable anyway for type
                # stability.
                x_atmos_alternate = x_atmos

            # Per variable, determine whether the main or alternate Perceiver decoder should be used.
            head_inputs = [
                x_atmos if name not in self.separate_perceiver else x_atmos_alternate
                for name in atmos_vars
            ]
            if not self.level_condition:
                head_outs = [
                    self.atmos_heads[name](xi) for name, xi in zip(atmos_vars, head_inputs)
                ]
            else:
                head_outs = [
                    self.atmos_heads[name](xi, levels=atmos_levels)
                    for name, xi in zip(atmos_vars, head_inputs)
                ]
            if self.atmos_gain is not None:
                head_outs = [
                    out * self.level_gain(name, atmos_levels, out.dtype)
                    for name, out in zip(atmos_vars, head_outs)
                ]
            x_atmos = torch.stack(head_outs, dim=-1)
            x_atmos = x_atmos.reshape(*x_atmos.shape[:3], -1)  # (B, L, C_A, V_A*p*p)
            atmos_preds = unpatchify(x_atmos, len(atmos_vars), H, W, self.patch_size)
            atmos_out = {v: atmos_preds[:, i] for i, v in enumerate(atmos_vars)}
        else:
            atmos_out = {}

        return Batch(
            surf_out,
            batch.static_vars,
            atmos_out,
            Metadata(
                lat=lat,
                lon=lon,
                time=tuple(t + lead_time for t in batch.metadata.time),
                atmos_levels=atmos_levels,
                rollout_step=batch.metadata.rollout_step + 1,
            ),
        )
