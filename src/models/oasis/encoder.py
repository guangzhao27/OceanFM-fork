"""Copyright (c) Microsoft Corporation. Licensed under the MIT license."""

from datetime import timedelta
from typing import Optional

import numpy as np
import torch
from einops import rearrange
from torch import nn

from .batch import Batch
from .fourier import (
    absolute_time_expansion,
    lead_time_expansion,
    levels_expansion,
    pos_expansion,
    scale_expansion,
)
from .levelcond import LevelConditioned
from .patchembed import LevelPatchEmbed
from .perceiver import MLP, PerceiverResampler
from .posencoding import pos_scale_enc
from .util import (
    check_lat_lon_dtype,
    init_weights,
)

__all__ = ["Perceiver3DEncoder"]


class Perceiver3DEncoder(nn.Module):
    """Multi-scale multi-source multi-variable encoder based on the Perceiver architecture."""

    def __init__(
        self,
        surf_vars: tuple[str, ...],
        static_vars: tuple[str, ...] | None,
        atmos_vars: tuple[str, ...],
        static3d_vars: tuple[str, ...] = (),
        patch_size: int = 4,
        latent_levels: int = 8,
        embed_dim: int = 1024,
        num_heads: int = 16,
        head_dim: int = 64,
        drop_rate: float = 0.1,
        depth: int = 2,
        mlp_ratio: float = 4.0,
        max_history_size: int = 2,
        perceiver_ln_eps: float = 1e-5,
        stabilise_level_agg: bool = False,
        level_condition: Optional[tuple[int | float, ...]] = None,
        dynamic_vars: bool = False,
        atmos_static_vars: bool = False,
        simulate_indexing_bug: bool = False,
    ) -> None:
        """Initialise.

        Args:
            surf_vars (tuple[str, ...]): All supported surface-level variables.
            static_vars (tuple[str, ...], optional): All supported static variables.
            atmos_vars (tuple[str, ...]): All supported atmospheric variables.
            patch_size (int, optional): Patch size. Defaults to `4`.
            latent_levels (int): Number of latent pressure levels. Defaults to `8`.
            embed_dim (int, optional): Embedding dim. used in the aggregation blocks. Defaults
                to `1024`.
            num_heads (int, optional): Number of attention heads used in aggregation blocks.
                Defaults to `16`.
            head_dim (int, optional): Dimension of attention heads used in aggregation blocks.
                Defaults to `64`.
            drop_rate (float, optional): Drop out rate for input patches. Defaults to `0.1`.
            depth (int, optional): Number of Perceiver cross-attention and feed-forward blocks.
                Defaults to `2`.
            mlp_ratio (float, optional): Ratio of hidden dimensionality to embedding dimensionality
                for MLPs. Defaults to `4.0`.
            max_history_size (int, optional): Maximum number of history steps to consider. Defaults
                to `2`.
            perceiver_ln_eps (float, optional): Epsilon value for layer normalisation in the
                Perceiver. Defaults to `1e-5`.
            stabilise_level_agg (bool, optional): Stabilise the level aggregation by inserting an
                additional layer normalisation. Defaults to `False`.
            level_condition (tuple[int | float, ...], optional): Make the patch embeddings dependent
                on pressure level. If you want to enable this feature, provide a tuple of all
                possible pressure levels.
            dynamic_vars (bool, optional): Use dynamically generated static variables, like time
                of day. Defaults to `False`.
            atmos_static_vars (bool, optional): Also concatenate the static variables to the
                atmospheric variables. Defaults to `False`.
            simulate_indexing_bug (bool, optional): Simulate an indexing bug that's present for the
                air pollution version of Aurora. This is necessary to obtain numerical equivalence
                to the original implementation. Defaults to `False`.
        """
        super().__init__()

        self.drop_rate = drop_rate
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.static3d_vars = tuple(static3d_vars)
        self.level_condition = level_condition
        self.dynamic_vars = dynamic_vars
        self.atmos_static_vars = atmos_static_vars
        self.simulate_indexing_bug = simulate_indexing_bug

        # These Aurora features are not implemented in the OASIS forward pass.
        assert not dynamic_vars, "OASIS does not support dynamic_vars."
        assert not atmos_static_vars, "OASIS does not support atmos_static_vars."
        assert not simulate_indexing_bug, "OASIS does not support simulate_indexing_bug."

        # We treat the 2D static variables as surface variables in the model. 3D static variables
        # (carrying a level dimension) are registered on the atmospheric patch embedding instead.
        if static_vars:
            surf_vars += static_vars
        if self.static3d_vars:
            atmos_vars += self.static3d_vars

        # Latent tokens
        assert latent_levels > 1, "At least two latent levels are required."
        self.latent_levels = latent_levels
        # One latent level will be used by the surface level.
        self.atmos_latents = nn.Parameter(torch.randn(latent_levels - 1, embed_dim))

        # Learned placeholder tokens, used to synthesise a modality that is entirely absent from
        # the batch (2D-only or 3D-only input). Zero-initialised to start as a neutral signal.
        self.absent_surf_token = nn.Parameter(torch.zeros(embed_dim))
        self.absent_atmos_token = nn.Parameter(torch.zeros(embed_dim))

        # Learnable embedding to encode the surface level.
        self.surf_level_encoding = nn.Parameter(torch.randn(embed_dim))
        self.surf_mlp = MLP(embed_dim, int(embed_dim * mlp_ratio), dropout=drop_rate)
        self.surf_norm = nn.LayerNorm(embed_dim)

        # Position, scale, and time embeddings
        self.pos_embed = nn.Linear(embed_dim, embed_dim)
        self.scale_embed = nn.Linear(embed_dim, embed_dim)
        self.lead_time_embed = nn.Linear(embed_dim, embed_dim)
        self.absolute_time_embed = nn.Linear(embed_dim, embed_dim)
        self.atmos_levels_embed = nn.Linear(embed_dim, embed_dim)

        # Patch embeddings. A modality with no variables (2D-only or 3D-only models) gets no patch
        # embedding; its latent plane is synthesised from a learned token in `forward`.
        assert max_history_size > 0, "At least one history step is required."
        self.surf_token_embeds = (
            LevelPatchEmbed(surf_vars, patch_size, embed_dim, max_history_size)
            if surf_vars
            else None
        )
        if not atmos_vars:
            self.atmos_token_embeds = None
        elif not self.level_condition:
            self.atmos_token_embeds = LevelPatchEmbed(
                atmos_vars, patch_size, embed_dim, max_history_size
            )
        else:
            self.atmos_token_embeds = LevelConditioned(
                lambda: LevelPatchEmbed(atmos_vars, patch_size, embed_dim, max_history_size),
                levels=self.level_condition,
                levels_dim=-5,
            )

        # Learnable pressure level aggregation:
        self.level_agg = PerceiverResampler(
            latent_dim=embed_dim,
            context_dim=embed_dim,
            depth=depth,
            head_dim=head_dim,
            num_heads=num_heads,
            drop=drop_rate,
            mlp_ratio=mlp_ratio,
            ln_eps=perceiver_ln_eps,
            ln_k_q=stabilise_level_agg,
        )

        # Drop patches after encoding.
        self.pos_drop = nn.Dropout(p=drop_rate)

        self.apply(init_weights)

        # Initialize the latents like in the Huggingface implementation of the Perceiver:
        #
        #   https://github.com/huggingface/transformers/blob/v4.36.1/src/transformers/models/perceiver/modeling_perceiver.py#L628
        #
        torch.nn.init.trunc_normal_(self.atmos_latents, std=0.02)
        torch.nn.init.trunc_normal_(self.surf_level_encoding, std=0.02)

    def aggregate_levels(self, x: torch.Tensor) -> torch.Tensor:
        """Aggregate pressure level information.

        Args:
            x (torch.Tensor): Tensor of shape `(B, C_A, L, D)` where `C_A` refers to the number
                of pressure levels.

        Returns:
            torch.Tensor: Tensor of shape `(B, C, L, D)` where `C` is the number of
                aggregated pressure levels.
        """
        B, _, L, _ = x.shape
        latents = self.atmos_latents.to(dtype=x.dtype)
        latents = latents.unsqueeze(1).expand(B, -1, L, -1)  # (C_A, D) to (B, C_A, L, D)

        x = torch.einsum("bcld->blcd", x)
        x = x.flatten(0, 1)  # (B * L, C_A, D)
        latents = torch.einsum("bcld->blcd", latents)
        latents = latents.flatten(0, 1)  # (B * L, C_A, D)

        x = self.level_agg(latents, x)  # (B * L, C, D)
        x = x.unflatten(dim=0, sizes=(B, L))  # (B, L, C, D)
        x = torch.einsum("blcd->bcld", x)  # (B, C, L, D)
        return x

    def forward(self, batch: Batch, lead_time: timedelta) -> torch.Tensor:
        """Peform encoding.

        Args:
            batch (:class:`.Batch`): Batch to encode.
            lead_time (timedelta): Lead time.

        Returns:
            torch.Tensor: Encoding of shape `(B, L, D)`.
        """
        atmos_levels = batch.metadata.atmos_levels

        # Statics are split by tensor rank: 2D statics (B, T, H, W) join the surface plane; 3D
        # statics (B, T, C, H, W) join the atmospheric levels. `model.forward` has already inserted
        # the (B, T) dimensions, so 2D statics are 4D and 3D statics are 5D here.
        static2d = {k: v for k, v in batch.static_vars.items() if v.dim() == 4}
        static3d = {k: v for k, v in batch.static_vars.items() if v.dim() == 5}

        lat, lon = batch.metadata.lat, batch.metadata.lon
        check_lat_lon_dtype(lat, lon)
        lat, lon = lat.to(dtype=torch.float32), lon.to(dtype=torch.float32)
        H, W = int(lat.shape[0]), int(lon.shape[-1])
        L_spatial = (H // self.patch_size) * (W // self.patch_size)

        # Reference tensor for batch size, history size, and device. OASIS supports 2D-only
        # (`atmos_vars` empty) and 3D-only (`surf_vars` empty) batches.
        if batch.surf_vars:
            ref = next(iter(batch.surf_vars.values()))
        elif batch.atmos_vars:
            ref = next(iter(batch.atmos_vars.values()))
        else:
            raise ValueError("OASIS requires at least one of surface or atmospheric variables.")
        B, T = int(ref.shape[0]), int(ref.shape[1])
        device = ref.device

        # ----- Surface token plane: (B, L_spatial, D) -----
        # The surface plane carries the surface variables plus any 2D static variables.
        surf_inputs = list(batch.surf_vars.values()) + list(static2d.values())
        surf_names = tuple(batch.surf_vars.keys()) + tuple(static2d.keys())
        if surf_inputs:
            x_surf = torch.stack(surf_inputs, dim=2)  # (B, T, V_S, H, W)
            x_surf = rearrange(x_surf, "b t v h w -> b v t h w")
            x_surf = self.surf_token_embeds(x_surf, surf_names)  # (B, L_spatial, D)
            dtype = x_surf.dtype  # Keep track of the dtype for mixed precision.
        else:
            # No surface inputs at all: synthesise a placeholder surface plane.
            dtype = self.surf_level_encoding.dtype
            x_surf = self.absent_surf_token.to(dtype=dtype, device=device)
            x_surf = x_surf[None, None, :].expand(B, L_spatial, -1)

        # Add surface level encoding and a Perceiver-like MLP (the surface level is not aggregated).
        x_surf = x_surf + self.surf_level_encoding[None, None, :].to(dtype=dtype)
        x_surf = x_surf + self.surf_norm(self.surf_mlp(x_surf))

        # ----- Atmospheric levels: (B, latent_levels - 1, L_spatial, D) -----
        # The atmospheric path carries the atmospheric variables plus any 3D static variables.
        atmos_inputs = list(batch.atmos_vars.values()) + list(static3d.values())
        atmos_names = tuple(batch.atmos_vars.keys()) + tuple(static3d.keys())
        if atmos_inputs:
            x_atmos = torch.stack(atmos_inputs, dim=2)  # (B, T, V_A, C, H, W)
            C = x_atmos.shape[3]
            if not self.level_condition:
                x_atmos = rearrange(x_atmos, "b t v c h w -> (b c) v t h w")
                x_atmos = self.atmos_token_embeds(x_atmos, atmos_names)
                x_atmos = rearrange(x_atmos, "(b c) l d -> b c l d", b=B, c=C)
            else:
                # In this case we need to keep the levels dimension separate.
                x_atmos = rearrange(x_atmos, "b t v c h w -> b c v t h w")
                x_atmos = self.atmos_token_embeds(x_atmos, atmos_names, levels=atmos_levels)

            # Add atmospheric pressure encoding of shape (C_A, D) and aggregate over levels.
            atmos_levels_tensor = torch.tensor(atmos_levels, device=x_atmos.device)
            atmos_levels_encode = levels_expansion(atmos_levels_tensor, self.embed_dim).to(
                dtype=dtype
            )
            atmos_levels_embed = self.atmos_levels_embed(atmos_levels_encode)[None, :, None, :]
            x_atmos = x_atmos + atmos_levels_embed  # (B, C_A, L, D)
            x_atmos = self.aggregate_levels(x_atmos)  # (B, latent_levels - 1, L, D)
        else:
            # No atmospheric inputs: synthesise placeholder aggregated levels.
            x_atmos = self.absent_atmos_token.to(dtype=dtype, device=device)
            x_atmos = x_atmos[None, None, None, :].expand(
                B, self.latent_levels - 1, L_spatial, -1
            )

        # Concatenate the surface level with the atmospheric levels: (B, latent_levels, L, D).
        x = torch.cat((x_surf.unsqueeze(1), x_atmos), dim=1)

        # Add position and scale embeddings to the 3D tensor.
        pos_encode, scale_encode = pos_scale_enc(
            self.embed_dim,
            lat,
            lon,
            self.patch_size,
            pos_expansion=pos_expansion,
            scale_expansion=scale_expansion,
        )
        # Encodings are (L, D).
        pos_encode = self.pos_embed(pos_encode[None, None, :].to(dtype=dtype))
        scale_encode = self.scale_embed(scale_encode[None, None, :].to(dtype=dtype))
        x = x + pos_encode + scale_encode

        # Flatten the tokens.
        x = x.reshape(B, -1, self.embed_dim)  # (B, C + 1, L, D) to (B, L', D)

        # Add lead time embedding.
        lead_hours = lead_time.total_seconds() / 3600
        lead_times = lead_hours * torch.ones(B, dtype=dtype, device=x.device)
        lead_time_encode = lead_time_expansion(lead_times, self.embed_dim).to(dtype=dtype)
        lead_time_emb = self.lead_time_embed(lead_time_encode)  # (B, D)
        x = x + lead_time_emb.unsqueeze(1)  # (B, L', D) + (B, 1, D)

        # Add absolute time embedding.
        absolute_times_list = [t.timestamp() / 3600 for t in batch.metadata.time]  # Times in hours
        absolute_times = torch.tensor(absolute_times_list, dtype=torch.float32, device=x.device)
        absolute_time_encode = absolute_time_expansion(absolute_times, self.embed_dim)
        absolute_time_embed = self.absolute_time_embed(absolute_time_encode.to(dtype=dtype))
        x = x + absolute_time_embed.unsqueeze(1)  # (B, L, D) + (B, 1, D)

        x = self.pos_drop(x)
        return x
