"""FlexibleOceanModel: convolutional ocean forecasting model supporting
2D-only, 3D-only, or mixed 2D+3D variable inputs.

Unlike Aurora, this model does not require both surface and atmospheric
variable sets.  3-D depth levels are folded into the channel dimension
so all spatial computation is 2-D, making either branch optional.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from aurora import Batch


class _ResBlock(nn.Module):
    """Two-layer residual block with GroupNorm and SiLU."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = max(1, channels // 32)
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class FlexibleOceanModel(nn.Module):
    """
    Convolutional ocean forecasting model.

    Accepts any combination of 2D surface variables, 3D volumetric variables,
    and static fields.  At least one of surf_vars or atmos_vars must be
    non-empty (enforced by XarrayConfig.__post_init__).

    Input packing:
      surf_vars   (B, T, H, W) × N_2d  →  (B, N_2d*T, H, W)   via channel concat
      atmos_vars  (B, T, L, H, W) × N_3d → (B, N_3d*T*L, H, W) via T,L flatten + concat
      static_vars (H, W) × N_s          →  (B, N_s, H, W)       via broadcast

    Each branch is projected to `hidden_channels` and the contributions are
    summed before the shared residual backbone.

    Output format matches Aurora's Batch convention:
      surf_vars[name]  : (B, 1, H, W)
      atmos_vars[name] : (B, 1, L, H, W)

    Args:
        surf_vars:           Tuple of 2D surface variable names (may be empty).
        atmos_vars:          Tuple of 3D volumetric variable names (may be empty).
        static_vars:         Tuple of static variable names.
        history:             Number of input time steps T.
        num_levels:          Depth levels L (only relevant when atmos_vars is non-empty).
        hidden_channels:     Feature channels in the backbone (must be divisible by 32).
        num_backbone_blocks: Number of residual blocks.
    """

    def __init__(
        self,
        surf_vars: Tuple[str, ...],
        atmos_vars: Tuple[str, ...],
        static_vars: Tuple[str, ...],
        history: int,
        num_levels: int,
        hidden_channels: int = 256,
        num_backbone_blocks: int = 6,
    ) -> None:
        super().__init__()

        if not surf_vars and not atmos_vars:
            raise ValueError("At least one of surf_vars or atmos_vars must be non-empty.")

        self.surf_vars   = surf_vars
        self.atmos_vars  = atmos_vars
        self.static_vars = static_vars
        self.history     = history
        self.num_levels  = num_levels if atmos_vars else 0

        c_surf   = len(surf_vars)  * history                               # N_2d  * T
        c_atmos  = len(atmos_vars) * history * num_levels if atmos_vars else 0  # N_3d * T * L
        c_static = len(static_vars)

        self.proj_surf   = nn.Conv2d(c_surf,   hidden_channels, 1) if surf_vars   else None
        self.proj_atmos  = nn.Conv2d(c_atmos,  hidden_channels, 1) if atmos_vars  else None
        self.proj_static = nn.Conv2d(c_static, hidden_channels, 1) if static_vars else None

        self.backbone = nn.Sequential(
            *[_ResBlock(hidden_channels) for _ in range(num_backbone_blocks)]
        )

        self.out_surf  = nn.Conv2d(hidden_channels, len(surf_vars),               1) if surf_vars  else None
        self.out_atmos = nn.Conv2d(hidden_channels, len(atmos_vars) * num_levels, 1) if atmos_vars else None

    # ------------------------------------------------------------------
    # Input packing
    # ------------------------------------------------------------------

    def _pack_surf(self, surf_vars: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Concat N_2d tensors of (B, T, H, W) along dim=1 → (B, N_2d*T, H, W)."""
        return torch.cat([surf_vars[k] for k in self.surf_vars], dim=1)

    def _pack_atmos(self, atmos_vars: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Flatten T,L and concat N_3d tensors → (B, N_3d*T*L, H, W)."""
        return torch.cat(
            [atmos_vars[k].flatten(1, 2) for k in self.atmos_vars], dim=1
        )

    def _pack_static(self, static_vars: Dict[str, torch.Tensor], B: int) -> torch.Tensor:
        """Broadcast (H, W) static fields to (B, N_s, H, W)."""
        return torch.cat(
            [static_vars[k].unsqueeze(0).unsqueeze(0).expand(B, 1, -1, -1)
             for k in self.static_vars],
            dim=1,
        )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, batch: Batch) -> Batch:
        if batch.surf_vars:
            B = next(iter(batch.surf_vars.values())).shape[0]
        else:
            B = next(iter(batch.atmos_vars.values())).shape[0]

        latent: Optional[torch.Tensor] = None

        if self.proj_surf and batch.surf_vars:
            latent = self.proj_surf(self._pack_surf(batch.surf_vars))

        if self.proj_atmos and batch.atmos_vars:
            contrib = self.proj_atmos(self._pack_atmos(batch.atmos_vars))
            latent = contrib if latent is None else latent + contrib

        if self.proj_static and batch.static_vars:
            contrib = self.proj_static(self._pack_static(batch.static_vars, B))
            latent = contrib if latent is None else latent + contrib

        latent = self.backbone(latent)

        # Decode surf: (B, N_2d, H, W)  →  N_2d × (B, 1, H, W)
        out_surf: Dict[str, torch.Tensor] = {}
        if self.out_surf:
            raw = self.out_surf(latent)
            for i, name in enumerate(self.surf_vars):
                out_surf[name] = raw[:, i:i + 1, :, :]  # (B, 1, H, W)

        # Decode atmos: (B, N_3d*L, H, W)  →  N_3d × (B, 1, L, H, W)
        out_atmos: Dict[str, torch.Tensor] = {}
        if self.out_atmos:
            raw = self.out_atmos(latent)
            L = self.num_levels
            for i, name in enumerate(self.atmos_vars):
                chunk = raw[:, i * L:(i + 1) * L, :, :]  # (B, L, H, W)
                out_atmos[name] = chunk.unsqueeze(1)       # (B, 1, L, H, W)

        return Batch(
            surf_vars=out_surf,
            atmos_vars=out_atmos,
            static_vars=batch.static_vars,
            metadata=batch.metadata,
        )
