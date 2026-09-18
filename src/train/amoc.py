"""AMOC (Atlantic Meridional Overturning Circulation) diagnostics.

Turns a predicted meridional velocity field into the overturning streamfunction
so the thing we actually care about scientifically can be validated directly,
rather than inferred from a pointwise velocity RMSE.

Why this is worth its own metric: AMOC is a *double integral* of `vo`
(zonal integral across the basin, then a vertical integral). Pointwise MSE lets
spatially-random velocity errors cancel in that integral, while a small
*coherent* basin-scale bias — which costs almost nothing in pointwise MSE —
shifts the whole overturning. The two can move in opposite directions.

Conventions this module assumes (they are the loader's, not GLORYS'):
  * `lat` DESCENDING (Aurora convention; Era5GlorysZarrDataset flips it)
  * `lon` in [0, 360)  (the loader rolls the native [-180, 180) axis)
so the Atlantic sector is lon >= 280 OR lon <= 20, not -80..20.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

# Single source of truth for dz. Layer thickness sets BOTH this module's depth
# integral and the loss's depth weighting, so the two must never be able to
# drift apart — hence the import rather than a local copy.
from src.train.loss import layer_thickness

EARTH_RADIUS_M = 6.371e6
SV = 1.0e6  # 1 Sverdrup = 1e6 m^3/s


def atlantic_mask(lon: torch.Tensor) -> torch.Tensor:
    """Boolean lon mask for the Atlantic sector on a [0, 360) axis.

    Crude sector box (280°E..360°E and 0°E..20°E). Good enough for a relative
    pred-vs-truth diagnostic — both sides get the identical mask, so a basin
    edge that is slightly wrong cancels. It is NOT a true basin mask: it also
    catches the Mediterranean and, south of ~-35, would leak into the Southern
    Ocean, which is why callers restrict the latitude range.
    """
    return (lon >= 280.0) | (lon <= 20.0)


def overturning_streamfunction(
    vo: torch.Tensor,
    lat: torch.Tensor,
    lon: torch.Tensor,
    levels,
    lat_min: float = -34.0,
    lat_max: float = 70.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Atlantic overturning streamfunction.

        psi(y, z) = (1/1e6) * INT_0^z INT_x  v  dx dz'      [Sv]

    Integrated downward from the surface, so psi(surface)=0, a northward upper
    limb makes psi positive, and the southward NADW return flow brings it back
    toward zero at depth — the usual red-over-blue section.

    Args:
        vo: meridional velocity `(L, H, W)` in m/s. Non-finite entries (land, or
            NaN-masked targets) are treated as zero transport.
        lat: `(H,)` descending latitudes in degrees.
        lon: `(W,)` longitudes in [0, 360).
        levels: depth of each level in m, length L.

    Returns:
        (psi, lat_sel) where psi is `(L, H_sel)` in Sv and lat_sel is `(H_sel,)`.
    """
    device, dtype = vo.device, torch.float32
    vo = vo.to(dtype)
    lat = lat.to(device=device, dtype=dtype)
    lon = lon.to(device=device, dtype=dtype)

    lat_sel = (lat >= lat_min) & (lat <= lat_max)
    lon_sel = atlantic_mask(lon)

    v = vo[:, lat_sel, :][:, :, lon_sel]
    v = torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)

    # Cell width: regular lat-lon grid, so dx = R cos(phi) dlambda.
    dlon = torch.deg2rad(torch.abs(lon[1] - lon[0]))
    dx = EARTH_RADIUS_M * torch.cos(torch.deg2rad(lat[lat_sel])).clamp_min(0) * dlon

    dz = layer_thickness(levels, device, dtype)

    zonal = v.sum(dim=-1) * dx.view(1, -1)     # (L, H_sel)  m^2/s
    transport = zonal * dz.view(-1, 1)          # (L, H_sel)  m^3/s
    psi = torch.cumsum(transport, dim=0) / SV   # (L, H_sel)  Sv
    return psi, lat[lat_sel]


def amoc_index(
    psi: torch.Tensor,
    lat_sel: torch.Tensor,
    target_lat: float = 26.5,
) -> torch.Tensor:
    """Max-over-depth of psi at `target_lat` — the RAPID-array convention.

    26.5°N is where the RAPID/MOCHA array measures, so this is the number the
    literature quotes (observed ~17 Sv).
    """
    i = int(torch.argmin(torch.abs(lat_sel - target_lat)).item())
    return psi[:, i].max()


@torch.no_grad()
def amoc_from_batch(
    batch,
    var: str = "vo",
    lat_min: float = -34.0,
    lat_max: float = 70.0,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Convenience wrapper: (psi, lat_sel, index) for batch element 0, time 0.

    Returns None if the batch carries no meridional velocity.
    """
    if var not in batch.atmos_vars:
        return None
    vo = batch.atmos_vars[var][0, 0]  # (L, H, W)
    lat = batch.metadata.lat
    lon = batch.metadata.lon
    n_lat = vo.shape[-2]
    if lat.numel() != n_lat:       # model crops the last lat row at patch 40
        lat = lat[:n_lat]
    psi, lat_sel = overturning_streamfunction(
        vo, lat, lon, batch.metadata.atmos_levels, lat_min=lat_min, lat_max=lat_max
    )
    return psi, lat_sel, amoc_index(psi, lat_sel)
