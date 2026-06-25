from dataclasses import dataclass
from typing import Tuple, Optional, List

@dataclass
class XarrayConfig:
    var_2d_names: Tuple[str, ...] = ('tos', 'sos', 'zos', 'uas', 'vas', 'sithick', 'siconc',)
    var_3d_names: Tuple[str, ...] = ('thetao', 'so', 'uo', 'vo',)
    static_names: Tuple[str, ...] = ("sea_mask", )
    static3d_names: Tuple[str, ...] = ()  # 3D static vars (e.g. 3D ocean mask); OASIS-only, empty by default

    history: int = 2          # frames used as input
    horizon: int = 1          # predict steps
    step: int = 1             # stride between frames 
    select_levels: Optional[List[int]] = None  # depth level; None = all
    
    time_dim_candidates:  Tuple[str, ...] = ("time", "valid_time", "datetime", "step")
    lat_dim_candidates:   Tuple[str, ...] = ("lat", "latitude", "y")
    lon_dim_candidates:   Tuple[str, ...] = ("lon", "longitude", "x")
    level_dim_candidates: Tuple[str, ...] = ("level", "lev", "plev", "isobaricInhPa")
  
@dataclass  
class AuroraModelConfig:
    encoder_depths: Tuple[int, ...] = (6, 10, 8)
    encoder_num_heads: tuple[int, ...] = (8, 16, 32)
    decoder_depths: tuple[int, ...] = (8, 10, 6)
    decoder_num_heads: tuple[int, ...] = (32, 16, 8)
    latent_levels: int = 4
    patch_size: int = 4
    embed_dim: int = 512
    num_heads: int = 16
    bf_16_mode: bool = False
    stabilise_time_agg: bool = False
    