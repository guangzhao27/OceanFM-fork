"""OASIS: an in-repo ocean foundation model.

Ported and adapted from Microsoft Aurora (MIT license). The backbone architecture is identical to
Aurora; OASIS additionally accepts 2D-only or 3D-only input and 2D-or-3D static variables, and is
trained from random initialisation (no pretrained-checkpoint loading).
"""

from .batch import Batch, Metadata
from .model import OASIS, OASISPretrained, OASISSmallPretrained

__all__ = [
    "OASIS",
    "OASISPretrained",
    "OASISSmallPretrained",
    "Batch",
    "Metadata",
]
