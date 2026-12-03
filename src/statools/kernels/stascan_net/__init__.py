"""stascan_net: STASCAN's VGG16 classifier as a package, surface unchanged.

The notes and the stack's constants are in ``_notes``, the host-side weight
helpers in ``_weights``, and ``StascanNet`` itself in ``_net``. This file
re-exports every name the former ``kernels/stascan_net.py`` exposed.
"""

from statools.kernels.stascan_net._net import StascanNet
from statools.kernels.stascan_net._notes import (
    CHANNELS,
    CONV_INDEX,
    HIDDEN,
    KSZ,
    POOL_AFTER,
    POOL_CONV,
)
from statools.kernels.stascan_net._weights import (
    _np,
    flatten_perm,
    keras_conv_weights,
)

__all__ = [
    "CHANNELS",
    "CONV_INDEX",
    "HIDDEN",
    "KSZ",
    "POOL_AFTER",
    "POOL_CONV",
    "StascanNet",
    "_np",
    "flatten_perm",
    "keras_conv_weights",
]
