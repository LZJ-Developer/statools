#!/usr/bin/env python
"""
# Author: Shang Li
# File Name: __init__.py
# Description:
"""

__author__ = "Shang Li"
__email__ = "lishang@amss.ac.cn"

from .STAVelo import STAVelo
from .Train_STAVelo import train_STAVelo
from .utils import *

# scVelo is an optional runtime dependency: only the preprocessing wrappers
# (velocity.py) and the temporal-model helpers (temporal.py) need it.  The
# graph-attention model and its training loop do not, so a missing scVelo must
# not make the whole package unimportable.
try:
    from .velocity import *
except ImportError as _exc:  # pragma: no cover - depends on the environment
    if "scvelo" not in str(_exc):
        raise
    import warnings as _warnings
    _warnings.warn(
        "scvelo is not installed; STAVelo.velocity wrappers are unavailable",
        RuntimeWarning,
        stacklevel=1,
    )

try:
    from .temporal import *
except ImportError as _exc:  # pragma: no cover - depends on the environment
    if "scvelo" not in str(_exc):
        raise
    import warnings as _warnings
    _warnings.warn(
        "scvelo is not installed; STAVelo.temporal helpers are unavailable",
        RuntimeWarning,
        stacklevel=1,
    )