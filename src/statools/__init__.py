"""Spatial-transcriptomics models as GPU kernels: no CUDA, no torch.

``statools.kernels`` holds the engines; the thirteen tool entry points that a
user or an agent calls live one level up. The version comes from the installed
metadata rather than a second literal, so ``pip show`` and
``statools.__version__`` cannot disagree.
"""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("statools")
except PackageNotFoundError:  # a checkout that was never installed
    __version__ = "0+unknown"

from statools._schema import Param, describe  # noqa: E402
from statools.errors import CODES, ToolError  # noqa: E402
from statools.seareg import Result as SearegResult  # noqa: E402
from statools.seareg import seareg  # noqa: E402
from statools.stacame import StacameResult, stacame  # noqa: E402
from statools.stagate import stagate  # noqa: E402
from statools.stalocator import stalocator  # noqa: E402

__all__ = ["CODES", "Param", "SearegResult", "StacameResult", "ToolError",
           "__version__", "describe", "seareg", "stacame", "stagate",
           "stalocator"]
