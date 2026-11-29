"""Spatial-transcriptomics models as GPU kernels: no CUDA, no torch.

``statools.kernels`` holds the engines; the fourteen tool entry points that a
user or an agent calls live one level up. The version comes from the installed
metadata rather than a second literal, so ``pip show`` and
``statools.__version__`` cannot disagree; an uninstalled checkout falls back to
the `pyproject.toml` that metadata is built from.
"""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("statools")
except PackageNotFoundError:  # a checkout that was never installed
    # Read the same fact the installed metadata is built from, so a checkout
    # renders the version its wheel will carry. Without this the skill's
    # plugin manifest came out as "0+unknown" in any interpreter that had not
    # installed the package, and a host loading that copy showed it.
    import tomllib
    from pathlib import Path

    _pj = Path(__file__).resolve().parents[2] / "pyproject.toml"
    try:
        __version__ = tomllib.loads(_pj.read_text())["project"]["version"]
    except (OSError, KeyError):
        __version__ = "0+unknown"

from statools._catalog import CATEGORIES, list_tools, search  # noqa: E402
from statools._schema import Param, describe  # noqa: E402
from statools.errors import CODES, ToolError  # noqa: E402
from statools.prep import filter_genes  # noqa: E402
from statools.seareg import Result as SearegResult  # noqa: E402
from statools.seareg import seareg  # noqa: E402
from statools.stacame import StacameResult, stacame  # noqa: E402
from statools.stadiffuser import StadiffuserResult, stadiffuser  # noqa: E402
from statools.stagate import stagate  # noqa: E402
from statools.stage import StageResult, stage  # noqa: E402
from statools.staligner import StalignerResult, staligner  # noqa: E402
from statools.stalocator import stalocator  # noqa: E402
from statools.stamapper import StamapperResult, stamapper  # noqa: E402
from statools.stamarker import StamarkerResult, stamarker  # noqa: E402
from statools.stamo import StamoResult, stamo  # noqa: E402
from statools.stascan import StascanResult, stascan  # noqa: E402
from statools.stavag import StavagResult, stavag  # noqa: E402
from statools.stavelo import StaveloResult, stavelo  # noqa: E402
from statools.stax import StaxResult, stax  # noqa: E402

__all__ = ["CATEGORIES", "CODES", "Param", "SearegResult", "filter_genes",
           "list_tools", "search", "StacameResult",
           "StadiffuserResult", "StageResult", "StalignerResult",
           "StamapperResult", "StamarkerResult", "StamoResult",
           "StascanResult", "StavagResult", "StaveloResult", "StaxResult",
           "ToolError", "__version__", "describe", "seareg", "stacame",
           "stadiffuser", "stagate", "stage", "staligner", "stalocator",
           "stamapper", "stamarker", "stamo", "stascan", "stavag", "stavelo",
           "stax"]
