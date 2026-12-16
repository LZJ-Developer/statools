"""Spatial-transcriptomics models as GPU kernels: no CUDA, no torch.

``statools.kernels`` holds the engines; the fourteen tool entry points that a
user or an agent calls live one level up. The version comes from the installed
metadata rather than a second literal, so ``pip show`` and
``statools.__version__`` cannot disagree; an uninstalled checkout falls back to
the `pyproject.toml` that metadata is built from.
"""
from statools._capabilities import CAPABILITIES, answerable
from statools._catalog import CATEGORIES, list_tools, search
from statools._scene import Affine, Aggregate, Frame, Points, Scene, Table
from statools._schema import Param, describe
from statools._version import __version__
from statools.errors import CODES, ToolError
from statools.prep import filter_genes
from statools.seareg import SearegResult, seareg
from statools.stacame import StacameResult, stacame
from statools.stadiffuser import StadiffuserResult, stadiffuser
from statools.stagate import StagateResult, stagate
from statools.stage import StageResult, stage
from statools.staligner import StalignerResult, staligner
from statools.stalocator import StalocatorResult, stalocator
from statools.stamapper import StamapperResult, stamapper
from statools.stamarker import StamarkerResult, stamarker
from statools.stamo import StamoResult, stamo
from statools.stascan import StascanResult, stascan
from statools.stavag import StavagResult, stavag
from statools.stavelo import StaveloResult, stavelo
from statools.stax import StaxResult, stax
from statools.verbs import align, domain, dynamics, link

__all__ = [
           "CAPABILITIES",
           "CATEGORIES",
           "CODES",
           "Affine",
           "Aggregate",
           "Frame",
           "Param",
           "Points",
           "Scene",
           "SearegResult",
           "StacameResult",
           "StadiffuserResult",
           "StagateResult",
           "StageResult",
           "StalignerResult",
           "StalocatorResult",
           "StamapperResult",
           "StamarkerResult",
           "StamoResult",
           "StascanResult",
           "StavagResult",
           "StaveloResult",
           "StaxResult",
           "Table",
           "ToolError",
           "__version__",
           "align",
           "answerable",
           "describe",
           "domain",
           "dynamics",
           "filter_genes",
           "link",
           "list_tools",
           "search",
           "seareg",
           "stacame",
           "stadiffuser",
           "stagate",
           "stage",
           "staligner",
           "stalocator",
           "stamapper",
           "stamarker",
           "stamo",
           "stascan",
           "stavag",
           "stavelo",
           "stax",
]
