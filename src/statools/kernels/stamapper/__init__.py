"""stamapper's ``CGGCNet`` kernels: the embedding layer, the shared
relational hidden block and the 12-head GAT classifier.

The design notes are in ``_notes``, the WGSL text in
``_shaders_a``/``_shaders_b`` (named once in ``_shaders``), and the
dispatch helpers in ``_dispatch``. This file re-exports the surface the
former single-module ``kernels/stamapper.py`` had.
"""
from statools.kernels.stamapper._cggc import CGGC
from statools.kernels.stamapper._dispatch import (
    STRIDE_SLOT,
    _adam_step,
    _edge_index,
    _edge_sets,
    _ln,
    _lnb,
    _rsum,
    _split_part,
    _split_reduce,
    _xavier_uniform,
    attach,
)
from statools.kernels.stamapper._embed import EmbedLayer
from statools.kernels.stamapper._gat import GATHead
from statools.kernels.stamapper._hidden import HiddenBlock
from statools.kernels.stamapper._notes import HDR, HIDDEN_RELS, HIDDEN_TAGS, NTYPE
from statools.kernels.stamapper._shaders import (
    SHADERS,
    SM_ATT,
    SM_AXPYR,
    SM_CSUM,
    SM_DABS,
    SM_DATT,
    SM_DEN,
    SM_DES,
    SM_DM,
    SM_DOT,
    SM_DOTB,
    SM_DU,
    SM_DXFS,
    SM_EX,
    SM_LKY,
    SM_LKYB,
    SM_LN,
    SM_LN_V,
    SM_LNB,
    SM_LNB_V,
    SM_LSCE,
    SM_MSG,
    SM_MX,
    SM_RSUM,
    SM_RSUM_V,
    SM_SCORE,
    SM_SUMD,
)

__all__ = [
    "CGGC",
    "HDR",
    "HIDDEN_RELS",
    "HIDDEN_TAGS",
    "NTYPE",
    "SHADERS",
    "SM_ATT",
    "SM_AXPYR",
    "SM_CSUM",
    "SM_DABS",
    "SM_DATT",
    "SM_DEN",
    "SM_DES",
    "SM_DM",
    "SM_DOT",
    "SM_DOTB",
    "SM_DU",
    "SM_DXFS",
    "SM_EX",
    "SM_LKY",
    "SM_LKYB",
    "SM_LN",
    "SM_LNB",
    "SM_LNB_V",
    "SM_LN_V",
    "SM_LSCE",
    "SM_MSG",
    "SM_MX",
    "SM_RSUM",
    "SM_RSUM_V",
    "SM_SCORE",
    "SM_SUMD",
    "STRIDE_SLOT",
    "EmbedLayer",
    "GATHead",
    "HiddenBlock",
    "_adam_step",
    "_edge_index",
    "_edge_sets",
    "_ln",
    "_lnb",
    "_rsum",
    "_split_part",
    "_split_reduce",
    "_xavier_uniform",
    "attach",
]
