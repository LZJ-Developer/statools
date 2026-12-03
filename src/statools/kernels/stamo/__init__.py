"""STAMO's training step and host half, split by responsibility.

``_notes`` holds the module docstring and the schedule's constants; the WGSL
sources are in ``_shaders_a``/``_shaders_b`` behind one ``_shaders.SHADERS``
table; ``_step`` joins the construction, forward and backward halves; and the
host side is ``_graph_host`` (the guidance graph), ``_anchors`` (stage-2
pairing and the tutorial-shaped step), ``_data`` (the minibatch collate) and
``_fit`` (the epoch loop and the trainer). This file re-exports the surface
the former ``kernels/stamo.py`` had.
"""
from statools.kernels.core import Graph
from statools.kernels.stamo._anchors import anchor_pairs, tutorial_step
from statools.kernels.stamo._data import AnnDataset, GraphDataset, step_noise
from statools.kernels.stamo._fit import (
    History,
    Trainer,
    anneal_at,
    fit,
    resolve_hyperparams,
)
from statools.kernels.stamo._graph_host import (
    Guidance,
    _get_indexer,
    _interval_dist,
    _sort_intervals,
    _spatial_edges,
    attach,
    dist_power_decay,
    edge_triplets,
    normalize_edges,
    rna_anchored_guidance_graph,
    vertex_degrees,
    window_edges,
)
from statools.kernels.stamo._notes import (
    ALIGN_BURNIN_PRG,
    EPS,
    GRAPH_BATCHES,
    MAX_EPOCHS_PRG,
    PATIENCE_PRG,
    REDUCE_LR_PATIENCE_PRG,
)
from statools.kernels.stamo._shaders import SHADERS
from statools.kernels.stamo._shaders_a import AFF, LKY, LKYG, NB, SP, SPG
from statools.kernels.stamo._shaders_b import COSY, DSCL, EDGE, GATH, KLG, REP, RMS, RWS
from statools.kernels.stamo._step import Step

__all__ = [
    "AFF",
    "ALIGN_BURNIN_PRG",
    "COSY",
    "DSCL",
    "EDGE",
    "EPS",
    "GATH",
    "GRAPH_BATCHES",
    "KLG",
    "LKY",
    "LKYG",
    "MAX_EPOCHS_PRG",
    "NB",
    "PATIENCE_PRG",
    "REDUCE_LR_PATIENCE_PRG",
    "REP",
    "RMS",
    "RWS",
    "SHADERS",
    "SP",
    "SPG",
    "AnnDataset",
    "Graph",
    "GraphDataset",
    "Guidance",
    "History",
    "Step",
    "Trainer",
    "_get_indexer",
    "_interval_dist",
    "_sort_intervals",
    "_spatial_edges",
    "anchor_pairs",
    "anneal_at",
    "attach",
    "dist_power_decay",
    "edge_triplets",
    "fit",
    "normalize_edges",
    "resolve_hyperparams",
    "rna_anchored_guidance_graph",
    "step_noise",
    "tutorial_step",
    "vertex_degrees",
    "window_edges",
]
