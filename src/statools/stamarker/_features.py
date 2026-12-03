"""Host-side helpers for :mod:`statools.stamarker` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools import _graph
from statools import prep as _prep


# ---------------------------------------------------------------- prep
def _prepare(x, n_hvg, flavor):
    """``(matrix, gene_index)``: the model's input columns, in gene order.

    Upstream ranks the HVGs on raw counts, subsets, then normalises that
    subset (dataset.py:86-94) -- that is the ``seurat_v3`` order. For
    ``seurat`` the variance ranking is taken on the normalised full matrix, so
    the model's columns are a slice of *that* matrix; normalising the subset
    instead divides by a smaller library total and is a different matrix (see
    ``stagate._prepare`` for the measurement).
    """
    return _prep.hvg_matrix(x, int(n_hvg), flavor, whole=False)


# ---------------------------------------------------------------- graph
def _build_graph(coords, radius):
    """Build and validate the graph, or raise ``empty_graph`` with a radius.

    The retry value is measured on this slice by building the graph at candidate
    radii, not copied from a constant. Self-loops are appended, as upstream's
    ``compute_edge_list`` adds ``G + I``: a spot whose only evidence is its own
    expression still has a definition.
    """
    n = coords.shape[0]
    src, dst, total = _graph.radius_edges(coords, radius)
    if src is None:
        return _graph.refuse_graph(coords, radius, float(total) / n, True, total)

    degree = np.bincount(src, minlength=n)
    median_degree = float(np.median(degree))
    if total == 0 or not (2 <= median_degree <= 30):
        return _graph.refuse_graph(coords, radius, median_degree, False, total)

    loops = np.arange(n, dtype=np.uint32)
    src = np.concatenate([src, loops])
    dst = np.concatenate([dst, loops])
    return src, dst, degree, median_degree
