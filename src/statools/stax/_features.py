"""Host-side helpers for :mod:`statools.stax` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools import _graph
from statools import prep as _prep


# ---------------------------------------------------------------- prep
def _prepare(x, n_hvg, flavor):
    """``(matrix, gene_index)``: the model's input columns, in gene order.

    STAX's own order, which differs from stamarker's: ``process_adata`` ranks
    the HVGs on the raw counts (`seurat_v3`) and only then normalises the
    **whole** matrix and subsets it. Normalising the subset instead divides
    every gene by the subset's library total and is a different matrix -- the
    L2 row's earlier 0.4394 came from the STAGATE helper's matrix and defaults,
    five protocol differences, not a port defect.
    """
    return _prep.hvg_matrix(x, int(n_hvg), flavor, whole=True)


# ---------------------------------------------------------------- graph
def _build_graph(coords, radius):
    """Build and validate the graph, or raise ``empty_graph`` with a radius.

    The retry value is measured on this slice by building candidate graphs, not
    copied from a constant. Self-loops are appended, as upstream's
    ``process_graph`` stores ``G + I``: a spot whose only evidence is its own
    expression still has a definition, and the GAT's softmax denominator is
    never zero.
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
