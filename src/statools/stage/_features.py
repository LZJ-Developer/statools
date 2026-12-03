"""Host-side helpers for :mod:`statools.stage` (moved verbatim)."""
from __future__ import annotations

from statools import prep as _prep


# ---------------------------------------------------------------- prep
def _prepare(x, n_hvg, flavor):
    """``(matrix, gene_index)``: the model's input columns, in gene order.

    The order is the shared one: ``seurat`` ranks variance on the normalised
    full matrix and the model sees a slice of it; ``seurat_v3`` ranks raw
    counts and normalises the subset. The L2 row was measured with ``seurat``.
    """
    return _prep.hvg_matrix(x, int(n_hvg), flavor, whole=False)
