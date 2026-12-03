"""Host-side helpers for :mod:`statools.seareg` (moved verbatim).

One stage per module: input and graphs, the single-slice driver, the multislice
driver, and the readouts. The entry point and its contract live in the package
``__init__``.
"""
from __future__ import annotations

import numpy as np


class _CSRView:
    """The three CSR fields the sampler reads, from arrays we already have."""

    def __init__(self, indptr, indices, n_spot, n_peak):
        self.indptr, self.indices = indptr, indices
        self.shape = (n_spot, n_peak)

    def nonzero(self):
        rows = np.repeat(np.arange(self.shape[0], dtype=np.int64),
                         np.diff(self.indptr))
        return rows, self.indices


def _readout(z):
    """Row-L2 then PCA20, the authors' first two readout steps.

    The last step differs on purpose and is recorded: the authors bisect Louvain
    to exactly K communities; the product clusters at exactly K with mclust EEE,
    the same engine its other domain cards name. Both are "the embedding
    partitioned at K"; neither is a BIC search.
    """
    values = np.asarray(z, np.float64)
    norm = np.sqrt((values ** 2).sum(axis=1, keepdims=True))
    values = values / np.maximum(norm, 1e-12)
    k = int(min(20, values.shape[0] - 1, values.shape[1]))
    centered = values - values.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return (centered @ vt[:k].T).astype(np.float64)
