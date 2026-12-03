"""Host-side helpers for :mod:`statools.stage` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools import _state
from statools.stage._contract import OPTIONAL_WRITES, WRITES


# ---------------------------------------------------------------- write
def _write(adata, recovered, roundtrip, latent, train_index, gene_idx, n_vars,
           summary, provenance):
    """Write both recoveries, the latent, the split and the summary."""
    n = int(np.asarray(latent).shape[0])
    adata.obsm["STAGE_latent"] = np.asarray(latent, np.float32)
    for key, matrix in (("STAGE_recovered", recovered),
                        ("STAGE_roundtrip", roundtrip)):
        if gene_idx.size == n_vars:
            layer = np.asarray(matrix, np.float32)
        else:
            # The models cover only the selected genes; NaN is the honest
            # marker for "not computed", as in stagate's decoder layer.
            layer = np.full((n, n_vars), np.nan, np.float32)
            layer[:, gene_idx] = matrix
        adata.layers[key] = layer
    trained = np.zeros(n, bool)
    trained[np.asarray(train_index, np.int64)] = True
    adata.obs["STAGE_trained"] = trained
    adata.uns["STAGE_summary"] = summary
    _state.publish(adata, "stage", provenance, writes=WRITES,
                   optional=OPTIONAL_WRITES)
