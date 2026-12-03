"""Host-side helpers for :mod:`statools.stax` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools import _state
from statools.stax._contract import OPTIONAL_WRITES, WRITES


# ---------------------------------------------------------------- write
def _write(adata, latent, impute, domain, domain_smoothed, gene_idx, n_vars,
           summary, provenance):
    """Write the latent, the imputation and both partitions, at the input width."""
    adata.obs["STAX_domain"] = np.asarray(domain, np.int64)
    adata.obs["STAX_domain_smoothed"] = np.asarray(domain_smoothed, np.int64)
    adata.obsm["STAX"] = np.asarray(latent, np.float32)
    if gene_idx.size == n_vars:
        layer = np.asarray(impute, np.float32)
    else:
        # The decoder covers only the selected genes; NaN is the honest marker
        # for "not computed", as in stagate's decoder layer.
        layer = np.full((impute.shape[0], n_vars), np.nan, np.float32)
        layer[:, gene_idx] = impute
    adata.layers["STAX_impute"] = layer
    adata.uns["STAX_summary"] = summary
    _state.publish(adata, "stax", provenance, writes=WRITES,
                   optional=OPTIONAL_WRITES)
