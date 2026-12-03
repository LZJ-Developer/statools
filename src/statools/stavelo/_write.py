"""Host-side helpers for :mod:`statools.stavelo` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools import _state
from statools.stavelo._contract import OPTIONAL_WRITES, WRITES


# ---------------------------------------------------------------- write
def _write(adata, velocity, rates, latent, gene_idx, n_vars, gene_names,
           summary, provenance):
    """Write the velocity at the input's width, the rates and the bottleneck."""
    if np.array_equal(gene_idx, np.arange(n_vars)):
        layer = np.asarray(velocity, np.float32)
    else:
        # The model covers only the selected genes, and its columns are in the
        # dispersion ranking's order -- a permutation even when every gene
        # survived, so the write scatters by `gene_idx` rather than assuming
        # column j is gene j. NaN outside the set is the honest marker for
        # "not computed", as in stagate's decoder layer.
        layer = np.full((velocity.shape[0], n_vars), np.nan, np.float32)
        layer[:, gene_idx] = velocity
    adata.layers["STAVelo_velocity"] = layer
    adata.obsm["STAVelo_rates"] = np.asarray(rates, np.float32)
    adata.obsm["STAVelo_latent"] = np.asarray(latent, np.float32)
    adata.uns["STAVelo_genes"] = [
        str(gene_names[g]) if gene_names is not None else int(g)
        for g in gene_idx]
    adata.uns["STAVelo_summary"] = summary
    _state.publish(adata, "stavelo", provenance,
                   writes=WRITES, optional=OPTIONAL_WRITES)
