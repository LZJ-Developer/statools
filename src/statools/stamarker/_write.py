"""Host-side helpers for :mod:`statools.stamarker` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools import _state
from statools.stamarker._contract import OPTIONAL_WRITES, WRITES


# ---------------------------------------------------------------- write
def _write(adata, consensus, member_labels, embeddings, saliency, gene_idx,
           n_vars, gene_names, markers, summary, provenance):
    """Write the domains, every member, the saliency, the markers and summary."""
    adata.obs["domain"] = np.asarray(consensus, np.int64)
    adata.obsm["STAMarker_member_labels"] = np.asarray(
        member_labels, np.int64).T
    adata.obsm["STAMarker_members"] = np.concatenate(
        [np.asarray(e, np.float32) for e in embeddings], axis=1)
    if saliency is None:
        layer = np.full((np.asarray(consensus).size, n_vars), np.nan, np.float32)
    elif gene_idx.size == n_vars:
        layer = saliency
    else:
        # The classifier only covers the selected genes; NaN is the honest
        # marker for "not computed", as in stagate's decoder layer.
        layer = np.full((saliency.shape[0], n_vars), np.nan, np.float32)
        layer[:, gene_idx] = saliency
    adata.layers["STAMarker_saliency"] = layer
    adata.uns["STAMarker_markers"] = {
        str(d): ([str(gene_names[g]) if gene_names is not None else int(g)
                  for g in genes])
        for d, genes in markers.items()}
    adata.uns["STAMarker_summary"] = summary
    _state.publish(adata, "stamarker", provenance, writes=WRITES,
                   optional=OPTIONAL_WRITES)
