"""Host-side helpers for :mod:`statools.staligner` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools import _state
from statools.staligner._contract import OPTIONAL_WRITES, WRITES


def _write(adata, z, labels, summary, provenance):
    """Write the joint latent, the joint partition, the summary and the record."""
    adata.obs["domain"] = np.asarray(labels, np.int64)
    adata.obsm["STAligner"] = np.asarray(z, np.float32)
    adata.uns["STAligner_summary"] = summary
    _state.publish(adata, "staligner", provenance,
                   writes=WRITES, optional=OPTIONAL_WRITES)
