"""Host-side helpers for :mod:`statools.stascan` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools import _state
from statools.stascan._contract import OPTIONAL_WRITES, WRITES


# ---------------------------------------------------------------- write
def _write(adata, labels, class_index, probabilities, summary, provenance):
    """Write the class map, the probabilities, the summary and the record."""
    adata.obs["stascan_label"] = np.asarray(labels)
    adata.obs["stascan_class"] = np.asarray(class_index, np.int64)
    adata.obsm["STASCAN_probabilities"] = np.asarray(probabilities, np.float32)
    adata.uns["STASCAN_summary"] = summary
    _state.publish(adata, "stascan", provenance,
                   writes=WRITES, optional=OPTIONAL_WRITES)
