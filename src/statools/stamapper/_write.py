"""Host-side helpers for :mod:`statools.stamapper` (moved verbatim).

The entry point lives in the package ``__init__``; each module here owns one
stage of the pipeline so no file has to carry the whole tool: input contract,
feature/graph construction, the training driver and the write-back.
"""
from __future__ import annotations

import numpy as np

from statools import _state
from statools.stamapper._contract import OPTIONAL_WRITES, WRITES


# ---------------------------------------------------------------- write
def _write(adata, predicted, classes, probabilities, summary, provenance):
    """Write the argmax, the probability matrix, its vocabulary and the record."""
    adata.obs["celltype_pred"] = predicted
    adata.obsm["STAMAPPER"] = np.asarray(probabilities, np.float32)
    adata.uns["STAMAPPER_classes"] = [str(c) for c in classes]
    adata.uns["STAMAPPER_summary"] = summary
    _state.publish(adata, "stamapper", provenance,
                   writes=WRITES, optional=OPTIONAL_WRITES)
