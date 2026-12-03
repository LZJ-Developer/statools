"""Host-side helpers for :mod:`statools.stamo` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools import _state
from statools.stamo._contract import OPTIONAL_WRITES, WRITES


# ---------------------------------------------------------------- write
def _write(data, latents, labels, own_labels, summary, provenance, names):
    """Write each AnnData-like modality's latent, domains and record in place."""
    for k, (entry, name) in enumerate(zip(data.values(), names)):
        if not all(hasattr(entry, a) for a in ("obs", "obsm", "layers")):
            continue  # a dict modality: the array form's Result carries it
        entry.obsm["STAMO"] = np.asarray(latents[k], np.float32)
        entry.obs["STAMO_domain"] = np.asarray(labels[name], np.int64)
        if own_labels is not None:
            entry.obs["STAMO_domain_own"] = np.asarray(
                own_labels[name], np.int64)
        entry.uns["STAMO_summary"] = summary
        _state.publish(entry, "stamo", provenance, writes=WRITES,
                       optional=OPTIONAL_WRITES)
