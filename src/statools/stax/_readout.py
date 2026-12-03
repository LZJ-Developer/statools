"""Host-side helpers for :mod:`statools.stax` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools import _clustering
from statools.stax._input import _truth_mask


# ---------------------------------------------------------------- scoring
def _score_labels(domain, domain_smoothed, truth):
    """Both the raw and the smoothed ARI, or a reason they are absent.

    The tutorial prints the smoothed value; reporting only that would hide
    which half the number describes, so both travel together.
    """
    if truth is None:
        return {"truth": None, "raw": None, "smoothed": None,
                "note": "no truth labels supplied; pass truth_key= to score "
                        "the raw and the smoothed partition"}
    t = np.asarray(getattr(truth, "values", truth))
    keep = _truth_mask(t)
    n_scored = int(keep.sum())
    if n_scored < 2 or np.unique(t[keep]).size < 2:
        return {"truth": "supplied", "n_scored": n_scored,
                "raw": None, "smoothed": None,
                "note": "fewer than two labelled classes; an ARI is undefined"}
    return {
        "truth": "supplied",
        "n_scored": n_scored,
        "n_truth_classes": int(np.unique(t[keep]).size),
        "raw": float(_clustering.ari(np.asarray(domain)[keep], t[keep])),
        "smoothed": float(_clustering.ari(np.asarray(domain_smoothed)[keep], t[keep])),
    }
