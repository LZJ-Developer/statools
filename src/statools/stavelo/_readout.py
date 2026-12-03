"""Host-side helpers for :mod:`statools.stavelo` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools.stavelo._train import _neighbour_mean


# ---------------------------------------------------------------- readouts
def _cos_rows(a, b):
    """Row-wise cosine with the denominator clamped at 1e-8.

    Torch's ``cosine_similarity`` -- what the kernel's COSG computes and what
    the loss optimises -- keeps every row and scores a zero row as 0. A helper
    that skipped zero rows would print a different number (0.86 against 0.017 on
    the L2 driver's first run), so the convention travels with the readout.
    """
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    na = np.maximum(np.linalg.norm(a, axis=1), 1e-8)
    nb = np.maximum(np.linalg.norm(b, axis=1), 1e-8)
    return (a * b).sum(axis=1) / (na * nb)

def _fit_summary(velocity, du_pred, ds_obs, du_obs, src, dst):
    """``{cos_ds, cos_du, smooth}``: the fit and one property it does not ask for.

    ``smooth`` is the mean cosine between each spot's velocity and its
    neighbours' mean velocity. The neighbourhood is the driver's, which is the
    graph with ``G + I``, so a spot's own velocity is part of its neighbourhood
    mean; that pulls the number toward 1 and is why it is reported as a
    diagnostic, never as a score.
    """
    neighbour_mean = _neighbour_mean(velocity, src, dst)
    return {
        "cos_ds": round(float(_cos_rows(velocity, ds_obs).mean()), 6),
        "cos_du": round(float(_cos_rows(du_pred, du_obs).mean()), 6),
        "smooth": round(float(_cos_rows(velocity, neighbour_mean).mean()), 6),
        "note": "cos_ds/cos_du are the quantity the loss optimises (mean over "
                "spots of the cosine between predicted and observed "
                "derivatives), not an independent accuracy; smooth is the "
                "velocity against its neighbourhood mean with the self-loop "
                "included, which the objective does not ask for",
    }
