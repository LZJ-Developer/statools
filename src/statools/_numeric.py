"""Numeric checks and readouts several tools share.

A diverged model is a refusal, not a matrix of NaNs the caller has to notice, and
a constant column's Pearson correlation is undefined, not 0/0. Both facts were
written out once per tool; they are the same fact.
"""
from __future__ import annotations

import numpy as np

from statools.errors import ToolError

DIVERGED = "training diverged; re-run with fewer epochs or another seed"


def require_finite(array, what, *, fix=DIVERGED, retry_with=None):
    """Refuse a non-finite model output with the repair, not a traceback."""
    if not np.isfinite(array).all():
        raise ToolError(
            "nonfinite_embedding", f"{what} contains NaN or inf",
            fix=fix, retry_with=retry_with,
        )


def pearson_cols(a, b):
    """One Pearson per column; a constant column is NaN, not 0/0."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    a = a - a.mean(axis=0, keepdims=True)
    b = b - b.mean(axis=0, keepdims=True)
    den = np.sqrt((a ** 2).sum(axis=0) * (b ** 2).sum(axis=0))
    den[den == 0] = np.nan
    return (a * b).sum(axis=0) / den
