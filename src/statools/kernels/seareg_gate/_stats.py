"""Small numpy maths for :mod:`statools.kernels.seareg_gate` (moved verbatim)."""
import numpy as np

from statools.kernels.seareg_gate._notes import EPS


# --------------------------------------------------------------- small maths
def _normalize(x, eps=EPS):
    """``F.normalize(x, dim=1, eps)``: divide by the row norm, floored."""
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, eps)


def _bincount_rows(rows, n, values=None, k=None):
    """``index_add_`` of a (E,) or (E, k) array into n rows."""
    if values is None:
        return np.bincount(rows, minlength=n).astype(np.float64)
    values = np.asarray(values, np.float64)
    if values.ndim == 1:
        return np.bincount(rows, weights=values, minlength=n)
    k = values.shape[1] if k is None else int(k)
    out = np.empty((n, k))
    for j in range(k):
        out[:, j] = np.bincount(rows, weights=values[:, j], minlength=n)
    return out


def _row_mean(a, values, source_weight=None):
    """``gate.py:_spatial_row_mean``: weighted neighbour mean, per row."""
    n = a.shape[0]
    w = np.ones(n) if source_weight is None else np.asarray(source_weight, float)
    num = a @ (values * w[:, None])
    den = a @ w[:, None]
    return num / np.maximum(den, EPS)


def _pava(y):
    """Non-decreasing isotonic regression of ``y``, unit weights.

    Pool-adjacent-violators, the same fit ``sklearn.isotonic.IsotonicRegression(
    increasing=True, y_min=0, y_max=1).fit_transform`` produces for one
    ordered sequence: every violation is pooled with its left block, and the
    pooled value is the block mean.
    """
    y = np.asarray(y, np.float64)
    n = y.size
    if n == 0:
        return y
    values = np.empty(n)
    weights = np.empty(n)
    end = np.empty(n, np.int64)        # index of each block's last element
    blocks = 0
    for i in range(n):
        values[blocks] = y[i]
        weights[blocks] = 1.0
        end[blocks] = i
        blocks += 1
        while blocks > 1 and values[blocks - 2] > values[blocks - 1]:
            w = weights[blocks - 2] + weights[blocks - 1]
            values[blocks - 2] = ((values[blocks - 2] * weights[blocks - 2]
                                   + values[blocks - 1] * weights[blocks - 1]) / w)
            weights[blocks - 2] = w
            end[blocks - 2] = end[blocks - 1]
            blocks -= 1
    out = np.empty(n)
    start = 0
    for b in range(blocks):
        out[start:end[b] + 1] = values[b]
        start = end[b] + 1
    return np.clip(out, 0.0, 1.0)


def tail_excess_gate(observed, null):
    """``gate.py:_tail_excess_gate``: monotone non-null probability, no cutoff."""
    observed = np.asarray(observed, np.float64)
    null = np.asarray(null, np.float64).ravel()
    so = np.sort(observed)
    sn = np.sort(null)
    observed_tail = (observed.size - np.searchsorted(so, observed, "left")) / observed.size
    null_tail = (null.size - np.searchsorted(sn, observed, "left")) / null.size
    raw = np.clip(1.0 - null_tail / np.maximum(observed_tail, 1.0 / observed.size), 0.0, 1.0)
    order = np.argsort(observed, kind="stable")
    result = np.empty_like(observed)
    result[order] = _pava(raw[order])
    return result
