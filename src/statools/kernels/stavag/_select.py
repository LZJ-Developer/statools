from __future__ import annotations

import numpy as np

from statools.errors import ToolError
from statools.kernels.stavag._notes import AXIS_NAMES


def _names(var_names, n_genes: int) -> np.ndarray:
    if var_names is None:
        return np.array([f"gene_{i}" for i in range(n_genes)])
    names = np.asarray(var_names).astype(str).reshape(-1)
    if names.size != n_genes:
        raise ValueError(f"var_names has {names.size} entries for {n_genes} genes")
    return names


def select_hvg(expression: np.ndarray, n_hvg: int) -> np.ndarray:
    """Indices of the ``n_hvg`` most variable genes, in original gene order.

    Upstream subsets to scanpy's HVGs before any fit; the card's note is that
    "a gene outside that set can never appear in any table". Variance on the
    normalised, log-transformed matrix is the direct numpy stand-in.
    """
    x = np.asarray(expression, dtype=np.float64)
    n_hvg = int(n_hvg)
    if n_hvg < 1:
        raise ValueError(f"n_hvg={n_hvg} must be at least 1")
    if n_hvg >= x.shape[1]:
        return np.arange(x.shape[1])
    order = np.argsort(-x.var(axis=0), kind="stable")[:n_hvg]
    return np.sort(order)


def _axis_names(n_axes: int) -> list[str]:
    if n_axes <= len(AXIS_NAMES):
        return list(AXIS_NAMES[:n_axes])
    return [*AXIS_NAMES, *(f"v{i}" for i in range(len(AXIS_NAMES), n_axes))]


def _checked_expression(expression, code: str) -> np.ndarray:
    x = np.asarray(expression, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"expression must be 2-D (spots x genes); got {x.shape}")
    if x.shape[1] == 0:
        raise ToolError(code, "the expression matrix has no genes",
                        fix="pass at least one gene column",
                        retry_with={"n_hvg": 1})
    if not np.isfinite(x).all():
        raise ToolError(code, "expression contains non-finite values",
                        fix="drop or impute genes/spot columns with NaN or inf")
    return x
