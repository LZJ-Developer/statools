from __future__ import annotations

import numpy as np

from statools.errors import ToolError
from statools.kernels.stavag._contract import GeneTable
from statools.kernels.stavag._select import (
    _checked_expression,
    _names,
    select_hvg,
)
from statools.kernels.stavag._stats import (
    _check_num_perm,
    _check_threshold,
    _gain_importances,
    _lightgbm,
    empirical_pvalues,
)


def tvg(expression: np.ndarray, temporal, *, var_names=None,
        n_hvg: int = 2000, threshold: float = 0.05, num_perm: int = 1,
        sps: bool = False, seed: int = 0) -> GeneTable:
    """Upstream ``TVG_detection`` (STAVAG.py:277): the same fit on axis 'T'.

    ``temporal`` is one value per spot (time, section order or pseudotime).
    The axis label is ``'T'`` and the table follows the same two branches as
    :func:`dvg`. A constant or non-finite temporal axis has no regression to
    fit and raises ``temporal_axis_constant`` / ``missing_temporal_key``.
    """
    num_perm = _check_num_perm(num_perm)
    threshold = _check_threshold(threshold)
    x = _checked_expression(expression, "no_tvgs")
    t = np.asarray(temporal, dtype=np.float64)
    if t.ndim == 2 and t.shape[1] == 1:
        t = t[:, 0]
    t = t.reshape(-1)
    if t.size != x.shape[0]:
        raise ValueError(f"temporal has {t.size} values for {x.shape[0]} spots")
    if not np.isfinite(t).all():
        raise ToolError("missing_temporal_key",
                        "the temporal axis contains non-finite values",
                        fix="drop spots with a missing time value")
    if np.unique(t).size < 2:
        raise ToolError(
            "temporal_axis_constant",
            "the temporal axis has one distinct value; a regression cannot vary",
            fix="pick an obs column with at least two distinct numeric values")

    names_all = _names(var_names, x.shape[1])
    idx = select_hvg(x, n_hvg)
    x = x[:, idx]
    names = names_all[idx]
    lgb = _lightgbm()
    y = t.reshape(-1, 1)
    rng = np.random.RandomState(seed)
    n_spots, n_genes = x.shape

    observed = _gain_importances(lgb, x, y, seed)[:, 0]

    if num_perm == 1:
        perm = rng.permutation(n_spots)
        rand = _gain_importances(lgb, x[perm], y, seed)[:, 0]
        if sps:
            sps_col = (1.0 + (rand[None, :] >= observed[:, None]).sum(axis=1)
                       ) / (n_genes + 1.0)
            order = np.argsort(-observed, kind="stable")
            return GeneTable("T", names[order], observed[order], sps=sps_col[order])
        cut = np.percentile(rand, 100.0 * (1.0 - threshold))
        keep = np.nonzero(observed > cut)[0]
        order = keep[np.argsort(-observed[keep], kind="stable")]
        return GeneTable("T", names[order], observed[order])

    null = np.empty((num_perm, n_genes), dtype=np.float64)
    for b in range(num_perm):
        perm = rng.permutation(n_spots)
        null[b] = _gain_importances(lgb, x[perm], y, seed)[:, 0]
    pval, null_mean = empirical_pvalues(observed, null)
    keep = np.nonzero(pval <= threshold)[0]
    order = keep[np.argsort(pval[keep], kind="stable")]
    return GeneTable("T", names[order], observed[order],
                     null_mean=null_mean[order], pval=pval[order])


def _temporal_column(obs, temporal_key, n_spots: int) -> np.ndarray:
    available = []
    try:
        available = sorted(map(str, obs.columns))
    except AttributeError:
        try:
            available = sorted(map(str, obs.keys()))
        except AttributeError:
            pass
    if obs is None or temporal_key not in obs:
        raise ToolError(
            "missing_temporal_key",
            f"temporal_key={temporal_key!r} is not an obs column; "
            f"available: {available}",
            fix="name a numeric obs column, or leave temporal_key None")
    try:
        values = np.asarray(obs[temporal_key], dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ToolError(
            "missing_temporal_key",
            f"obs[{temporal_key!r}] is not numeric: {exc}",
            fix="pick a numeric obs column") from None
    if values.size != n_spots:
        raise ToolError("missing_temporal_key",
                        f"obs[{temporal_key!r}] has {values.size} values for "
                        f"{n_spots} spots",
                        fix="use a column with one value per spot")
    if not np.isfinite(values).all():
        raise ToolError("missing_temporal_key",
                        f"obs[{temporal_key!r}] contains non-finite values",
                        fix="drop spots with a missing time value")
    if np.unique(values).size < 2:
        raise ToolError(
            "temporal_axis_constant",
            f"obs[{temporal_key!r}] has one distinct value; a temporal "
            "regression cannot vary",
            fix="pick an obs column with at least two distinct numeric values")
    return values
