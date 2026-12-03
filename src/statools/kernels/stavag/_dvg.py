from __future__ import annotations

import numpy as np

from statools.errors import ToolError
from statools.kernels.stavag._contract import GeneTable
from statools.kernels.stavag._select import (
    _axis_names,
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


# ---------------------------------------------------------------- detection
def dvg(expression: np.ndarray, coords: np.ndarray, *, var_names=None,
        n_hvg: int = 2000, threshold: float = 0.05, num_perm: int = 1,
        sps: bool = False, seed: int = 0) -> dict[str, GeneTable]:
    """Upstream ``DVG_detection`` (STAVAG.py:105), boosted trees on the axes.

    Use when / Not for
        Use to rank genes by how much their expression helps a boosted model
        predict the x or y coordinate. The table carries the axis, never a
        sign: gain says the gene predicts x, never which end is high. The
        number is a property of one model, not a per-gene statistic: it is
        unnormalised, it can credit co-varying genes unevenly, and only the
        order inside one table means anything.

    Writes
        Nothing. Returns ``{axis: GeneTable}`` for x, y (and z, a if supplied).

    Branches
        ``num_perm == 1`` builds one row-shuffled baseline and, with
        ``sps=True``, adds the right-tail proportion as an ``sps`` column and
        keeps every gene; otherwise it keeps genes above the
        ``100*(1-threshold)`` percentile of that baseline's importance vector
        (across genes), as ``keep_variant_genes`` does. ``num_perm >= 100``
        refits the null ``num_perm`` times, reports ``null_mean`` and a
        per-gene ``pval``, and keeps ``pval <= threshold``. ``sps`` is ignored
        in that branch, as upstream ignores it (``STAVAG.py:216``).
    """
    num_perm = _check_num_perm(num_perm)
    threshold = _check_threshold(threshold)
    x = _checked_expression(expression, "no_dvgs")
    c = np.asarray(coords, dtype=np.float64)
    if c.ndim != 2 or c.shape[0] != x.shape[0]:
        raise ValueError("coords must be 2-D with one row per spot")
    if c.shape[1] < 2:
        raise ToolError(
            "no_dvgs",
            f"DVG detection needs at least two coordinate columns; got "
            f"{c.shape[1]} (upstream raises for n_dim < 2)",
            fix="pass x and y; use tvg for a one-dimensional time axis",
            retry_with={"coords": "n x 2 spatial coordinates"})

    names_all = _names(var_names, x.shape[1])
    idx = select_hvg(x, n_hvg)
    x = x[:, idx]
    names = names_all[idx]
    axes = _axis_names(c.shape[1])
    lgb = _lightgbm()
    rng = np.random.RandomState(seed)
    n_spots, n_genes = x.shape

    observed = _gain_importances(lgb, x, c, seed)

    if num_perm == 1:
        perm = rng.permutation(n_spots)
        rand = _gain_importances(lgb, x[perm], c, seed)
        tables: dict[str, GeneTable] = {}
        for k, axis in enumerate(axes):
            obs_k = observed[:, k]
            if sps:
                sps_k = (1.0 + (rand[:, k][None, :] >= obs_k[:, None]).sum(axis=1)
                         ) / (n_genes + 1.0)
                order = np.argsort(-obs_k, kind="stable")
                tables[axis] = GeneTable(axis, names[order], obs_k[order],
                                         sps=sps_k[order])
            else:
                cut = np.percentile(rand[:, k], 100.0 * (1.0 - threshold))
                keep = np.nonzero(obs_k > cut)[0]
                order = keep[np.argsort(-obs_k[keep], kind="stable")]
                tables[axis] = GeneTable(axis, names[order], obs_k[order])
        return tables

    null = np.empty((num_perm, n_genes, c.shape[1]), dtype=np.float64)
    for b in range(num_perm):
        perm = rng.permutation(n_spots)
        null[b] = _gain_importances(lgb, x[perm], c, seed)
    tables = {}
    for k, axis in enumerate(axes):
        pval, null_mean = empirical_pvalues(observed[:, k], null[:, :, k])
        keep = np.nonzero(pval <= threshold)[0]
        order = keep[np.argsort(pval[keep], kind="stable")]
        tables[axis] = GeneTable(axis, names[order], observed[order, k],
                                 null_mean=null_mean[order], pval=pval[order])
    return tables
