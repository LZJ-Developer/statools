"""STAVAG as a package: LightGBM gain per spatial axis, modules, no kernel.

The design notes are in ``_notes``; the contract in ``_contract``; the
detection passes in ``_dvg`` and ``_tvg``; the modules in ``_modules``. This
file keeps the entry point and the package's public surface.
"""

from __future__ import annotations

import numpy as np

from statools.errors import ToolError
from statools.kernels.stavag._contract import (
    GeneTable,
    Modules,
    StavagResult,
)
from statools.kernels.stavag._dvg import dvg
from statools.kernels.stavag._modules import (
    _complete_linkage,
    _module_genes,
    gene_modules,
)
from statools.kernels.stavag._notes import AXIS_NAMES, LGBM_PARAMS
from statools.kernels.stavag._select import (
    _axis_names,
    _checked_expression,
    _names,
    select_hvg,
)
from statools.kernels.stavag._stats import (
    MAX_NULL_PERM,
    MIN_NULL_PERM,
    _centered_norms,
    _check_num_perm,
    _check_threshold,
    _gain_importances,
    _lightgbm,
    empirical_pvalues,
)
from statools.kernels.stavag._tvg import _temporal_column, tvg

__all__ = [
    "AXIS_NAMES",
    "LGBM_PARAMS",
    "MAX_NULL_PERM",
    "MIN_NULL_PERM",
    "GeneTable",
    "Modules",
    "StavagResult",
    "_axis_names",
    "_centered_norms",
    "_check_num_perm",
    "_check_threshold",
    "_checked_expression",
    "_complete_linkage",
    "_gain_importances",
    "_lightgbm",
    "_module_genes",
    "_names",
    "_temporal_column",
    "dvg",
    "empirical_pvalues",
    "gene_modules",
    "select_hvg",
    "stavag",
    "tvg",
]


# ---------------------------------------------------------------- driver
def stavag(expression: np.ndarray, coords: np.ndarray, *, var_names=None,
           obs=None, n_hvg: int = 2000, threshold: float = 0.05,
           num_perm: int = 1, sps: bool = False, temporal_key: str | None = None,
           modules: bool = False, n_module_genes: int = 50,
           seed: int = 0) -> StavagResult:
    """All of the card's parameters over the two detection passes and modules.

    ``expression`` is normalised and log-transformed, spots x genes.
    ``num_perm`` is validated first, before any shuffle, exactly as the card
    requires (2..99 has no upstream path). ``temporal_key`` names a numeric
    ``obs`` column; ``modules`` clusters the reported genes in x-then-y-then-T
    report order, deduplicated and capped at ``n_module_genes``.

    Failures use the card's codes: ``no_dvgs``, ``no_tvgs``,
    ``invalid_num_perm``, ``missing_temporal_key``, ``temporal_axis_constant``,
    ``no_module_genes`` and ``gene_modules_failed``; a missing ``lightgbm`` is
    ``hvg_failed`` with the extra as the fix.
    """
    num_perm = _check_num_perm(num_perm)
    threshold = _check_threshold(threshold)
    x = _checked_expression(expression, "no_dvgs")
    names = _names(var_names, x.shape[1])
    c = np.asarray(coords, dtype=np.float64)
    if c.ndim != 2 or c.shape[0] != x.shape[0]:
        raise ValueError("coords must be 2-D with one row per spot")

    dvgs = dvg(x, c, var_names=names, n_hvg=n_hvg, threshold=threshold,
               num_perm=num_perm, sps=sps, seed=seed)

    tvgs = None
    if temporal_key is not None:
        temporal = _temporal_column(obs, temporal_key, x.shape[0])
        tvgs = tvg(x, temporal, var_names=names, n_hvg=n_hvg,
                   threshold=threshold, num_perm=num_perm, sps=sps, seed=seed)

    mods = None
    if modules:
        idx = select_hvg(x, n_hvg)
        allowed = {str(g) for g in names[idx]}
        reported = _module_genes(
            [*dvgs.values(), *([tvgs] if tvgs is not None else [])],
            int(n_module_genes))
        gene_list = [g for g in reported if g in allowed]
        if len(gene_list) < 2:
            raise ToolError(
                "no_module_genes",
                f"only {len(gene_list)} reported gene(s) exist in the "
                "training matrix; gene_modules needs at least two",
                fix="lower the threshold so more genes are reported")
        mods = gene_modules(x[:, idx], names[idx], gene_list,
                            n_module_genes=n_module_genes)

    summary = {
        "n_obs": int(x.shape[0]),
        "n_genes_in": int(x.shape[1]),
        "n_hvg_used": int(select_hvg(x, n_hvg).size),
        "importance": "lightgbm_gain",
        "seed": int(seed),
        "num_perm": num_perm,
        "threshold": threshold,
        "sps": bool(sps),
        "temporal_key": temporal_key,
        "n_dvgs": {axis: len(table) for axis, table in dvgs.items()},
        "n_tvgs": len(tvgs) if tvgs is not None else None,
        "modules": mods is not None,
    }
    return StavagResult(dvgs=dvgs, tvgs=tvgs, modules=mods, summary=summary)
