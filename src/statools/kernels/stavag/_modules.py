from __future__ import annotations

import numpy as np

from statools.errors import ToolError
from statools.kernels.stavag._contract import Modules
from statools.kernels.stavag._select import _names
from statools.kernels.stavag._stats import _centered_norms


# ---------------------------------------------------------------- modules
def _complete_linkage(distance: np.ndarray) -> np.ndarray:
    """Complete-linkage agglomeration, scipy's Z layout, numpy only.

    At each step the closest two live clusters merge at their maximum
    cross-pair distance (Lance-Williams: d(AB, C) = max(d(A, C), d(B, C))).
    Ties go to the lexicographically first pair. O(m^3) time; the card's cap
    keeps m small (50 by default), and the alternative is a scipy dependency.
    """
    m = distance.shape[0]
    size = 2 * m - 1
    d = np.full((size, size), np.inf, dtype=np.float64)
    d[:m, :m] = distance
    np.fill_diagonal(d, np.inf)
    active = np.zeros(size, dtype=bool)
    active[:m] = True
    counts = np.ones(size, dtype=np.int64)
    z = np.empty((m - 1, 4), dtype=np.float64)
    for step in range(m - 1):
        live = np.where(active[:, None] & active[None, :], d, np.inf)
        flat = int(np.argmin(live))
        i, j = divmod(flat, size)
        if i > j:
            i, j = j, i
        new = m + step
        z[step] = (i, j, d[i, j], counts[i] + counts[j])
        merged = np.maximum(d[i, :], d[j, :])
        d[new, :] = merged
        d[:, new] = merged
        d[new, new] = np.inf
        active[i] = active[j] = False
        active[new] = True
        counts[new] = counts[i] + counts[j]
    return z


def gene_modules(expression: np.ndarray, var_names, gene_list, *,
                 n_module_genes: int = 50) -> Modules:
    """Upstream ``gene_modules`` (STAVAG.py:437): correlation + complete linkage.

    Writes
        Nothing; returns the linkage and gene-by-gene Pearson correlation
        matrices the card writes as CSVs. The expression frame upstream also
        returns is discarded, as the card says.

    The genes are deduplicated and capped at ``n_module_genes`` in report
    order. Fewer than two leaves nothing to cluster (``no_module_genes``); a
    constant gene gives an undefined correlation and a constant linkage
    (``gene_modules_failed``), which upstream would turn into NaN rows.
    """
    x = np.asarray(expression, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("expression must be 2-D (spots x genes)")
    names = _names(var_names, x.shape[1])
    index = {str(name): i for i, name in enumerate(names)}
    wanted: list[str] = []
    seen: set[str] = set()
    for gene in gene_list:
        gene = str(gene)
        if gene not in index:
            raise ToolError(
                "no_module_genes",
                f"{gene!r} is not a gene in the training matrix",
                fix="cluster only genes the DVG/TVG tables reported")
        if gene not in seen:
            seen.add(gene)
            wanted.append(gene)
    if int(n_module_genes) < 2:
        raise ToolError("no_module_genes",
                        f"n_module_genes={n_module_genes} cannot form a module",
                        fix="use at least 2", retry_with={"n_module_genes": 2})
    wanted = wanted[:int(n_module_genes)]
    if len(wanted) < 2:
        raise ToolError(
            "no_module_genes",
            f"only {len(wanted)} distinct reported gene(s) can be clustered",
            fix="lower the DVG/TVG threshold so at least two genes are reported")

    sub = x[:, [index[gene] for gene in wanted]]
    if not np.isfinite(sub).all():
        raise ToolError("gene_modules_failed",
                        "the selected expression has non-finite values",
                        fix="drop or impute the offending gene/spot")
    sd = sub.std(axis=0, ddof=1)
    if np.any(~(sd > 0)) or not np.isfinite(sd).all():
        bad = [wanted[j] for j in np.nonzero(~(sd > 0))[0]]
        raise ToolError(
            "gene_modules_failed",
            f"constant gene(s) {bad} give an undefined correlation",
            fix="drop constant genes before clustering")

    corr = np.corrcoef(sub, rowvar=False)
    # scipy's metric='correlation' clusters the *rows* of corr: distance
    # 1 - Pearson(row_i, row_j). A row with zero variance makes that
    # undefined, which is the NaN scipy would propagate.
    profile, pn = _centered_norms(corr.T)  # rows as columns: (m, m) each
    if np.any(~(pn > 0)):
        raise ToolError("gene_modules_failed",
                        "a gene's correlation profile is constant; the "
                        "correlation metric is undefined",
                        fix="drop duplicate or constant genes before clustering")
    num = profile.T @ profile
    row_corr = np.zeros_like(num)
    np.divide(num, np.sqrt(np.outer(pn, pn)), out=row_corr,
              where=np.outer(pn, pn) > 0)
    np.clip(row_corr, -1.0, 1.0, out=row_corr)
    distance = 1.0 - row_corr
    np.fill_diagonal(distance, 0.0)
    distance = np.maximum(distance, 0.0)
    return Modules(gene=np.asarray(wanted), linkage=_complete_linkage(distance),
                   corr=corr)


def _module_genes(tables, limit: int) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for table in tables:
        for gene in table.feature:
            gene = str(gene)
            if gene not in seen:
                seen.add(gene)
                out.append(gene)
            if len(out) >= limit:
                return out
    return out
