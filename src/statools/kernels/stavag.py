"""stavag: spatially variable genes by LightGBM gain, with no WGSL kernel.

``STAVAG.py`` upstream fits one 1000-tree LightGBM regressor per coordinate
axis and reports that model's gain importance for each gene (``DVG_detection``
at ``STAVAG.py:105``); ``TVG_detection`` (``STAVAG.py:277``) repeats the fit
for a one-dimensional temporal axis, and ``gene_modules`` (``STAVAG.py:437``)
clusters the reported genes by expression correlation. This module runs the
same models with the same parameters and reads the same quantity --
``feature_importances_`` under ``importance_type='gain'`` -- so a table here
answers upstream's question ("how much did this gene's splits reduce squared
error when predicting this axis") rather than a different association
statistic. The permutation machinery is upstream's too: one row-shuffled
refit for ``num_perm=1`` (``sps`` scores, or a percentile cut on the shuffled
model's importances), and an empirical null of at least 100 refits with
``(1 + #{null >= observed}) / (num_perm + 1)`` p-values.

Seeding
    Upstream sets ``np.random.seed(0)`` for its row shuffles but passes no
    ``random_state`` to the booster, so each fit takes LightGBM's C++
    defaults -- which do not reproduce the trees of ``random_state=0``
    (measured on this host: different importances for the same input). This
    port pins both halves from one ``seed``: ``random_state=seed`` on every
    fit and ``np.random.RandomState(seed)`` for the shuffles, so a run is
    reproducible. At ``seed=0`` the shuffle sequence is upstream's exactly and
    the boosters are upstream's under an explicit seed instead of its implicit
    default; ``tests/check_stavag.py`` passes the same seed to the reference.

Why no WGSL kernel
    There are no gradients and no per-spot arithmetic to keep resident. The
    whole cost is ``num_perm`` row shuffles, each followed by one 1000-tree
    LightGBM fit per axis, and that fit is LightGBM's own C++ code on the
    host. ``num_perm`` is the knob that sets the cost: 1 is upstream's single
    random baseline, and the empirical-null branch accepts 100..1000 (2..99
    has no upstream path). The module's own complexity is the permutation
    loop and the table construction, not a device path.

    ``python -m tests.check_stavag`` runs upstream's own ``DVG_detection``,
    ``TVG_detection`` and ``gene_modules`` in-process against this module, and
    checks the failure codes.

LightGBM is an optional extra (``pip install statools[lgbm]``), imported
inside the function that fits, so ``import statools`` does not load it and
``python -m tests.quick`` never does. Without it the tool raises
``hvg_failed`` -- the package's code for an optional engine that is missing --
with that install line as the ``fix``.

Preprocessing is the caller's, as elsewhere in this package: expression
arrives normalised and log-transformed, as the card's recipe does before
``DVG_detection``. ``n_hvg`` caps the gene universe by variance, the
transparent stand-in for the card's scanpy HVG subsetting.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from statools.errors import ToolError

# Upstream names the first four axes; beyond four there is no name to borrow
# (``generate_coord_dict`` refuses n_dim > 4), so the extra columns are v4, ...
AXIS_NAMES = ("x", "y", "z", "a")

# The card's accepted permutation counts: 1, or 100..1000. Upstream raises for
# 2..99 at STAVAG.py:211, and the card's range stops at 1000.
MIN_NULL_PERM, MAX_NULL_PERM = 100, 1000


@dataclass(frozen=True)
class GeneTable:
    """One axis's reported genes, in report order.

    ``importance`` is LightGBM's gain importance for that axis: the summed
    split gain this gene's features contributed to the boosted model. It is
    non-negative, unnormalised, and not comparable across axes, runs or
    datasets -- only its order within one table is meaningful.
    ``sps`` is present only for the ``num_perm=1`` / ``sps=True`` branch and is
    the right-tail proportion of the single random baseline, as upstream's
    ``calculate_sps`` defines it. ``null_mean`` and ``pval`` are present only
    for the empirical-null branch (``num_perm >= 100``).
    """

    axis: str
    feature: np.ndarray
    importance: np.ndarray
    null_mean: np.ndarray | None = None
    pval: np.ndarray | None = None
    sps: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.feature.size)

    def columns(self) -> dict[str, np.ndarray]:
        """The card's column names, for a CSV writer or a DataFrame."""
        out = {"Feature": self.feature, "Importance": self.importance}
        if self.null_mean is not None:
            out["null_mean"] = self.null_mean
        if self.pval is not None:
            out["pval"] = self.pval
        if self.sps is not None:
            out["sps"] = self.sps
        return out


@dataclass(frozen=True)
class Modules:
    """What ``gene_modules`` returns: the two matrices the card writes.

    ``linkage`` is scipy's ``(m-1, 4)`` convention -- ``[left, right, distance,
    count]``, with cluster ids ``m, m+1, ...`` for merged rows -- but computed
    here by complete linkage on the correlation distance, so no scipy is
    needed. ``corr`` is the gene-by-gene Pearson correlation matrix.
    """

    gene: np.ndarray
    linkage: np.ndarray
    corr: np.ndarray


@dataclass(frozen=True)
class StavagResult:
    """The driver's outputs: one table per axis, the temporal table, modules."""

    dvgs: dict[str, GeneTable]
    tvgs: GeneTable | None
    modules: Modules | None
    summary: dict


# ---------------------------------------------------------------- statistic
# Upstream's booster, verbatim from ``DVG_detection`` (STAVAG.py:148-160) and
# ``TVG_detection`` (STAVAG.py:325-337). ``importance_type='gain'`` is what
# makes ``feature_importances_`` the gain and not the split count.
LGBM_PARAMS = {
    "n_estimators": 1000,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "objective": "regression",
    "metric": "mse",
    "boosting_type": "gbdt",
    "colsample_bytree": 0.2,
    "subsample": 0.9,
    "subsample_freq": 5,
    "importance_type": "gain",
    "verbosity": -1,
}


def _centered_norms(r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = r - r.mean(axis=0)
    return c, (c * c).sum(axis=0)


def _lightgbm():
    """LightGBM at the one call site that fits; extra ``statools[lgbm]``."""
    try:
        import lightgbm
    except ImportError as exc:  # the optional extra is not installed
        raise ToolError(
            "hvg_failed",
            "STAVAG's statistic is the gain importance of one 1000-tree "
            "LightGBM regressor per axis, and lightgbm is not installed",
            fix="pip install statools[lgbm]") from exc
    return lightgbm


def _gain_importances(lgb, x: np.ndarray, y: np.ndarray,
                      seed: int) -> np.ndarray:
    """``(n_genes, n_axes)`` gain importances, one cloned booster per axis.

    Upstream wraps ``lgb.LGBMRegressor`` in sklearn's ``MultiOutputRegressor``,
    which clones that estimator once per output column and fits the clones
    independently; this loop is that same computation without sklearn as a
    dependency (``tests/check_stavag.py`` measures the two against each
    other). ``random_state=seed`` is the pin upstream does not make, and
    every fit in a run carries the same one, as upstream's implicit default
    is the same for every fit.
    """
    gains = np.empty((x.shape[1], y.shape[1]), dtype=np.float64)
    for k in range(y.shape[1]):
        model = lgb.LGBMRegressor(**LGBM_PARAMS, random_state=int(seed))
        model.fit(x, y[:, k])
        gains[:, k] = np.asarray(model.feature_importances_, dtype=np.float64)
    return gains


def empirical_pvalues(observed: np.ndarray, null: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Upstream's ``(1 + #{null >= observed}) / (num_perm + 1)`` per gene.

    ``null`` is ``(num_perm, n_genes)``. Ties count against the gene, as in
    ``STAVAG.py:253`` and ``STAVAG.py:416``. Returns ``(pval, null_mean)``.
    """
    obs = np.asarray(observed, dtype=np.float64).reshape(-1)
    mat = np.asarray(null, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] != obs.size:
        raise ValueError("null must be (num_perm, n_genes) matching observed")
    counts = (mat >= obs[None, :]).sum(axis=0)
    pval = (counts + 1.0) / (mat.shape[0] + 1.0)
    return pval, mat.mean(axis=0)


# ---------------------------------------------------------------- validation
def _check_num_perm(num_perm) -> int:
    if isinstance(num_perm, bool) or not isinstance(num_perm, (int, np.integer)):
        raise ToolError(
            "invalid_num_perm", f"num_perm={num_perm!r} is not an integer",
            fix="use 1 for the single random baseline, or 100..1000 for the "
                "empirical null", retry_with={"num_perm": 1})
    num_perm = int(num_perm)
    if num_perm == 1 or MIN_NULL_PERM <= num_perm <= MAX_NULL_PERM:
        return num_perm
    raise ToolError(
        "invalid_num_perm",
        f"num_perm={num_perm} has no upstream path: 2..99 raises at "
        "STAVAG.py:211, and the card accepts 1 or 100..1000",
        fix="use 1 for the single random baseline, or 100..1000 for the "
            "empirical null",
        retry_with={"num_perm": 1 if num_perm < MIN_NULL_PERM else MAX_NULL_PERM})


def _check_threshold(threshold) -> float:
    threshold = float(threshold)
    if not 0.0 < threshold <= 1.0:
        raise ValueError(f"threshold={threshold} must lie in (0, 1]")
    return threshold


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


# ---------------------------------------------------------------- driver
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
