"""The data contract every tool shares: normalise, select genes, reduce.

A tool's input is counts plus coordinates; everything between that and the
model's first matrix lives here, once. Two reasons, and neither is style:

* The three root causes behind stacame's T4 collapse were **all** per-tool
  preparation — a normalisation in the wrong order, a padded column block fed
  to a pretrain, and the same three matrices concatenated in two different row
  orders. None was a kernel defect. Each was written three times because each
  driver carried its own copy of "normalise, take HVGs, run PCA".
* That is also how scvi-tools structures the same problem: one
  ``AnnDataManager`` per data contract, models declare which fields they read,
  and no model touches the raw object. The alternative — every model
  normalising for itself — is what produced the bugs above.

The contract this module returns
--------------------------------
``Prep.x``
    the model matrix, float32, columns in ``Prep.genes`` order, **rows in the
    input's row order**. Every other array on the object is on those rows;
    nothing here reorders spots.
``Prep.counts``
    those same columns before normalisation, kept because ``seurat_v3``
    selection is defined on counts and because a decoder's target is often the
    raw value.
``Prep.genes``
    column labels, sorted ascending when the input had no names, so column
    order always equals the input's gene order (the HVG *set* is what varies
    with the flavour, never the order).
``Prep.state``
    the knobs and the shapes, ready to go into a tool's ``provenance``.

Anything a tool needs beyond this — spatial graphs, cross-section pairing,
padding between species — is the tool's own decision and stays there.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from statools._scene import Scene
from statools.errors import ToolError

TARGET_SUM = 1e4


def dense(x) -> np.ndarray:
    """``(n, g)`` dense float32 from a dense array, a sparse one, or a frame."""
    if hasattr(x, "toarray"):
        x = x.toarray()
    return np.asarray(x, np.float32)


@dataclass
class Prep:
    """The processed input, plus everything needed to say how it was made."""

    x: np.ndarray
    genes: np.ndarray
    counts: np.ndarray | None = None
    coords: np.ndarray | None = None
    pca: np.ndarray | None = None
    state: dict = field(default_factory=dict)

    @property
    def n_spots(self) -> int:
        return int(self.x.shape[0])

    @property
    def n_genes(self) -> int:
        return int(self.x.shape[1])


# ---------------------------------------------------------------- steps
def normalise(counts, target_sum: float = TARGET_SUM) -> np.ndarray:
    """Library-size normalise to ``target_sum``, then ``log1p``.

    Spots with no counts stay all-zero instead of becoming NaN: an empty spot is
    a fact about the section, not a reason to fail the whole run.
    """
    x = np.asarray(counts, np.float32)
    total = x.sum(axis=1, keepdims=True)
    total[total == 0] = 1.0
    return np.log1p(x / total * float(target_sum))


def select_hvg(counts, k: int, flavor: str = "seurat",
               target_sum: float = TARGET_SUM) -> np.ndarray:
    """Column indices of the ``k`` most informative genes, ascending.

    Ascending matters: a caller that indexes with these indices gets columns in
    the input's gene order, so a later "the i-th column is gene i" assumption
    cannot silently break.

    ``seurat`` (default) ranks the variance of the *normalised* matrix and needs
    nothing beyond numpy. ``seurat_v3`` fits scanpy's mean-variance LOESS on raw
    counts — the tutorial-grade selection — and needs ``statools[prep]``.
    ``target_sum`` is the normalisation the variance ranking is taken on; it is
    not scale-invariant because the ranking happens after ``log1p``.
    """
    return _rank_hvg(counts, k, flavor, target_sum)[0]


def _rank_hvg(counts, k, flavor, target_sum):
    """Return indices and the full normalised matrix if ranking computed it."""
    x = np.asarray(counts, np.float32)
    normalised = None
    n_genes = int(x.shape[1])
    if n_genes < 2:
        raise ToolError(
            "too_few_hvgs", f"the matrix has {n_genes} gene(s)",
            fix="pass a matrix with at least two genes",
        )
    k = min(int(k), n_genes)
    if k < 2:
        raise ToolError(
            "too_few_hvgs", f"n_hvg={k} selects fewer than two genes",
            fix="raise n_hvg; a graph attention layer needs at least two input "
                "columns to have anything to weight against itself",
            retry_with={"n_hvg": 2},
        )
    if flavor == "seurat_v3":
        idx = _seurat_v3(x, k)
    elif flavor == "seurat":
        normalised = normalise(x, target_sum)
        idx = np.argsort(-normalised.var(axis=0), kind="stable")[:k]
    else:
        raise ToolError(
            "hvg_failed", f"unknown hvg_flavor {flavor!r}",
            fix="use 'seurat' (numpy only) or 'seurat_v3' (statools[prep])",
            retry_with={"hvg_flavor": "seurat"},
        )
    return np.sort(idx).astype(np.intp), normalised


def hvg_matrix(counts, k, flavor: str = "seurat",
               target_sum: float = TARGET_SUM, *, whole: bool = False
               ) -> tuple[np.ndarray, np.ndarray]:
    """``(model_matrix, gene_indices)``: normalise and subset in upstream's order.

    The order is not a preference, and it is not the same for every tool:

    * ``whole=False`` (stamarker, stage, stadiffuser, stagate): rank HVGs on
      the raw counts, subset, then normalise the subset -- upstream's
      ``dataset.py``.
    * ``whole=True`` (stax): rank on the raw counts, normalise the **whole**
      matrix, then subset -- ``process_adata``. Normalising the subset instead
      divides by a smaller library total and is a different matrix.

    Both were four byte-identical copies with the same ``too_few_hvgs``
    refusal spelled out inside each; the copies are how a fifth tool acquires
    a fifth order.
    """
    x = np.asarray(counts, np.float32)
    idx, ranked = _rank_hvg(x, int(k), flavor, target_sum)
    if ranked is not None:
        matrix = ranked[:, idx]
    elif not whole:
        matrix = normalise(x[:, idx], target_sum)
    else:
        matrix = normalise(x, target_sum)[:, idx]
    return np.ascontiguousarray(matrix), idx


#: Spellings a label column uses for "no label". One set, because the same CSV
#: read by two tools must not produce two domains: stamapper treated "none" and
#: "N/A" as missing while stamarker and stax scored them as real classes, so an
#: ARI depended on which tool read the column.
BLANK_LABELS = frozenset({"", "nan", "NaN", "None", "none", "NA", "N/A"})


def as_labels(column) -> np.ndarray:
    """One string per row, from a pandas Series or a plain array.

    ``astype(str)`` is the contract's own step, not an optimisation: an int
    label array and its string form digest differently, and a downstream
    tool that compares the two sees a different partition input.
    """
    return np.asarray(getattr(column, "values", column)).astype(str)


def _seurat_v3(x, k: int) -> np.ndarray:
    try:
        import scanpy as sc
    except ImportError as exc:
        raise ToolError(
            "hvg_failed",
            "hvg_flavor='seurat_v3' ranks raw counts with scanpy's "
            "mean-variance LOESS fit, and scanpy is not installed",
            fix="pip install statools[prep] (scanpy), or use hvg_flavor='seurat'",
            retry_with={"hvg_flavor": "seurat"},
        ) from exc
    try:
        ad = sc.AnnData(X=x)
        sc.pp.highly_variable_genes(ad, flavor="seurat_v3", n_top_genes=int(k))
        mask = np.asarray(ad.var["highly_variable"], bool)
    except Exception as exc:  # scanpy's LOESS can fail on a small gene panel
        raise ToolError(
            "hvg_failed",
            f"scanpy's seurat_v3 fit failed: {type(exc).__name__}: {exc}",
            fix="use hvg_flavor='seurat', which ranks normalised variance and "
                "does not need LOESS",
            retry_with={"hvg_flavor": "seurat"},
        ) from exc
    return np.flatnonzero(mask)


def filter_genes(counts, genes=None, *, min_cells: int = 0,
                 min_counts: float = 0.0):
    """Keep genes seen in at least ``min_cells`` spots or ``min_counts`` counts.

    A gene filter, never a spot filter: dropping spots would break the contract
    that every output row is the input's row of the same index, which is what
    lets a caller write results back into the object it passed. Upstream's
    ``sc.pp.filter_genes`` applies the same two rules per gene.

    Returns ``(counts, genes, mask, report)``; ``genes`` is ``None`` when the
    caller had none. The report is what the record should carry.
    """
    x = np.asarray(counts, np.float32)
    if x.ndim != 2:
        raise ToolError(
            "invalid_data_type", f"counts have shape {x.shape}; expected 2-D",
            fix="pass an (n_spots, n_genes) matrix",
        )
    n_cells = (x > 0).sum(axis=0)
    totals = x.sum(axis=0)
    mask = (n_cells >= int(min_cells)) & (totals >= float(min_counts))
    if not mask.any():
        raise ToolError(
            "too_few_hvgs",
            f"min_cells={min_cells}, min_counts={min_counts} keep no gene",
            fix="lower the filters; every gene is below at least one of them",
        )
    kept = np.flatnonzero(mask)
    names = None if genes is None else np.asarray(genes)[kept]
    report = {"in": int(x.shape[1]), "kept": int(kept.size),
              "min_cells": int(min_cells), "min_counts": float(min_counts)}
    return np.ascontiguousarray(x[:, kept]), names, kept, report


def spatial_coords(coords, n_spots: int, tool: str) -> np.ndarray:
    """The caller's coordinates, at full width: two columns or three.

    A section either has x/y or x/y/z, and nothing downstream needs to know
    which: the radius graph and the neighbour statistics are Euclidean over
    however many columns arrive. Slicing to the first two columns is how a 3D
    dataset silently becomes a 2D one, so this function is the one place that
    decides the width, and it never narrows.

    Returns ``(coords, n_dim)``.
    """
    c = np.asarray(coords, np.float64)
    if c.ndim != 2 or c.shape[0] != n_spots or c.shape[1] < 2:
        raise ToolError(
            "missing_spatial",
            f"coordinates have shape {c.shape} for {n_spots} spots; "
            "expected (n_spots, 2) or (n_spots, 3)",
            fix="pass one x/y (or x/y/z) row per spot",
        )
    if c.shape[1] > 3:
        raise ToolError(
            "missing_spatial",
            f"coordinates have {c.shape[1]} columns; at most three are read",
            fix="pass x/y or x/y/z only",
        )
    if not np.isfinite(c).all():
        raise ToolError(
            "missing_spatial", "coordinates contain NaN or inf",
            fix="drop or impute the missing coordinates before calling",
        )
    return np.ascontiguousarray(c), int(c.shape[1])


def reduce_lsi(counts, n_components: int = 50,
               random_state: int = 42) -> np.ndarray:
    """``(n, n_components - 1)`` LSI embedding, Seurat v3's ATAC recipe.

    The order is upstream STAX's ``STA.pp.lsi``, because each step changes the
    answer: TF-IDF over the **counts** (term frequency per spot, inverse
    document frequency per gene), row L1 normalisation, ``log1p`` of the result
    times ``1e4``, a randomized SVD at ``n_components``, then a per-row
    z-score (``ddof=1``) and the **first component dropped** -- it tracks depth
    rather than biology. The input stays sparse through the TF-IDF and the SVD.

    ``statools[knn]`` brings scikit-learn, which supplies the L1 normaliser and
    the randomized SVD upstream calls; without it this raises ``ToolError``
    with that instruction rather than a bare ImportError.
    """
    import scipy.sparse as sp

    try:
        from sklearn.preprocessing import Normalizer
        from sklearn.utils.extmath import randomized_svd
    except ImportError as exc:
        raise ToolError(
            "lsi_unavailable",
            "LSI's L1 normalisation and randomized SVD are scikit-learn's, the "
            "same calls upstream makes, and scikit-learn is not installed",
            fix="pip install statools[knn]",
            retry_with=None,
        ) from exc
    x = sp.csr_matrix(counts) if not sp.issparse(counts) else counts.tocsr()
    x = x.astype(np.float64)
    rows = np.asarray(x.sum(axis=1), np.float64).ravel()
    rows[rows == 0] = 1.0
    # upstream divides by the gene total as it is, so a gene that never appears
    # gets idf = inf; it also has no stored entries to multiply, which is why
    # that inf never reaches the product
    idf = x.shape[0] / np.asarray(x.sum(axis=0), np.float64).ravel()
    x = sp.diags(1.0 / rows) @ x
    x = x.multiply(idf[None, :]).tocsr()
    x = Normalizer(norm="l1").fit_transform(x)
    x = (x * TARGET_SUM).log1p()
    u = randomized_svd(x, int(n_components), random_state=random_state)[0]
    u -= u.mean(axis=1, keepdims=True)
    u /= u.std(axis=1, ddof=1, keepdims=True)
    return np.ascontiguousarray(u[:, 1:])


def reduce_pca(matrix, n_comps: int, scale: bool = True) -> np.ndarray:
    """``n_comps`` principal components of ``matrix`` (scaled by default).

    ``arpack`` is scanpy's own default for this reduction and is deterministic
    given the input; the solver, not just the rank, is part of what a
    reproduction is reproducing.
    """
    import scanpy as sc

    ad = sc.AnnData(np.ascontiguousarray(matrix, np.float32))
    if scale:
        sc.pp.scale(ad)
    n_comps = int(min(int(n_comps), ad.n_vars - 1, ad.n_obs - 1))
    sc.tl.pca(ad, n_comps=n_comps, svd_solver="arpack")
    return np.ascontiguousarray(ad.obsm["X_pca"], np.float32)


# ---------------------------------------------------------------- entry
def prepare(
    data,
    *,
    target_sum: float = TARGET_SUM,
    n_hvg: int = 3000,
    hvg_flavor: str = "seurat",
    scale: bool = False,
    n_comps: int | None = None,
    spatial_key: str = "spatial",
) -> Prep:
    """Counts (and coordinates) in, a ``Prep`` out.

    ``data`` is either an AnnData-like object (``.X`` or ``.layers['counts']``,
    ``.obs_names``, ``.var_names``, coordinates in ``.obsm[spatial_key]``) or a
    dict with ``x`` (n x G counts) and optionally ``coords`` (n x 2). A
    ``Scene`` holding exactly one of those is read through its table; the
    container decides *where* the rows are, never *what* they hold.

    The returned arrays are all on the input's rows. That is the whole point of
    this function: the caller never sees a reordered or partially-filled
    matrix, so it cannot concatenate two of them in different orders by
    accident.
    """
    x, coords, genes = _unpack(data, spatial_key)
    # normalise the **full** matrix, then subset -- upstream's order
    # (`normalize_total` -> `log1p` -> HVG -> subset). Normalising the subset
    # instead divides by a different row total and is a different matrix.
    raw = x
    x, idx = hvg_matrix(raw, n_hvg, hvg_flavor, target_sum, whole=True)
    counts = np.ascontiguousarray(raw[:, idx])
    if scale:
        from scanpy.preprocessing import scale as sc_scale

        x = np.asarray(sc_scale(np.ascontiguousarray(x)), np.float32)
    pca = None if n_comps is None else reduce_pca(x, int(n_comps), scale=False)
    state = {
        "n_spots": int(x.shape[0]),
        "n_genes_in": int(genes.size),
        "n_genes_used": int(idx.size),
        "target_sum": float(target_sum),
        "hvg_flavor": hvg_flavor,
        "scaled": bool(scale),
        "pca_comps": None if n_comps is None else int(pca.shape[1]),
        "row_order": "input",
    }
    return Prep(x=np.ascontiguousarray(x), genes=genes[idx], counts=counts,
                coords=coords, pca=pca, state=state)


def _unpack(data, spatial_key):
    """``(counts, coords_or_None, gene_labels)`` from either input form."""
    if isinstance(data, Scene):
        # The tool reads the table's arrays, not the container; a Scene with
        # several tables is refused by ``Scene.table`` rather than guessed at.
        data = data.table.data
    if isinstance(data, dict):
        if "x" not in data:
            raise ToolError(
                "invalid_data_type", "the dict input has no 'x' key",
                fix="pass {'x': counts, 'coords': xy}",
                retry_with={"x": "<n_spots x n_genes counts>"},
            )
        x = dense(data["x"])
        coords = data.get("coords")
        genes = np.arange(x.shape[1])
        names = data.get("genes")
        if names is not None:
            genes = np.asarray(names)
    else:
        source = getattr(data, "layers", None)
        raw = None
        if source is not None and "counts" in source:
            raw = source["counts"]
        x = dense(raw if raw is not None else data.X)
        coords = None
        obsm = getattr(data, "obsm", None)
        if obsm is not None and spatial_key in obsm:
            coords = np.asarray(obsm[spatial_key], np.float64)
        var = getattr(data, "var_names", None)
        genes = np.arange(x.shape[1]) if var is None else np.asarray(var, str)
    if x.ndim != 2:
        raise ToolError(
            "invalid_data_type",
            f"the expression matrix is {x.ndim}-d; expected spots x genes",
            fix="pass a 2-D matrix",
        )
    if not np.isfinite(x).all():
        raise ToolError(
            "invalid_data_type", "the expression matrix contains NaN or inf",
            fix="drop or impute non-finite counts before calling",
        )
    if x.min() < 0:
        raise ToolError(
            "invalid_data_type", "the expression matrix has negative values",
            fix="pass raw or log-normalised non-negative values",
        )
    return x, coords, genes
