"""Host-side helpers for :mod:`statools.stavelo` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools import _graph
from statools.errors import ToolError


def _integer_valued(matrix) -> bool:
    """Whether every value is a whole number -- the card's counts precondition."""
    return bool(np.all(matrix == np.rint(matrix)))


# ---------------------------------------------------------------- prep
def _shared_counts(s, u, chunk=512):
    """Per gene, ``spliced+unspliced`` summed where **both** layers are positive.

    scvelo's ``filter_genes(min_shared_counts=...)`` builds
    ``multiply(s > 0, u > 0) * spliced + multiply(s > 0, u > 0) * unspliced``
    and sums it per gene, so a gene that is positive in one layer only, or in
    disjoint spots, contributes nothing. Rows are walked in chunks to keep the
    temporary at ``chunk x n_genes`` instead of doubling a full-width matrix.
    """
    counts = np.zeros(s.shape[1], np.float64)
    for start in range(0, s.shape[0], chunk):
        stop = min(start + chunk, s.shape[0])
        both = (s[start:stop] > 0) & (u[start:stop] > 0)
        counts += np.where(both, s[start:stop] + u[start:stop],
                           0.0).sum(axis=0, dtype=np.float64)
    return counts


def _scale_rows(x, pre_row_sum):
    """Divide each spot by ``pre_row_sum / median(pre_row_sum)``.

    scvelo's ``normalize_per_cell`` reads ``initial_size_<layer>``, which
    ``filter_genes`` records **before** the shared-count filter, so the factor
    is the pre-filter, full-width library size scaled to that layer's own
    median -- not a fixed 1e4 and not the post-filter row sum. A zero count is
    replaced by 1, so a spot with no counts stays all-zero instead of NaN.
    """
    after = float(np.median(pre_row_sum))
    if after == 0:
        after = 1.0
    counts = pre_row_sum / after
    counts[counts == 0] = 1.0
    return np.ascontiguousarray(np.asarray(x, np.float32) / counts[:, None],
                                np.float32)


def _equal_width_bins(values, n_bins):
    """``pandas.cut(values, bins=n_bins)`` as bin indices, ``-1`` outside.

    pandas' integer ``bins`` are ``linspace(min, max, n_bins + 1)`` with the
    first edge lowered by 0.1% of the range when ``right=True`` (so the minimum
    value lands in bin 0), and a value outside ``(lowest, max]`` is NaN. A
    degenerate all-equal range is widened by 0.1% on each side instead.
    """
    lo, hi = float(values.min()), float(values.max())
    if lo == hi:
        lo = lo - 0.001 * abs(lo) if lo != 0 else lo - 0.001
        hi = hi + 0.001 * abs(hi) if hi != 0 else hi + 0.001
        edges = np.linspace(lo, hi, n_bins + 1)
    else:
        edges = np.linspace(lo, hi, n_bins + 1)
        edges[0] -= (hi - lo) * 0.001
    ids = np.searchsorted(edges, values, side="left")
    valid = (ids > 0) & (ids < edges.size)
    return np.where(valid, ids - 1, -1)


def _seurat_dispersion(x, k):
    """``(selected, cutoff)``: scvelo's Seurat dispersion on unlogged ``x``.

    ``filter_genes_dispersion(flavor='seurat')``: Bessel variance of the scaled,
    unlogged matrix; ``log(var/mean)``; 20 equal-width bins over
    ``log1p(mean)``; a mean/sample-std z-score within each bin (a bin holding a
    single gene is standardised to 0, as is a gene whose dispersion is 0); and
    the ``k`` largest z-scores, ties at the cutoff included. ``selected`` is a
    boolean mask in the input's gene order -- scvelo's ``subset=True`` keeps
    var order, it does not reorder by rank.
    """
    x = np.asarray(x, np.float32)
    n = int(x.shape[0])
    mean = x.sum(axis=0, dtype=np.float64) / n
    mean_sq = np.square(x, dtype=np.float64).sum(axis=0) / n
    var = (mean_sq - mean * mean) * (n / (n - 1))       # Bessel, as scvelo
    mean = np.where(mean == 0, 1e-12, mean)
    dispersion = var / mean
    dispersion = np.where(dispersion == 0, np.nan, dispersion)
    dispersion = np.log(dispersion)
    log_mean = np.log1p(mean)

    bins = _equal_width_bins(log_mean, 20)
    mu_bin = np.full(20, np.nan)
    sd_bin = np.full(20, np.nan)
    for j in range(20):
        values = dispersion[bins == j]
        values = values[~np.isnan(values)]
        if values.size:
            mu_bin[j] = values.mean()
            if values.size > 1:
                sd_bin[j] = values.std(ddof=1)              # sample std
    one_gene = np.isnan(sd_bin)
    sd_bin[one_gene] = mu_bin[one_gene]
    mu_bin[one_gene] = 0.0

    valid = bins >= 0
    lookup = np.where(valid, bins, 0)                      # -1 -> any bin
    z = (dispersion - mu_bin[lookup]) / sd_bin[lookup]
    z = np.nan_to_num(z, nan=0.0)                          # pandas' fillna(0)
    z[~valid] = 0.0
    cut = float(np.sort(z)[-int(k)])
    return z >= cut, cut


def _prepare(spliced, unspliced, n_hvg, min_shared_counts):
    """``(s, u, gene_index, genes_passing)``: scvelo 0.2.5's preprocessing.

    The order is ``filter_and_normalize``'s, and each step changes the matrix:

    1. ``filter_genes(min_shared_counts)`` runs on **raw** counts and keeps a
       gene whose ``spliced+unspliced`` total over the spots where both layers
       are positive reaches the threshold (:func:`_shared_counts`);
    2. ``normalize_per_cell`` divides each layer by its own pre-filter,
       full-width library size scaled to that layer's median
       (:func:`_scale_rows`) -- no ``log1p``;
    3. ``filter_genes_dispersion(flavor='seurat')`` takes the ``n_hvg`` largest
       Seurat z-scores on the unlogged scaled spliced matrix
       (:func:`_seurat_dispersion`), keeping input order.

    The two layers come back **unlogged**: scvelo 0.2.5's ``log1p`` touches
    ``adata.X`` only, and the tutorial's ``X`` is its spliced matrix, so the
    model sees scaled counts, not log counts. Doing the filter after
    normalisation, or ranking the logged matrix, is a different gene set on the
    same slice.
    """
    s = np.asarray(spliced, np.float32)
    u = np.asarray(unspliced, np.float32)
    keep = np.flatnonzero(
        _shared_counts(s, u) >= int(min_shared_counts))
    if keep.size < 2:
        raise ToolError(
            "too_few_hvgs",
            f"{keep.size} gene(s) reach a spliced+unspliced total of "
            f"{int(min_shared_counts)} over the spots where both layers are "
            f"positive; nothing is left to train on",
            fix="lower min_shared_counts (the Stereo-seq tutorials use 1), or "
                "pass genes that appear in both layers",
            retry_with={"min_shared_counts": 1} if min_shared_counts > 1 else None,
        )
    k = min(int(n_hvg), int(keep.size))
    if k < 2:
        raise ToolError(
            "too_few_hvgs", f"n_hvg={k} selects fewer than two genes",
            fix="raise n_hvg; the encoder needs at least two input columns",
            retry_with={"n_hvg": 2},
        )
    s_n = _scale_rows(s[:, keep], s.sum(axis=1, dtype=np.float64))
    u_n = _scale_rows(u[:, keep], u.sum(axis=1, dtype=np.float64))
    selected, _cut = _seurat_dispersion(s_n, k)
    # `subset=True` keeps var order, so the columns are ascending gene indices.
    return (np.ascontiguousarray(s_n[:, selected]),
            np.ascontiguousarray(u_n[:, selected]),
            keep[selected].astype(np.intp), int(keep.size))


# ---------------------------------------------------------------- graph
def _build_graph(coords, radius):
    """Build and validate the radius graph, or raise ``empty_graph``.

    The retry radius is measured on this slice by building candidate graphs, not
    copied from a constant. Self-loops are appended, as upstream's
    ``Transfer_pytorch_Data`` adds ``G + I`` for message passing; the degree
    statistics are computed before them, so they describe real neighbours.
    """
    n = coords.shape[0]
    src, dst, total = _graph.radius_edges(coords, radius)
    if src is None:
        return _graph.refuse_graph(coords, radius, float(total) / n, True, total,
                                   retry_cast=float)

    degree = np.bincount(src, minlength=n)
    median_degree = float(np.median(degree))
    if total == 0 or not (2 <= median_degree <= 30):
        return _graph.refuse_graph(coords, radius, median_degree, False, total,
                                   retry_cast=float)

    loops = np.arange(n, dtype=np.uint32)
    src = np.concatenate([src, loops])
    dst = np.concatenate([dst, loops])
    return src, dst, degree, median_degree
