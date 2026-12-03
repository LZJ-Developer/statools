"""Host-side helpers for :mod:`statools.stamapper` (moved verbatim).

The entry point lives in the package ``__init__``; each module here owns one
stage of the pipeline so no file has to carry the whole tool: input contract,
feature/graph construction, the training driver and the write-back.
"""
from __future__ import annotations

import numpy as np

from statools import prep as _prep
from statools.errors import ToolError
from statools.kernels import mnn as _mnn
from statools.stamapper._notes import (
    MIN_SHARED_GENES,
    SIM_NEIGHBORS,
    SIM_PCS,
)


# ---------------------------------------------------------------- genes
def _align_genes(x_t, names_t, x_r, names_r):
    """``(x_t, x_r_or_None)`` on a shared, sorted gene panel.

    With names on both sides the join is by name (upstream's
    ``align_adata_vars``); without names on either side the columns are taken
    as already aligned and the widths must agree. One side with names and the
    other without is refused: there is nothing to join on, and taking positions
    would silently pair different genes.
    """
    if x_r is None:
        return x_t, None
    if names_t is not None and names_r is not None:
        shared = np.intersect1d(names_t, names_r)   # sorted
        if shared.size < MIN_SHARED_GENES:
            raise ToolError(
                "too_few_shared_genes",
                f"the reference and the section share {shared.size} gene "
                f"name(s); the floor is {MIN_SHARED_GENES}",
                fix="check that both inputs use the same gene symbols; a "
                    "cross-species pair needs an ortholog table and a "
                    "different tool",
            )
        it = _positions(names_t, shared)
        ir = _positions(names_r, shared)
        return (np.ascontiguousarray(x_t[:, it]),
                np.ascontiguousarray(x_r[:, ir]))
    if names_t is None and names_r is None:
        if x_t.shape[1] != x_r.shape[1]:
            raise ToolError(
                "incompatible_experiment",
                f"the section has {x_t.shape[1]} genes and the reference "
                f"{x_r.shape[1]}, and neither carries gene names to join on",
                fix="pass 'genes' (or var_names) on both sides, or align the "
                    "matrices to a shared gene list first",
            )
        return x_t, x_r
    raise ToolError(
        "incompatible_experiment",
        "one side carries gene names and the other does not; there is no "
        "column correspondence to trust",
        fix="pass gene names on both sides, or on neither if the columns are "
            "already aligned",
    )


def _positions(names, wanted):
    """Column index of each name in ``wanted``, in ``wanted``'s order."""
    where = {n: i for i, n in enumerate(names)}
    missing = [n for n in wanted if n not in where]
    if missing:
        raise ToolError(
            "incompatible_experiment",
            f"{len(missing)} shared gene name(s) are not in the panel, e.g. "
            f"{missing[:3]}",
            fix="pass an object whose var_names match its X columns",
        )
    return np.array([where[n] for n in wanted], np.int64)


def _subsample_reference(x, labels, cap, rng):
    """A stratified reference subsample that keeps every class represented.

    ``cap`` below the class count cannot keep one cell per class; that is
    refused rather than silently dropping a class the caller may be asking
    about.
    """
    classes, counts = np.unique(labels, return_counts=True)
    if classes.size > cap:
        raise ToolError(
            "invalid_experiment",
            f"max_reference={cap} is smaller than the {classes.size} "
            "reference classes",
            fix="raise max_reference to at least the class count, or leave it "
                "None",
            retry_with={"max_reference": classes.size},
        )
    quota = {c: max(1, round(cap * n / labels.size))
             for c, n in zip(classes, counts)}
    while sum(quota.values()) > cap:
        big = max((c for c in quota if quota[c] > 1), key=lambda c: quota[c])
        quota[big] -= 1
    picked = []
    for c in classes:
        pool = np.flatnonzero(labels == c)
        picked.append(rng.choice(pool, size=min(quota[c], pool.size),
                                 replace=False))
    idx = np.sort(np.concatenate(picked))
    return np.ascontiguousarray(x[idx]), labels[idx]


def _feature_matrix(x_t, x_r, n_genes):
    """``(features, raw_t, raw_r, gene_index)``: the model's inputs.

    The order is the ``seurat`` contract ``stagate._prepare`` documents:
    normalise the **full** panel and then slice the selected columns. Slicing
    first divides by the subset's library total and is a different matrix.
    Each block is then z-scored per gene, which is the driver's
    ``(x - mean) / max(std, 1e-6)`` and upstream's per-dataset scaling; with no
    reference there is one block, so the driver's matrix is reproduced exactly.
    """
    x_t = np.asarray(x_t, np.float32)
    x_r = None if x_r is None else np.asarray(x_r, np.float32)
    if n_genes is None:
        idx = np.arange(x_t.shape[1], dtype=np.intp)
    else:
        stacked = x_t if x_r is None else np.vstack([x_t, x_r])
        idx = _prep.select_hvg(stacked, int(n_genes), "seurat")
    if idx.size < 2:
        raise ToolError(
            "too_few_hvgs", f"only {idx.size} gene(s) were selected",
            fix="raise n_genes or pass matrices with more genes",
        )
    raw_t = np.ascontiguousarray(x_t[:, idx])
    # A fancy-indexed slice is F-contiguous, and a float32 reduction over axis
    # 0 then sums in a different order: the driver's mean/std are C-contiguous
    # sums and reproduce only when the matrix is laid out the same way.
    feat_t = _standardise(np.ascontiguousarray(_normalise(x_t)[:, idx]))
    if x_r is None:
        return feat_t, raw_t, None, idx
    raw_r = np.ascontiguousarray(x_r[:, idx])
    feat_r = _standardise(np.ascontiguousarray(_normalise(x_r)[:, idx]))
    return (np.ascontiguousarray(np.concatenate([feat_r, feat_t], axis=0)),
            raw_t, raw_r, idx)


def _normalise(block):
    """``normalize_default(target_sum=None)``: log1p after scaling each cell to
    the block's median library size.

    That is what the tutorial's ``pipeline.preprocess`` calls, and scanpy's
    ``normalize_total(target_sum=None)`` reads the median of the per-cell
    totals of the whole block -- before this function's caller slices to the
    shared panel. The port scaled to 1e4 for a while; the ablation that
    measured the cost (0.8316 vs 0.8746 accuracy, 0.5839 vs 0.6058 macro F1 at
    2,000 steps, seed 1234) ran under the earlier sentinel-class protocol and
    has not been re-run after the row-mask and epoch-traversal fixes, so its
    gap is not a current number. The median is still upstream's rule.
    """
    total = np.asarray(block, np.float64).sum(axis=1)
    return _prep.normalise(block, target_sum=float(np.median(total)))


def _standardise(m):
    """Per-gene z-score in float32, with the driver's 1e-6 floor.

    The array is made C-contiguous first: the mean and std of a float32 matrix
    depend on the reduction order, and an F-contiguous slice sums in a
    different one.
    """
    m = np.ascontiguousarray(m, np.float32)
    out = (m - m.mean(axis=0)) / np.maximum(m.std(axis=0), np.float32(1e-6))
    return np.ascontiguousarray(out, np.float32)



# ---------------------------------------------------------------- graph
def _principal_components(block, n_comps):
    """``n_comps`` principal-component scores of one dataset's expression.

    An exact SVD of the column-centred matrix, so the scores are sklearn's
    ``PCA(svd_solver='full')`` up to a column sign.  The sign does not
    survive: the only thing read from these scores is a neighbour order.
    numpy only -- no scanpy on this path, and 154 columns make the thin SVD
    of a 30k-row block cheap.
    """
    m = np.asarray(block, np.float64)
    m = m - m.mean(axis=0, keepdims=True)
    u, s, _vt = np.linalg.svd(m, full_matrices=False)
    n = int(min(int(n_comps), s.size - 1))  # the centred matrix has rank <= G-1
    return np.ascontiguousarray(u[:, :n] * s[:n], np.float64)


def _knn_pattern(unit, k):
    """The directed ``k``-NN pattern of one block, with the self entry gone.

    ``_mnn.kneighbors`` is the same sklearn search STAligner's MNN pairing
    runs, and it answers with the query point itself among the neighbours when
    ``src is dst``.  That entry is dropped, as scanpy's ``neighbors`` drops it:
    the tutorial's ``connectivities`` carry no diagonal.
    """
    n = int(unit.shape[0])
    if n < 2:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    k = int(min(int(k), n - 1))
    idx = np.asarray(_mnn.kneighbors(unit, unit, k + 1), np.int64)
    rows = np.repeat(np.arange(n, dtype=np.int64), k + 1)
    cols = idx.ravel()
    pos = np.tile(np.arange(k + 1), n)       # the search's own ranking
    keep = cols != rows
    rows, cols, pos = rows[keep], cols[keep], pos[keep]
    order = np.lexsort((pos, rows))
    rows, cols = rows[order], cols[order]
    rank = np.arange(rows.size) - np.searchsorted(rows, rows, "left")
    keep = rank < k
    return rows[keep], cols[keep]


def _symmetrise(rows, cols, n):
    """Both directions of every kNN edge, deduped: the ``connectivities`` pattern.

    Upstream's ``get_scnet`` returns UMAP's fuzzy simplicial set of the
    directed kNN graph (``set_op_mix_ratio=1``), which is the fuzzy union of
    that graph with its transpose.  Every weight it produces is positive, so
    its non-zero pattern is exactly this union.  The weights themselves are
    dropped downstream anyway -- ``scipy_edge_dict_for_dgl`` keeps ``(row,
    col)`` only, and ``GraphConvLayer`` aggregates with ``1/in-degree``.
    """
    r = np.concatenate([rows, cols])
    c = np.concatenate([cols, rows])
    key = np.unique(r * np.int64(n) + c)
    return key // np.int64(n), key % np.int64(n)


def _similar_to_edges(feat_t, feat_r, y_r):
    """``(src, dst, per-block counts)`` for ``similar_to``, upstream's scnets.

    ``AlignedDataPair.set_oo_adj`` block-diagonals the two datasets' own
    networks: no reference cell is joined to a spot, and each dataset's edges
    are its expression 5-NN on 30 PCs (``preprocess_aligned`` ->
    ``quick_preprocess(n_pcs=30, nneigh=5)`` -> ``get_scnet``).  The
    reference's network is then filtered to same-label edges
    (``filter_celltype_KNN``, pipeline.py:1089), so a reference cell only
    smooths with its own type.  The section's network is never filtered: its
    label column is what the transfer is scored against.

    Cell order is the graph's -- reference cells first, then the spots.
    """
    src, dst, counts = [], [], {}
    offset = 0
    blocks = (("reference", feat_r, y_r), ("section", feat_t, None))
    for name, block, labels in blocks:
        if block is None:
            continue
        pcs = _principal_components(block, SIM_PCS)
        unit = pcs / np.maximum(np.linalg.norm(pcs, axis=1, keepdims=True),
                                1e-12)
        r, c = _knn_pattern(unit, SIM_NEIGHBORS)
        r, c = _symmetrise(r, c, int(block.shape[0]))
        if labels is not None:
            lab = np.asarray(labels).astype(str)
            same = lab[r] == lab[c]
            r, c = r[same], c[same]
        counts[name] = int(r.size)
        src.append(r + offset)
        dst.append(c + offset)
        offset += int(block.shape[0])
    if not src:
        raise ToolError(
            "empty_graph",
            "neither the reference nor the section produced a 'similar_to' "
            "edge",
            fix="pass a section (or reference) with positive expression in "
                "more than two rows",
        )
    return np.concatenate(src), np.concatenate(dst), counts


def _assemble_edges(x_t, x_r, sim_src, sim_dst, per_cell, n_gene, rng):
    """``(edges, counts)``: the five relations, each with its edge count.

    Cell order is reference cells first, then the section's spots -- upstream's
    ``AlignedDataPair`` layout, and the order ``_similar_to_edges`` already
    used.  ``per_cell`` None keeps every non-zero entry as an ``express``
    edge, which is upstream's ``ov_adj`` (the count matrix itself); an int
    samples that many per cell and bounds the graph instead.
    """
    blocks = [x_t] if x_r is None else [x_r, x_t]
    c, g = [], []
    offset = 0
    for block in blocks:
        for i in range(block.shape[0]):
            nz = np.flatnonzero(block[i] > 0)
            if per_cell is not None and nz.size > int(per_cell):
                nz = rng.choice(nz, int(per_cell), replace=False)
            c.append(np.full(nz.size, offset + i, np.int64))
            g.append(nz.astype(np.int64))
        offset += block.shape[0]
    c = (np.concatenate(c) if c else np.zeros(0, np.int64))
    g = (np.concatenate(g) if g else np.zeros(0, np.int64))
    if c.size == 0:
        raise ToolError(
            "invalid_data_type",
            "no cell expresses any gene; the 'express' relation would have no "
            "edge",
            fix="pass raw counts with positive entries",
        )
    n_cell = int(offset)
    src_c = np.asarray(sim_src, np.int64)
    dst_c = np.asarray(sim_dst, np.int64)
    loop_c = np.arange(n_cell, dtype=np.int64)
    loop_g = np.arange(int(n_gene), dtype=np.int64)
    edges = {
        "express": ("cell", "gene", c, g),
        "self_loop_cell": ("cell", "cell", loop_c, loop_c),
        "expressed_by": ("gene", "cell", g, c),
        "similar_to": ("cell", "cell", src_c, dst_c),
        "self_loop_gene": ("gene", "gene", loop_g, loop_g),
    }
    counts = {
        "express": int(c.size),
        "expressed_by": int(g.size),
        "similar_to": int(src_c.size),
        "self_loop_cell": int(loop_c.size),
        "self_loop_gene": int(loop_g.size),
    }
    return edges, counts

