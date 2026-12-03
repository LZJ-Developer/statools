"""Host-side helpers for :mod:`statools.staligner` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools import _graph
from statools import prep as _prep
from statools.errors import ToolError
from statools.staligner._input import _resolve_radius, _sections
from statools.staligner._notes import TARGET_SUM


def _prepare(x, slices, n_hvg, flavor):
    """``(matrix, gene_index, per_section_counts)`` on the shared gene block.

    The tutorial ranks raw counts per section (``Tutorial_DLPFC.md:70``),
    concatenates on the intersection, and only then normalises. The order is
    load-bearing: ``seurat_v3`` is defined on counts, and normalising after the
    subset divides by the shared block's total, which is the matrix upstream
    trains on. Selecting once on the concatenated matrix is a different gene
    set -- 277 of 1,125 genes overlap on the L2 data -- and is not this entry.
    """
    x = np.asarray(x, np.float32)
    sections = _sections(slices)
    idx = None
    per_section = {}
    for s in sections:
        rows = slices == s
        # The shared helper owns selection and the normalise order. Only the
        # index is kept here: the model's block is the intersection of the
        # sections' lists, normalised after that cut (whole=False).
        _matrix, selected = _prep.hvg_matrix(
            x[rows], int(n_hvg), flavor, TARGET_SUM, whole=False)
        per_section[s] = int(selected.size)
        idx = selected if idx is None else np.intersect1d(idx, selected)
    if idx is None or idx.size < 2:
        raise ToolError(
            "too_few_shared_genes",
            f"the sections' HVG lists share {0 if idx is None else idx.size} "
            f"gene(s); per section: {per_section}",
            fix="raise n_hvg so each section's list is longer, or pass a "
                "matrix whose sections share more variable genes",
        )
    matrix = np.ascontiguousarray(
        _prep.normalise(x[:, idx], TARGET_SUM), np.float32)
    return matrix, idx, per_section


def _build_graph(coords, radius):
    """Build and validate one section's graph, or refuse with a measured radius.

    The retry value is measured on this section by building graphs at candidate
    radii, not copied from a constant. Self-loops are appended, as the L2
    driver's ``stagate._radius_graph`` does; the degree statistics are computed before
    the loops so they describe real neighbours.
    """
    n = coords.shape[0]
    src, dst, total = _graph.radius_edges(coords, radius)
    if src is None:
        return _graph.refuse_graph(coords, radius, float(total) / n, True,
                                   total, where="a section")

    degree = np.bincount(src, minlength=n)
    median_degree = float(np.median(degree))
    if total == 0 or not (2 <= median_degree <= 30):
        return _graph.refuse_graph(coords, radius, median_degree, False, total,
                                   where="a section")

    loops = np.arange(n, dtype=np.uint32)
    src = np.concatenate([src, loops])
    dst = np.concatenate([dst, loops])
    return src, dst, degree, median_degree


def _build_section_graphs(coords, slices, radius):
    """``(src, dst, stats)``: one radius graph per section, joined by row.

    Per section, because an edge across sections would contradict the design:
    the cross-section relation belongs to the triplet term, not to the spatial
    adjacency. The section's local indices are mapped through the rows it
    actually occupies, so a union of sections that arrive interleaved is still
    the block-diagonal graph the tutorial builds.
    """
    sections = _sections(slices)
    srcs, dsts = [], []
    stats = {}
    for s in sections:
        rows = slices == s
        where = np.flatnonzero(rows)
        used, p50 = _resolve_radius(coords[rows], radius)
        src, dst, degree, median_degree = _build_graph(coords[rows], used)
        srcs.append(where[src])
        dsts.append(where[dst])
        stats[s] = {
            "radius": int(used),
            "edges": int(src.size),
            "median_degree": float(median_degree),
            "isolated_spots": int((degree == 0).sum()),
            "nn_p50": None if p50 is None else round(float(p50), 6),
        }
    return (np.concatenate(srcs).astype(np.uint32),
            np.concatenate(dsts).astype(np.uint32), stats)
