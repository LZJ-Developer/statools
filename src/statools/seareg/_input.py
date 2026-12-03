"""Host-side helpers for :mod:`statools.seareg` (moved verbatim).

One stage per module: input and graphs, the single-slice driver, the multislice
driver, and the readouts. The entry point and its contract live in the package
``__init__``.
"""
from __future__ import annotations

import re

import numpy as np

from statools import _graph
from statools import prep as _prep
from statools.errors import ToolError
from statools.seareg._notes import (
    PEAK_RATIO_LARGE,
    PEAK_RATIO_SMALL,
    SMALL_SLICE,
)


# ---------------------------------------------------------------- input
def _read_input(data, spatial_key):
    """``(counts, coords, peak_names, object_or_None, n_vars)``.

    ``counts`` is ``(rows, cols, data)`` in COO form without going through
    scipy: an AnnData's X is duck-typed for ``tocoo``, a dense array is scanned
    once. The peak axis is the model's second axis, so its names matter.
    """
    if all(hasattr(data, a) for a in ("obs", "obsm", "layers")):
        if spatial_key not in data.obsm:
            available = sorted(k for k in data.obsm
                               if np.asarray(data.obsm[k]).ndim == 2)
            raise ToolError(
                "missing_spatial",
                f"obsm has no {spatial_key!r} entry; found {available or 'none'}",
                fix="store the spot coordinates in obsm['spatial'], or pass "
                    "spatial_key with the key that holds them",
                retry_with={"spatial_key": available[0]} if available else None,
            )
        coords = np.asarray(data.obsm[spatial_key])
        matrix = data.X
        n_vars = int(getattr(data, "n_vars", 0))
        names = None
        var = getattr(data, "var_names", None)
        if var is not None:
            try:
                names = [str(v) for v in var]
            except TypeError:
                names = None
        target = data
    else:
        if not isinstance(data, dict):
            raise ToolError(
                "invalid_data_type",
                f"expected an AnnData-like object or a dict, got "
                f"{type(data).__name__}",
                fix="pass {'x': counts, 'coords': coordinates}, or an object "
                    "with obs/obsm/layers",
            )
        matrix = data.get("x")
        coords = data.get("coords", data.get(spatial_key))
        if matrix is None:
            raise ToolError(
                "invalid_data_type",
                "the array form needs data['x'] (spots x peaks counts)",
                fix="pass the peak count matrix under 'x'",
            )
        if coords is None:
            raise ToolError(
                "missing_spatial",
                "the array form needs data['coords'] (n x 2 coordinates)",
                fix="pass the spot coordinates under 'coords'",
            )
        names = data.get("peaks")
        names = None if names is None else [str(v) for v in names]
        n_vars = 0
        target = None

    rows, cols, data_vals = _coo(matrix)
    shape = getattr(matrix, "shape", None)
    n_spot = int(shape[0]) if shape is not None else int(rows.max()) + 1
    n_vars = n_vars or (int(shape[1]) if shape is not None else int(cols.max()) + 1)
    if rows.size and int(rows.max()) >= n_spot:
        raise ToolError(
            "invalid_data_type",
            f"a non-zero entry names spot {int(rows.max())}, but the matrix has "
            f"{n_spot} rows",
            fix="the matrix's shape and its non-zero rows disagree",
        )
    coords = np.asarray(coords, np.float64)

    if rows.size == 0:
        raise ToolError(
            "no_open_peaks", "the count matrix has no non-zero entries",
            fix="pass a spot x peak count matrix with at least one open peak",
        )
    coords, _ = _prep.spatial_coords(coords, n_spot, "seareg")
    if n_spot < 100:
        raise ToolError(
            "too_few_spots",
            f"{n_spot} spots; the tool's precondition is 100",
            fix="pass a section with at least 100 spots",
        )
    if not np.isfinite(data_vals).all():
        raise ToolError(
            "invalid_data_type", "the count matrix contains NaN or inf",
            fix="drop or impute non-finite counts before calling",
        )
    if data_vals.min() < 0:
        raise ToolError(
            "invalid_data_type", "the count matrix has negative values",
            fix="pass raw non-negative counts",
        )
    return (rows.astype(np.int64), cols.astype(np.int64), data_vals), \
        coords, names, target, n_spot, n_vars


def _coo(matrix):
    """``(row, col, data)`` of a sparse or dense matrix, without importing scipy.

    Duplicates are summed and self-cancelling entries dropped, so the peak
    frequency and the spot degree both count a peak once per spot.
    """
    if hasattr(matrix, "tocoo"):
        coo = matrix.tocoo()
        rows = np.asarray(coo.row, np.int64)
        cols = np.asarray(coo.col, np.int64)
        vals = np.asarray(coo.data, np.float64)
    else:
        dense = np.asarray(matrix)
        if dense.ndim != 2:
            raise ToolError(
                "invalid_data_type",
                f"the count matrix has shape {dense.shape}; expected 2-D",
                fix="pass a spots x peaks matrix",
            )
        rows, cols = np.nonzero(dense)
        vals = np.asarray(dense[rows, cols], np.float64)
    if rows.size:
        keys = rows * (int(cols.max()) + 1) + cols
        order = np.argsort(keys, kind="stable")
        keys, rows, cols, vals = keys[order], rows[order], cols[order], vals[order]
        first = np.r_[True, keys[1:] != keys[:-1]]
        if not first.all():
            summed = np.add.reduceat(vals, np.flatnonzero(first))
            keep = np.flatnonzero(first)
            rows, cols, vals = rows[keep], cols[keep], summed
    keep = vals > 0
    return rows[keep], cols[keep], vals[keep]


def _filter_peaks(counts, names, n_spot, n_vars):
    """The upstream peak filter, and the arrays the sampler reads.

    A peak is kept when its binary cell frequency lies inside the upstream
    window and -- when names are present -- it is a genomic interval. The
    window depends on the section's size, not on a default: 1% at 2,500 spots
    or fewer, 0.5% above.
    """
    rows, cols, _ = counts
    freq = np.bincount(cols, minlength=n_vars)
    ratio = PEAK_RATIO_SMALL if n_spot <= SMALL_SLICE else PEAK_RATIO_LARGE
    low = max(1, int(n_spot * ratio))
    high = int(n_spot * (1 - ratio))
    keep = (freq >= low) & (freq <= high)
    window = {"low": int(low), "high": int(high), "ratio": float(ratio)}

    if names is not None:
        if len(names) != n_vars:
            raise ToolError(
                "invalid_peak_names",
                f"{len(names)} peak names for {n_vars} columns",
                fix="one genomic interval per column, e.g. chr1:100-200",
            )
        genomic = np.array([_interval(v) is not None for v in names], bool)
        if not genomic.any():
            raise ToolError(
                "invalid_peak_names",
                "no column is named as a genomic interval "
                f"(first: {names[:3]!r})",
                fix="name the peaks chr:start-end (or chr-start-end); a gene "
                    "matrix is not the input this tool models",
            )
        keep &= genomic
        window["genomic_names"] = True
    else:
        window["genomic_names"] = False

    index = np.full(n_vars, -1, np.int64)
    index[keep] = np.arange(int(keep.sum()))
    sel = index[cols] >= 0
    rows = rows[sel]
    kept_cols = index[cols[sel]]
    n_peak = int(keep.sum())
    spot_degree = np.bincount(rows, minlength=n_spot).astype(np.float32)
    peak_degree = np.bincount(kept_cols, minlength=n_peak).astype(np.float32)
    return {
        "rows": rows.astype(np.int64),
        "cols": kept_cols.astype(np.int64),
        "n_spot": n_spot,
        "n_peak": n_peak,
        "kept": keep,
        "spot_degree": spot_degree,
        "peak_degree": peak_degree,
        "window": window,
    }, keep


_INTERVAL = re.compile(r"(chr.+?)[:_-](\d+)[_-](\d+)")


def _interval(name):
    """``chr:start-end`` / ``chr-start-end`` / ``chr_start_end``; None otherwise.

    The three spellings are the same interval. Upstream's data bundle writes
    peaks with underscores in ``motifs.h5`` and dashes in ``counts.h5ad``, so a
    regex that accepts one and refuses the other would fail the join for a
    reason that has nothing to do with the biology.
    """
    match = _INTERVAL.fullmatch(str(name))
    if match is None:
        return None
    chrom, start, stop = match.groups()
    return (chrom, int(start), int(stop))


def _motif_edges(motifs, n_vars, keep):
    """Binary peak x motif edges, rows filtered onto the kept peak axis."""
    if motifs is None:
        return None
    if hasattr(motifs, "tocoo"):
        coo = motifs.tocoo()
        rows = np.asarray(coo.row, np.int64)
        cols = np.asarray(coo.col, np.int64)
        n_motif = int(coo.shape[1])
    else:
        dense = np.asarray(motifs)
        if dense.ndim != 2:
            raise ToolError(
                "motif_peak_mismatch",
                f"motifs has shape {dense.shape}; expected peaks x motifs",
                fix="pass a 2-D binary peak x motif matrix",
            )
        rows, cols = np.nonzero(dense)
        n_motif = int(dense.shape[1])
    if rows.size and int(rows.max()) >= n_vars:
        raise ToolError(
            "motif_peak_mismatch",
            f"motif rows go to {int(rows.max())}, but the input has {n_vars} "
            "peaks",
            fix="align the motif rows to the input's peak order")
    if not n_motif:
        raise ToolError(
            "motif_peak_mismatch", "the motif matrix has no columns",
            fix="pass one column per motif, or omit motifs")
    keep_rows = keep[rows] if rows.size else np.zeros(0, bool)
    index = np.full(n_vars, -1, np.int64)
    index[keep] = np.arange(int(keep.sum()))
    return {"rows": index[rows[keep_rows]], "cols": cols[keep_rows],
            "n_motif": n_motif}


def _normalise_edges(src, dst, n):
    """``D^-1/2 A D^-1/2`` for an edge list that is already symmetric.

    The radius graph hands back both directions of every pair, so only the
    degrees are computed here. Building the transpose as well would duplicate
    every edge, double every degree, and halve every weight -- the same product,
    at twice the memory.
    """
    deg = np.bincount(src, minlength=n).astype(np.float32)
    inv = (1.0 / np.sqrt(np.maximum(deg, 1e-8))).astype(np.float32)
    return (src.astype(np.uint32), dst.astype(np.uint32),
            (inv[src] * inv[dst]).astype(np.float32))


def _block_adjacency(rows, cols, n_left, n_right):
    """Symmetric ``D^-1/2 (A + A^T) D^-1/2`` edges between two blocks.

    ``rows`` index the left block (spots, or peaks for the motif block) and are
    already relative to it; ``cols`` index the right block. The result is the
    full edge list over the union of both axes, which is what the engine's
    propagation reads.
    """
    right = cols + n_left
    src = np.concatenate([rows, right])
    dst = np.concatenate([right, rows])
    deg = np.bincount(src, minlength=n_left + n_right).astype(np.float32)
    inv = (1.0 / np.sqrt(np.maximum(deg, 1e-8))).astype(np.float32)
    att = (inv[src] * inv[dst]).astype(np.float32)
    # The right axis width is not recoverable from the edges (a motif with no
    # peak would vanish); callers that need it keep it in the summary.
    return src.astype(np.uint32), dst.astype(np.uint32), att


def _spatial_graph(coords, neighbors, radius):
    """The radius graph the spatial term propagates over, and its statistics."""
    smallest = _graph.nn_min_distance(coords)
    if not np.isfinite(smallest) or smallest <= 0:
        raise ToolError(
            "empty_graph",
            f"the smallest nearest-neighbour distance is {smallest!r}; no "
            "radius separates the spots",
            fix="check the coordinate unit; every spot may sit on one point",
        )
    used = float(radius) if radius is not None else float(neighbors) * smallest
    if used <= 0:
        raise ToolError(
            "implausible_radius", f"radius {used!r} is not positive",
            fix="pass a positive radius in the coordinates' own unit")
    # The authors' rule is a multiple of the *smallest* nearest-neighbour
    # distance, which is a lattice's spacing and an outlier on irregular spots.
    # When it leaves the graph empty the retry is the slice's median spacing,
    # measured here rather than guessed.
    p50 = _graph.nn_spacing(coords)
    retry = {"radius": round(2.0 * p50, 6)} if np.isfinite(p50) and p50 > 0 else None
    src, dst, total = _graph.radius_edges(coords, used)
    if src is None:
        raise ToolError(
            "empty_graph",
            f"radius {used:g} gives {total} directed edges, more than the "
            f"graph's {_graph.EDGE_LIMIT} x spots ceiling",
            fix="lower spatial_neighbors, or pass radius explicitly",
            retry_with={"spatial_neighbors": max(1, int(neighbors) - 1)},
        )
    if total == 0:
        raise ToolError(
            "empty_graph",
            f"radius {used:g} has no neighbours",
            fix="raise spatial_neighbors or pass a larger radius",
            retry_with=retry,
        )
    degree = np.bincount(src, minlength=coords.shape[0]).astype(np.float32)
    median = float(np.median(degree))
    if median < 1:
        raise ToolError(
            "empty_graph",
            f"radius {used:g} ({neighbors} x the smallest spacing "
            f"{smallest:.3g}) leaves a median degree of {median:g}; the "
            f"slice's median nearest-neighbour distance is {p50:.3g}",
            fix="the smallest spacing is an outlier here, so the upstream "
                "multiple is too small; pass radius= or raise spatial_neighbors",
            retry_with=retry,
        )
    adj = _normalise_edges(src, dst, coords.shape[0])
    return adj, degree, {
        "rule": "radius = spatial_neighbors x smallest nearest-neighbour distance"
                if radius is None else "radius supplied",
        "nn_min": round(float(smallest), 6),
        "nn_p50": round(float(p50), 6),
        "radius": round(float(used), 6),
        "edges": int(total),
        "median_degree": round(median, 3),
    }


