"""Chunked coordinate geometry: nearest-neighbour spacing and radius edges.

Two tools build a radius graph from ``obsm['spatial']`` and both must do it the
same way -- the same chunk size, the same treatment of a spot as its own
neighbour, the same refusal when the coordinates collapse onto one point. The
helpers lived in ``stagate`` until SEAREG needed them; a second copy is how two
tools start disagreeing about what "the graph" is.

Everything here is numpy and O(n) memory: the pairwise pass is O(n^2) work but
never materialises the n x n matrix, because a full tissue at 100k spots would
be 80 GB.
"""
from __future__ import annotations

import numpy as np

from statools.errors import ToolError

# One chunk of the pairwise-distance pass is at most this large. The radius
# graph is O(n^2) work but must stay O(n) memory.
CHUNK_BYTES = 64 << 20

# A radius this dense is refused before its edge list is materialised. The
# admissible median degree is 30, so anything at 64 directed edges per spot is
# already outside the window by a wide margin.
EDGE_LIMIT = 64


def pairwise_chunk(coords, start, stop):
    """Squared distances from ``coords[start:stop]`` to every spot.

    The expanded form (|a|^2 + |b|^2 - 2 a.b) costs one chunk x n temporary
    instead of the chunk x n x 2 a broadcast difference would allocate.
    """
    sq = (coords * coords).sum(axis=1)
    d2 = sq[start:stop, None] + sq[None, :] - 2.0 * (coords[start:stop] @ coords.T)
    # the expansion can round a zero distance slightly negative
    np.maximum(d2, 0.0, out=d2)
    return d2


def chunk_rows(n):
    # 16 bytes per element: the matmul result and the squared-distance array
    # are both alive at once, so the budget is two float64 temporaries.
    return max(1, min(n, int(CHUNK_BYTES / (16 * max(n, 1)))))


def nn_spacing(coords):
    """Median nearest-neighbour distance, measured on this slice.

    Chunked for the same reason the graph is: the quantity is a median of n
    rows of an n-column distance matrix, not the matrix.
    """
    n = coords.shape[0]
    best = np.full(n, np.inf)
    for start in range(0, n, chunk_rows(n)):
        stop = min(start + chunk_rows(n), n)
        d2 = pairwise_chunk(coords, start, stop)
        rows = np.arange(stop - start)
        d2[rows, np.arange(start, stop)] = np.inf  # a spot is not its own neighbour
        best[start:stop] = d2.min(axis=1)
    return float(np.median(np.sqrt(best)))


def nn_min_distance(coords):
    """The smallest nearest-neighbour distance over the slice.

    SEAREG's spatial graph is a radius graph at ``K`` times *this* number
    (``graph.py`` in the upstream), not at a multiple of the median: the radius
    is chosen per slice by its densest spot. Zero or non-finite means the
    coordinates are degenerate and no radius separates them.
    """
    n = coords.shape[0]
    best = np.full(n, np.inf)
    for start in range(0, n, chunk_rows(n)):
        stop = min(start + chunk_rows(n), n)
        d2 = pairwise_chunk(coords, start, stop)
        rows = np.arange(stop - start)
        d2[rows, np.arange(start, stop)] = np.inf
        best[start:stop] = d2.min(axis=1)
    return float(np.min(np.sqrt(best)))


def radius_edges(coords, radius):
    """Directed neighbour edges ``i -> j`` for ``0 < |i - j| <= radius``.

    Every pair appears in both directions, as ``radius_neighbors`` does for a
    symmetric metric; self-loops are added by the caller, not here, so the
    degree statistics describe actual neighbours.
    """
    n = coords.shape[0]
    r2 = float(radius) ** 2
    limit = max(EDGE_LIMIT * n, 1_000_000)
    src, dst = [], []
    total = 0
    for start in range(0, n, chunk_rows(n)):
        stop = min(start + chunk_rows(n), n)
        d2 = pairwise_chunk(coords, start, stop)
        ii, jj = np.nonzero(d2 <= r2)
        keep = ii + start != jj
        ii = ii[keep] + start
        jj = jj[keep]
        total += ii.size
        if total > limit:
            return None, None, total
        src.append(ii.astype(np.uint32))
        dst.append(jj.astype(np.uint32))
    return np.concatenate(src), np.concatenate(dst), total


def resolve_radius(coords, radius):
    """``(radius, nn_p50_or_None)``; None derives it from the measured spacing."""
    if radius is not None:
        return max(1, int(radius)), None
    p50 = nn_spacing(coords)
    if not np.isfinite(p50) or p50 <= 0:
        return 0, p50
    # ~2x the median spacing: the card's measured window is 1.1-3x, with 2x in
    # the aim [1.5, 2.5]; the truncation matches the product's int cast.
    return max(1, min(1000, round(2.0 * p50))), p50


def require_radius(coords, radius):
    """``resolve_radius``, but a degenerate spacing is an error rather than 0.

    A caller that cannot fall back reads this: ``stagate`` and ``stacame``
    both drew a radius from the slice, and both must refuse the same way. The
    rule (2x the median spacing, clamped) stays in one place; only the
    policy differs, so the policy is the second function, not a second copy.
    """
    r, p50 = resolve_radius(coords, radius)
    if r:
        return r, p50
    raise ToolError(
        "implausible_radius",
        f"nearest-neighbour spacing is {p50!r}; no radius can be derived "
        "because the spots coincide or the coordinates are degenerate",
        fix="supply coordinates in the slice's own unit, or pass radius "
            "explicitly if the spots really sit on one point",
    )
