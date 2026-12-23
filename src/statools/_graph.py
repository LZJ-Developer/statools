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

    Subtract before squaring so a distant origin cannot erase local spacing.
    Accumulate one axis at a time to keep the two-buffer chunk budget.
    """
    coords = np.asarray(coords, dtype=np.float64)
    block = coords[start:stop]
    d2 = np.zeros((len(block), len(coords)), dtype=np.float64)
    delta = np.empty_like(d2)
    for axis in range(coords.shape[1]):
        np.subtract(block[:, axis, None], coords[None, :, axis], out=delta)
        np.square(delta, out=delta)
        d2 += delta
    return d2


def chunk_rows(n):
    # Squared distances and a single axis of differences, both float64.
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


def landed_radius(coords, radius, median_degree, p50, *, hi=1000):
    """A radius whose measured median degree is inside [2, 30].

    Degree grows roughly with r^2, so ``r * sqrt(6 / degree)`` aims at six
    neighbours -- the Visium hex lattice -- and each following probe corrects
    with the degree just measured. Every candidate is verified by building the
    graph, because a retry that fails the same check is worse than no retry.

    ``hi`` bounds the candidate in the slice's coordinate unit. It was 1000 in
    six of the seven copies and 2000 in stavelo's, which also returned the
    value as a float while the others returned an int; the retry is what an
    agent re-calls with, so the same diagnosis has to give the same parameter.
    """
    target, lo = 6.0, 1
    n = coords.shape[0]
    cand = int(np.clip(round(radius * np.sqrt(target / max(median_degree, 0.25))),
                       lo, hi))
    measured = median_degree
    for _ in range(4):
        src, _, _ = radius_edges(coords, cand)
        if src is None:  # still far too dense
            measured = float(EDGE_LIMIT)
            nxt = int(np.clip(round(cand * np.sqrt(target / measured)), lo, hi))
        else:
            measured = float(np.median(np.bincount(src, minlength=n)))
            if 2 <= measured <= 30:
                return cand
            nxt = int(np.clip(round(cand * np.sqrt(target / max(measured, 0.25))),
                              lo, hi))
        if nxt == cand:
            break
        cand = nxt
    return int(np.clip(round(2.0 * p50), lo, hi))


def refuse_graph(coords, radius, median_degree, overflow, total, *,
                 where="this slice", retry_cast=int):
    """Refuse a radius whose graph is empty or too dense, with a retry.

    The diagnosis is one function because it is one diagnosis: every tool that
    builds a radius graph had its own copy of this block, and stavelo's had
    already drifted (a different clamp, a float retry). ``where`` is the only
    per-tool part -- stamapper reads a reference block as well as a section.
    ``retry_cast`` follows the caller's own parameter type: an int radius
    (stagate) and a float one (stavelo) are both legitimately int and float,
    and the retry has to be admissible to the same signature.
    """
    p50 = nn_spacing(coords)
    if not np.isfinite(p50) or p50 <= 0:
        raise ToolError(
            "empty_graph",
            f"radius {radius} gives median degree {median_degree:g} and the "
            "spots coincide, so no radius separates them",
            fix="check the coordinate unit; every spot sits on one point",
        )
    retry = landed_radius(coords, radius, median_degree, p50)
    detail = (f"more than {total} directed edges" if overflow
              else f"median degree {median_degree:g}")
    raise ToolError(
        "empty_graph",
        f"radius {radius} gives {detail} on {where}; the admissible window "
        "is [2, 30]",
        fix="pass radius in retry_with: it is derived from this slice's "
            f"measured nearest-neighbour spacing (nn_p50 {p50:.4g})",
        retry_with={"radius": retry_cast(retry)},
    )
