"""Host-side helpers for :mod:`statools.stamo` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools import _graph
from statools.errors import ToolError


# ---------------------------------------------------------------- graph
def _radius_value(radius, name):
    """The radius for one modality: a number, a dict's entry, or None."""
    if radius is None:
        return None
    if isinstance(radius, dict):
        value = radius.get(name, radius.get(str(name)))
        if value is None:
            return None
    else:
        value = radius
    if isinstance(value, (int, float, np.integer, np.floating)) \
            and not isinstance(value, bool):
        value = float(value)
        if np.isfinite(value) and value > 0.0:
            return value
        raise ToolError(
            "implausible_radius",
            f"radius={value!r} for modality {name!r}; it must be finite and "
            "positive",
            fix="pass a positive radius in the slice's coordinate units, or "
                "None to derive it from the measured spacing",
            retry_with={"radius": None},
        )
    raise ToolError(
        "invalid_data_type",
        f"radius={radius!r} is neither a number nor a dict keyed by modality",
        fix="pass a number, {'RNA': 1.3, 'CT': 1.3}, or None",
    )


def _resolve_radius(coords, radius):
    """``(radius, nn_p50_or_None)``; None derives it from the measured spacing.

    STAMO's radii are fractional -- the tutorial's ``rad_cutoff`` is 1.3 -- so a
    caller-supplied radius keeps its float; everything else, including the
    refusal when the spacing is degenerate, is `_graph`'s one rule.
    """
    if radius is not None:
        return max(1e-9, float(radius)), None
    return _graph.require_radius(coords, None)


def _build_graph(coords, radius):
    """Build and validate the radius graph, or raise ``empty_graph`` with one.

    The retry value is measured on this slice by building graphs at candidate
    radii, not copied from a constant. Self-loops are appended, as upstream's
    ``Cal_Spatial_Net`` adds ``G + I`` after printing the neighbour count: a
    spot whose only evidence is its own expression still has a definition.
    """
    n = coords.shape[0]
    radius_used, p50 = _resolve_radius(coords, radius)
    src, dst, total = _graph.radius_edges(coords, radius_used)
    if src is None:
        return _graph.refuse_graph(coords, radius_used, float(total) / n, True,
                                   total)
    degree = np.bincount(src, minlength=n)
    median_degree = float(np.median(degree))
    if total == 0 or not (2 <= median_degree <= 30):
        return _graph.refuse_graph(coords, radius_used, median_degree, False,
                                   total)
    loops = np.arange(n, dtype=np.int64)
    return {"radius": float(radius_used), "nn_p50": p50,
            "src": np.concatenate([src.astype(np.int64), loops]),
            "dst": np.concatenate([dst.astype(np.int64), loops]),
            "degree": degree, "median_degree": median_degree,
            "neighbour_edges": int(total), "self_loops": int(n)}


def _adjacency(graph, n):
    """The dense (n, n) adjacency the collate reads, self-loops included."""
    adj = np.zeros((n, n), np.float32)
    adj[graph["src"], graph["dst"]] = 1.0
    np.fill_diagonal(adj, 1.0)
    return adj


def _graph_summary(graph):
    return {"radius": float(graph["radius"]),
            "edges": int(graph["src"].size),
            "neighbour_edges": int(graph["neighbour_edges"]),
            "self_loops": int(graph["self_loops"]),
            "median_degree": float(graph["median_degree"]),
            "isolated_spots": int((graph["degree"] == 0).sum()),
            "nn_p50": (None if graph["nn_p50"] is None
                       else round(float(graph["nn_p50"]), 6))}


