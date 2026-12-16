"""Link descriptors stored on an AnnData-like object (ADR 0013).

A geometry-reconstructible spatial Link stores parameters and a source
descriptor, never the edge matrix by default: the shared ``spatial_graph``
constructor derives the same relation on demand. ``st.link(..., precompute=True)``
may opt into storing that CSR with a coordinate content digest for reuse across
calls and h5ad persistence. Explicit relations (slice/reference/image/learned)
store edges in the same plain dict + numpy format; species and modality Links
store their feature tables in ``params``. Relation construction and validation
live in ``_link_relations``, storage in ``_link_store``; this module owns the
shared spatial graph, precomputed-edge consumption, and ``edges_for``.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

from statools import _graph
from statools import _link_explicit as _explicit
from statools import _link_feature as _feature
from statools import _link_store as _store
from statools import _link_validate as _validate
from statools.errors import ToolError

# Re-exported storage/relation helpers keep the existing internal import path.
links_of = _store.links_of
assert_h5ad_safe = _store.assert_h5ad_safe
_coords_of = _store._coords_of
_coords_digest = _store._coords_digest
_n_obs = _store._n_obs
_entity_ids = _store._entity_ids
_frame_of = _store._frame_of
_same = _store._same
add_link = _store.add_link
add_link_many = _store.add_link_many
_validate_edges = _validate._validate_edges
_csr_from_pairs = _validate._csr_from_pairs
validate_link = _validate.validate_link
register_species = _feature.register_species
register_modality = _feature.register_modality
register_relation = _explicit.register_relation
SUPPORTED_LINK_TYPES = _validate.SUPPORTED_LINK_TYPES
EXPLICIT_LINK_TYPES = _validate.EXPLICIT_LINK_TYPES
FEATURE_LINK_TYPES = _validate.FEATURE_LINK_TYPES

#: Precomputed CSRs active for the current method call: (coords_digest, radius,
#: edges). Context-local so no hidden per-object "current Link" state exists.
_ACTIVE_PRECOMPUTED: ContextVar[tuple] = ContextVar(
    "statools_precomputed_links", default=())


def _graph_from_csr(edges, n):
    """Rebuild the shared spatial graph tuple from a stored CSR exactly.

    The CSR preserves per-row edge order; non-loop edges come out row-major
    and self-loops are appended at the end, matching ``spatial_graph``'s
    original ordering bit for bit.
    """
    indptr = edges["indptr"]
    indices = edges["indices"]
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
    loops = rows == indices
    if not np.array_equal(rows[loops], np.arange(n, dtype=np.int64)):
        raise ToolError(
            "stale_link",
            "stored spatial CSR must contain one self-loop per row",
            fix="rebuild the Link with statools.link(data, precompute=True)",
        )
    nonloop = ~loops
    src = rows[nonloop]
    dst = indices[nonloop]
    degree = np.bincount(src, minlength=n)
    median_degree = float(np.median(degree))
    if src.size == 0 or not (2 <= median_degree <= 30):
        raise ToolError(
            "stale_link",
            "stored spatial CSR is outside the median-degree window",
            fix="rebuild the Link with statools.link(data, precompute=True)",
        )
    loops_idx = np.arange(n, dtype=np.int64)
    return (np.concatenate([src, loops_idx]).astype(np.uint32),
            np.concatenate([dst, loops_idx]).astype(np.uint32),
            degree, median_degree)


def spatial_graph(coords, params, *, where="this slice", retry_cast=int):
    """Build the shared ``G + I`` spatial graph for the radius-graph methods.

    ``params`` is a mapping with ``radius`` (or a bare radius); a None radius
    is derived from the slice spacing. Returns ``(src, dst, degree,
    median_degree)`` and refuses outside the shared median-degree window with
    a measured retry radius. When a precomputed Link CSR for the same
    coordinates and radius is active (see ``use_precomputed``), the graph is
    reconstructed from that CSR instead of running the pairwise search.
    """
    if isinstance(params, Mapping):
        if "radius" not in params:
            raise ToolError(
                "stale_link", "spatial Link has no radius parameter",
                fix="rebuild the Link with statools.link(data, radius=...)")
        radius = params["radius"]
    else:
        radius = params
    coords = np.asarray(coords, np.float64)
    if radius is None:
        radius, _ = _graph.require_radius(coords, None)
    n = coords.shape[0]
    entries = _ACTIVE_PRECOMPUTED.get()
    if entries:
        digest = _coords_digest(coords)
        wanted = float(radius)
        for entry_digest, entry_radius, edges in entries:
            if entry_digest == digest and entry_radius == wanted:
                return _graph_from_csr(edges, n)
    src, dst, total = _graph.radius_edges(coords, radius)
    if src is None:
        return _graph.refuse_graph(coords, radius, float(total) / n, True,
                                   total, where=where, retry_cast=retry_cast)
    degree = np.bincount(src, minlength=n)
    median_degree = float(np.median(degree))
    if total == 0 or not (2 <= median_degree <= 30):
        return _graph.refuse_graph(coords, radius, median_degree, False, total,
                                   where=where, retry_cast=retry_cast)
    loops = np.arange(n, dtype=np.uint32)
    src = np.concatenate([src, loops])
    dst = np.concatenate([dst, loops])
    return src, dst, degree, median_degree


def precomputed_entries(objs, resolutions_by):
    """Collect active precomputed spatial CSRs for one verb call."""
    entries = []
    for name, obj in objs.items():
        resolutions = resolutions_by.get(name, {})
        res = resolutions.get("spatial")
        if not res:
            continue
        link = links_of(obj).get(res["key"])
        if not isinstance(link, Mapping) or "edges" not in link \
                or link.get("link_type") != "spatial":
            continue
        source = link.get("source")
        params = link.get("params")
        if not isinstance(source, Mapping) or not isinstance(params, Mapping):
            continue
        radius = params.get("radius")
        if radius is None or not isinstance(source.get("key"), str):
            continue
        coords = _store._coords_of(obj, source["key"])
        entries.append((_store._coords_digest(coords), float(radius),
                        link["edges"]))
    return tuple(entries)


@contextmanager
def use_precomputed(entries):
    """Expose precomputed spatial CSRs to ``spatial_graph`` for one call."""
    token = _ACTIVE_PRECOMPUTED.set(tuple(entries or ()))
    try:
        yield
    finally:
        _ACTIVE_PRECOMPUTED.reset(token)


def register_spatial(data, *, spatial_key="spatial", radius=None,
                     key_added=None, precompute=False) -> dict:
    """Register a spatial Link descriptor and optionally its CSR edges."""
    if not isinstance(spatial_key, str) or not spatial_key:
        raise ToolError("invalid_parameter",
                        "spatial_key must be a non-empty string",
                        fix="pass spatial_key='spatial' or your obsm key")
    if not isinstance(precompute, (bool, np.bool_)):
        raise ToolError("invalid_parameter",
                        f"precompute={precompute!r} must be a bool",
                        fix="pass precompute=True or False (default False)")
    coords = _coords_of(data, spatial_key)
    n = _n_obs(data)
    if n is None or coords.shape[0] != n:
        raise ToolError(
            "missing_spatial",
            f"coordinates have {coords.shape[0]} rows for {n} observations",
            fix="pass one coordinate row per observation",
        )
    if radius is None:
        radius_used, _ = _graph.require_radius(coords, None)
    else:
        if (isinstance(radius, (bool, np.bool_))
                or not isinstance(radius, (int, float, np.integer,
                                           np.floating))
                or not np.isfinite(float(radius))
                or float(radius) <= 0):
            raise ToolError("invalid_parameter",
                            f"radius={radius!r} must be a positive number",
                            fix="pass radius as a positive coordinate-unit "
                                "number or omit it to derive it from the "
                                "slice spacing")
        radius_used = (int(radius) if isinstance(radius, (int, np.integer))
                       else float(radius))
    key = "spatial" if key_added is None else key_added
    if not isinstance(key, str) or not key.strip():
        raise ToolError("invalid_parameter",
                        "key_added must be a non-empty string",
                        fix="pass key_added as a non-empty string or omit it")
    descriptor = {
        "key": key,
        "link_type": "spatial",
        "source": {
            "ids": _entity_ids(data, n),
            "frame": _frame_of(data),
            "key": spatial_key,
        },
        "target": {"same": True},
        "params": {"radius": radius_used},
        "producer": "geometry",
    }
    if precompute:
        src, dst, _degree, _median = spatial_graph(coords,
                                                   {"radius": radius_used})
        descriptor["edges"] = _csr_from_pairs(src, dst, n)
        descriptor["source"]["coords_digest"] = _coords_digest(coords)
    add_link(data, descriptor, key)
    return descriptor


def edges_for(data, key):
    """Return the CSR edges for a Link, built on demand or read from it.

    A descriptor-only geometry Link is rebuilt through ``spatial_graph``. A
    precomputed spatial Link returns its stored CSR, and stored pairs convert
    to row-major CSR; the shapes reflect any cross-object target.
    """
    table = links_of(data)
    if key not in table:
        raise ToolError(
            "missing_link", f"no Link {key!r} is registered",
            fix="register it with statools.link(data, ...)",
            retry_with={"link_type": "spatial"},
        )
    link = table[key]
    validate_link(data, link, key=key)
    n = _n_obs(data)
    if "edges" in link:
        edges = link["edges"]
        if edges["kind"] == "csr":
            return dict(edges)
        n_target = _validate._target_size(link.get("target"), n,
                                     link.get("link_type", "spatial"))
        return _csr_from_pairs(edges["source_idx"], edges["target_idx"], n,
                               edges.get("weights"), n_target=n_target)
    if link.get("link_type") == "spatial":
        source = link["source"]
        coords = _coords_of(data, source["key"])
        src, dst, _degree, _median = spatial_graph(
            coords, link.get("params", {}))
        return _csr_from_pairs(src, dst, n)
    raise ToolError(
        "unsupported_input",
        f"Link {key!r} of type {link.get('link_type')!r} has no graph edges",
        fix="use a spatial or explicit-edge Link; feature Links carry tables "
            "or guidance in params",
    )


def suggest_link(data, link_type: str = "spatial") -> dict:
    """Data-derived default parameters for a missing Link refusal."""
    out = {"link_type": link_type}
    if link_type != "spatial":
        return out
    obsm = getattr(data, "obsm", None)
    if obsm is None:
        return out
    key = "spatial" if "spatial" in obsm else None
    if key is None:
        try:
            candidates = sorted(
                k for k in obsm if np.asarray(obsm[k]).ndim == 2)
        except Exception:  # noqa: BLE001
            candidates = []
        key = candidates[0] if candidates else None
    if key is None:
        return out
    out["spatial_key"] = key
    try:
        coords = np.asarray(obsm[key], dtype=np.float64)
        radius, _ = _graph.require_radius(coords, None)
        out["radius"] = int(radius)
    except (TypeError, ValueError, ToolError):
        pass
    return out
