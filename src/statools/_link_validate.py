"""Validation of stored Link descriptors and edge tables.

Shared by ``_links.edges_for`` and the relation modules; a stored Link that no
longer matches its object's entities, frame, coordinates or edge shapes raises
``stale_link`` with a rebuild hint.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from statools import _link_store as _store
from statools.errors import ToolError

SUPPORTED_LINK_TYPES = (
    "spatial", "slice", "species", "modality", "reference", "image", "learned")
EXPLICIT_LINK_TYPES = ("slice", "reference", "image", "learned")
FEATURE_LINK_TYPES = ("species", "modality")


def _stale(message, link_type):
    return ToolError(
        "stale_link", message,
        fix="rebuild the Link with statools.link(...) or pass an existing "
            "links=...",
        retry_with={"link_type": link_type},
    )


def _is_str_array(arr) -> bool:
    if not isinstance(arr, np.ndarray) or arr.ndim != 1:
        return False
    if arr.dtype.kind in "US":
        return True
    if arr.dtype.kind == "O":
        return all(isinstance(v, str) for v in arr.tolist())
    return False


def _is_int_array(arr) -> bool:
    return (isinstance(arr, np.ndarray) and arr.ndim == 1
            and arr.dtype.kind in "iu")


def _is_num_array(arr) -> bool:
    return (isinstance(arr, np.ndarray) and arr.ndim == 1
            and arr.dtype.kind in "iuf")


def _csr_from_pairs(src, dst, n_source, weights=None, *, n_target=None):
    """Build a CSR preserving each row's original edge order.

    Sorting is stable by source only (not by destination): kernels group
    edges with a stable sort, so this keeps a spatial graph's original
    per-row order and lets ``edges_for`` round-trip it.
    """
    src = np.asarray(src, np.int64)
    dst = np.asarray(dst, np.int64)
    if n_target is None:
        n_target = n_source
    order = np.argsort(src, kind="stable") if src.size else np.arange(0, dtype=np.int64)
    counts = np.bincount(src, minlength=n_source)
    indptr = np.zeros(n_source + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    out = {
        "kind": "csr",
        "indptr": indptr,
        "indices": dst[order].astype(np.int64, copy=False),
        "shape": np.array([n_source, n_target], dtype=np.int64),
        "directed": True,
    }
    if weights is not None:
        out["weights"] = np.asarray(weights)[order]
    return out


def _validate_edges(edges, n_source, n_target, link_type):
    if not isinstance(edges, Mapping):
        raise _stale("Link edges must be a mapping", link_type)
    kind = edges.get("kind")
    if kind == "csr":
        if n_source != n_target:
            raise _stale("cross-object Link edges must use pairs, not CSR",
                         link_type)
        indptr = edges.get("indptr")
        indices = edges.get("indices")
        shape = edges.get("shape")
        if (not isinstance(indptr, np.ndarray) or indptr.dtype != np.int64
                or indptr.ndim != 1 or indptr.shape[0] != n_source + 1):
            raise _stale("CSR indptr must be int64 with n_obs + 1 entries",
                         link_type)
        if (not isinstance(indices, np.ndarray)
                or indices.dtype != np.int64 or indices.ndim != 1):
            raise _stale("CSR indices must be a 1-D int64 array", link_type)
        if (not isinstance(shape, np.ndarray) or shape.dtype != np.int64
                or not np.array_equal(
                    shape, np.array([n_source, n_target], np.int64))):
            raise _stale("CSR shape must be int64 [n_source, n_target]",
                         link_type)
        if not isinstance(edges.get("directed"), (bool, np.bool_)):
            raise _stale("CSR directed must be a bool", link_type)
        if indptr[0] != 0 or indptr[-1] != indices.size \
                or np.any(np.diff(indptr) < 0):
            raise _stale("CSR indptr does not match indices", link_type)
        if indices.size and (int(indices.min()) < 0
                             or int(indices.max()) >= n_target):
            raise _stale("CSR indices fall outside [0, n_target)", link_type)
        weights = edges.get("weights")
        if weights is not None and (
                not isinstance(weights, np.ndarray) or weights.ndim != 1
                or weights.shape[0] != indices.shape[0]
                or weights.dtype.kind not in "iuf"):
            raise _stale("CSR weights do not match indices", link_type)
        return
    if kind == "pairs":
        src = edges.get("source_idx")
        dst = edges.get("target_idx")
        for name, arr, bound in (("source_idx", src, n_source),
                                 ("target_idx", dst, n_target)):
            if (not isinstance(arr, np.ndarray) or arr.dtype != np.int64
                    or arr.ndim != 1):
                raise _stale(f"pair {name} must be a 1-D int64 array",
                             link_type)
            if arr.size and (int(arr.min()) < 0 or int(arr.max()) >= bound):
                raise _stale(f"pair {name} falls outside [0, {bound})",
                             link_type)
        if src.shape[0] != dst.shape[0]:
            raise _stale("pair source_idx and target_idx differ in length",
                         link_type)
        weights = edges.get("weights")
        if weights is not None and (
                not isinstance(weights, np.ndarray) or weights.ndim != 1
                or weights.shape[0] != src.shape[0]
                or weights.dtype.kind not in "iuf"):
            raise _stale("pair weights do not match the pair arrays", link_type)
        return
    raise _stale(f"unknown edges kind {kind!r}", link_type)


def _validate_homolog(params, link_type):
    if not isinstance(params, Mapping):
        raise _stale("species Link params must be a mapping", link_type)
    table = params.get("homolog_map")
    if not isinstance(table, Mapping) or not table:
        raise _stale("species Link has no homolog_map", link_type)
    width = None
    for species, genes in table.items():
        if not isinstance(species, str) or not species or not _is_str_array(genes) \
                or genes.size == 0:
            raise _stale("species Link homolog_map is malformed", link_type)
        if width is None:
            width = int(genes.size)
        elif int(genes.size) != width:
            raise _stale("species Link homolog_map columns differ in length",
                         link_type)


def _validate_guidance(params, link_type):
    if not isinstance(params, Mapping):
        raise _stale("modality Link params must be a mapping", link_type)
    cols = params.get("guidance")
    if not isinstance(cols, Mapping):
        raise _stale("modality Link has no guidance columns", link_type)
    source, target = cols.get("source"), cols.get("target")
    if not _is_str_array(source) or not _is_str_array(target) \
            or source.size == 0 or source.size != target.size:
        raise _stale("modality Link guidance source/target are malformed",
                     link_type)
    weights = cols.get("weights")
    if weights is not None and (not _is_num_array(weights)
                                or weights.size != source.size):
        raise _stale("modality Link guidance weights are malformed", link_type)
    signs = cols.get("signs")
    if signs is not None and (not _is_int_array(signs)
                              or signs.size != source.size):
        raise _stale("modality Link guidance signs are malformed", link_type)


def _target_size(target, n, link_type):
    if not isinstance(target, Mapping):
        raise _stale("Link has no target descriptor", link_type)
    same = target.get("same")
    if same is True:
        return n
    if same is False:
        ids = target.get("ids")
        if not isinstance(ids, np.ndarray):
            ids = np.asarray(ids) if ids is not None else None
        if ids is None or ids.ndim != 1 or not isinstance(
                target.get("object"), str) or not target.get("object"):
            raise _stale("cross-object Link target needs ids and an object id",
                         link_type)
        return int(ids.shape[0])
    raise _stale("Link target must declare same=True or a target id array",
                 link_type)


def validate_link(data, link, key=None) -> None:
    """Check a Link still matches the object's entities and frame."""
    if not isinstance(link, Mapping):
        raise _stale("Link descriptor is not a mapping", "spatial")
    link_type = link.get("link_type", "spatial")
    if link_type not in SUPPORTED_LINK_TYPES:
        raise _stale(f"unknown link_type {link_type!r}", str(link_type))
    source = link.get("source")
    if not isinstance(source, Mapping):
        raise _stale("Link has no source descriptor", link_type)
    if link_type in FEATURE_LINK_TYPES:
        if source.get("entity") != "var":
            raise _stale("feature Link source must declare entity='var'",
                         link_type)
        target = link.get("target")
        if not isinstance(target, Mapping) or target.get("entity") != "var":
            raise _stale("feature Link target must declare entity='var'",
                         link_type)
        params = link.get("params")
        if link_type == "species":
            _validate_homolog(params, link_type)
        else:
            _validate_guidance(params, link_type)
        return

    ids = source.get("ids")
    if not isinstance(ids, np.ndarray):
        ids = np.asarray(ids) if ids is not None else None
    if ids is None or ids.ndim != 1:
        raise _stale("Link source ids must be a 1-D array", link_type)
    n = _store._n_obs(data)
    if n is None or ids.shape[0] != n:
        raise _stale(
            f"Link source has {ids.shape[0]} ids for {n} observations",
            link_type)
    if not np.array_equal(ids, _store._entity_ids(data, n)):
        raise _stale("Link source entity ids no longer match the object",
                     link_type)
    if source.get("frame") != _store._frame_of(data):
        raise _stale("Link coordinate frame no longer matches the object",
                     link_type)
    spatial_key = source.get("key")
    coords = None
    if link_type == "spatial" or isinstance(spatial_key, str):
        obsm = getattr(data, "obsm", None)
        if not isinstance(spatial_key, str) or obsm is None \
                or spatial_key not in obsm:
            raise _stale("Link coordinate source key is missing from obsm",
                         link_type)
        coords = np.asarray(obsm[spatial_key], dtype=np.float64)
        if coords.ndim != 2 or coords.shape[0] != n or coords.shape[1] < 2:
            raise _stale("Link coordinate source no longer has n_obs xy rows",
                         link_type)
    n_target = _target_size(link.get("target"), n, link_type)
    if link_type == "spatial":
        if "edges" in link:
            digest = source.get("coords_digest")
            if not isinstance(digest, str) or not digest:
                raise _stale(
                    "a spatial Link with stored edges needs source.coords_digest",
                    link_type)
            if digest != _store._coords_digest(coords):
                raise _stale(
                    "Link stored edges were built for different coordinates",
                    link_type)
            edges = link["edges"]
            _validate_edges(edges, n, n, link_type)
            if edges.get("kind") != "csr":
                raise _stale("stored spatial edges must be CSR", link_type)
            rows = np.repeat(np.arange(n, dtype=np.int64),
                             np.diff(edges["indptr"]))
            loops = rows == edges["indices"]
            if not np.array_equal(rows[loops], np.arange(n, dtype=np.int64)):
                raise _stale(
                    "stored spatial CSR must contain one self-loop per row",
                    link_type)
            degree = np.bincount(rows[~loops], minlength=n)
            median = float(np.median(degree))
            if rows[~loops].size == 0 or not (2 <= median <= 30):
                raise _stale(
                    "stored spatial CSR is outside the median-degree window",
                    link_type)
        return
    if "edges" not in link:
        raise _stale(f"{link_type} Link requires stored edges", link_type)
    _validate_edges(link["edges"], n, n_target, link_type)
