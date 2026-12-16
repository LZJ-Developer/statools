"""Storage and single-object validation helpers for Link descriptors.

Links live under ``uns['statools']['links']`` as plain dicts + numpy arrays
that survive an h5ad round trip. This module owns reading that table, the
h5ad-safe value check, object identity/coordinate helpers, and atomic key
registration; relation constructors and validation live in
``_link_relations`` and spatial graph construction in ``_links``.
"""
from __future__ import annotations

import hashlib
from collections.abc import Mapping

import numpy as np

from statools.errors import ToolError

_H5AD_KINDS = "biufUS"
_H5AD_FIX = ("store Link values as strings, numeric/bool scalars, homogeneous "
             "numpy arrays, or nested dicts; omit optional fields instead of "
             "using None")


def links_of(data) -> dict:
    """The object's Link table, or an empty dict; never mutates."""
    uns = getattr(data, "uns", None)
    if uns is None:
        return {}
    try:
        meta = uns.get("statools")
    except Exception:  # noqa: BLE001 - an odd uns is treated as no links
        return {}
    if not isinstance(meta, Mapping):
        return {}
    try:
        links = meta.get("links")
    except Exception:  # noqa: BLE001
        return {}
    return links if isinstance(links, Mapping) else {}


def assert_h5ad_safe(value, where: str = "link") -> None:
    """Reject values an h5ad writer cannot serialize as plain uns data."""
    if value is None:
        raise ToolError("invalid_parameter",
                        f"{where}: None is not h5ad-serializable",
                        fix=_H5AD_FIX)
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ToolError("invalid_parameter",
                                f"{where}: dict key {key!r} must be a string",
                                fix=_H5AD_FIX)
            assert_h5ad_safe(item, f"{where}.{key}")
        return
    if isinstance(value, str):
        return
    if isinstance(value, (bool, np.bool_)):
        return
    if isinstance(value, (int, np.integer, float, np.floating)):
        return
    if isinstance(value, np.ndarray):
        if value.dtype.kind in _H5AD_KINDS:
            return
        raise ToolError("invalid_parameter",
                        f"{where}: array dtype {value.dtype} is not "
                        "numeric, bool or string",
                        fix=_H5AD_FIX)
    raise ToolError(
        "invalid_parameter",
        f"{where}: {type(value).__name__} is not h5ad-serializable "
        "(use numpy arrays, not Python lists/tuples)",
        fix=_H5AD_FIX,
    )


def _coords_of(data, spatial_key):
    obsm = getattr(data, "obsm", None)
    if obsm is None or spatial_key not in obsm:
        available = []
        if obsm is not None:
            available = sorted(
                k for k in obsm if np.asarray(obsm[k]).ndim == 2)
        raise ToolError(
            "missing_spatial",
            f"obsm has no {spatial_key!r} entry; found {available or 'none'}",
            fix="store the spot coordinates in obsm['spatial'], or pass "
                "spatial_key with the key that holds them",
            retry_with={"spatial_key": available[0]} if available else None,
        )
    coords = np.asarray(obsm[spatial_key], dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] < 2:
        raise ToolError(
            "missing_spatial",
            f"coordinates under {spatial_key!r} have shape {coords.shape}; "
            "expected (n_obs, >=2)",
            fix="pass one x/y (or x/y/z) row per observation",
        )
    if not np.isfinite(coords).all():
        raise ToolError(
            "missing_spatial",
            "coordinates contain NaN or inf",
            fix="drop or impute missing coordinates before linking",
        )
    return coords


def _coords_digest(coords) -> str:
    """A content fingerprint for stored geometry edges (not a parse gate)."""
    arr = np.ascontiguousarray(np.asarray(coords, dtype="<f8"))
    h = hashlib.blake2b(digest_size=16)
    h.update(repr(tuple(int(v) for v in arr.shape)).encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()


def _n_obs(data):
    n = getattr(data, "n_obs", None)
    if n is not None:
        return int(n)
    obs = getattr(data, "obs", None)
    if obs is None:
        return None
    try:
        return len(obs)
    except TypeError:
        return None


def _entity_ids(data, n):
    names = getattr(data, "obs_names", None)
    if names is None:
        return np.arange(n, dtype=np.int64)
    arr = np.asarray(names)
    if arr.ndim != 1 or arr.shape[0] != n:
        raise ToolError(
            "invalid_parameter",
            f"obs_names has shape {arr.shape} for {n} observations",
            fix="provide one obs_names entry per observation",
        )
    if arr.dtype.kind in "OUS":
        return arr.astype(str)
    if arr.dtype.kind in "biu":
        return arr.astype(np.int64)
    return arr


def _frame_of(data) -> str:
    return str(getattr(data, "frame", "global"))


def _same(a, b) -> bool:
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if set(a) != set(b):
            return False
        return all(_same(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return False
    try:
        return bool(a == b)
    except Exception:  # noqa: BLE001 - unequal exotic values are not equal
        return False


def _key_for(link_type: str, key_added) -> str:
    key = link_type if key_added is None else key_added
    if not isinstance(key, str) or not key.strip():
        raise ToolError("invalid_parameter",
                        "key_added must be a non-empty string",
                        fix="pass key_added as a non-empty string or omit it")
    return key


def _prepare(descriptor, key) -> dict:
    if not isinstance(key, str) or not key.strip():
        raise ToolError("invalid_parameter",
                        "Link key must be a non-empty string",
                        fix="pass a non-empty key or key_added")
    if not isinstance(descriptor, Mapping):
        raise ToolError("invalid_parameter",
                        "Link descriptor must be a mapping",
                        fix="build the descriptor as a dict")
    desc = dict(descriptor)
    if "key" in desc and desc["key"] != key:
        raise ToolError("invalid_parameter",
                        f"descriptor key {desc['key']!r} disagrees with {key!r}",
                        fix="make descriptor['key'] equal the storage key")
    desc["key"] = key
    assert_h5ad_safe(desc)
    return desc


def _key_exists(key):
    return ToolError(
        "link_key_exists",
        f"Link {key!r} is already registered with different content",
        fix="choose a new Link key or pass key_added=",
        retry_with={"key_added": f"{key}_2"},
    )


def _precheck_add(data, desc, key) -> None:
    uns = getattr(data, "uns", None)
    if uns is None:
        raise ToolError(
            "unsupported_input",
            "the object has no uns mapping for Links",
            fix="pass an AnnData-like object with obs/obsm/layers/uns")
    try:
        meta = uns.get("statools")
    except Exception:  # noqa: BLE001
        meta = None
    links = meta.get("links") if isinstance(meta, Mapping) else None
    if not isinstance(links, Mapping):
        return
    existing = links.get(key)
    if existing is not None and not _same(existing, desc):
        raise _key_exists(key)


def add_link(data, descriptor, key) -> str:
    """Validate and write one Link under ``uns['statools']['links'][key]``."""
    desc = _prepare(descriptor, key)
    _precheck_add(data, desc, key)
    uns = data.uns
    meta = uns.get("statools")
    meta = dict(meta) if isinstance(meta, Mapping) else {}
    old_links = meta.get("links")
    links = dict(old_links) if isinstance(old_links, Mapping) else {}
    links[key] = desc
    meta["links"] = links
    uns["statools"] = meta
    return key


def add_link_many(objects: Mapping, descriptor, key) -> str:
    """Register one descriptor on every object, prevalidating all of them.

    A conflict or missing ``uns`` on any object is refused before the first
    write, so a mapping input never ends up partially tagged.
    """
    desc = _prepare(descriptor, key)
    items = list(objects.items())
    if not items:
        raise ToolError("unsupported_input",
                        "st.link needs at least one object",
                        fix="pass an AnnData-like object or a non-empty mapping")
    for _name, obj in items:
        _precheck_add(obj, desc, key)
    for _name, obj in items:
        add_link(obj, desc, key)
    return key
