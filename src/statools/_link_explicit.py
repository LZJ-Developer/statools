"""Explicit-edge Link relations: slice, reference, image and learned.

Caller endpoints (labels or row indices) are normalized into same-object CSR
or source/target pairs; cross-object targets also carry target ids and an
object identifier. The stored dicts contain only h5ad-safe values.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from statools import _link_feature as _feature
from statools import _link_store as _store
from statools import _link_validate as _validate
from statools.errors import ToolError


def _as_target_ids(values) -> np.ndarray:
    arr = _feature._source_scalar(values, "target_ids")
    if arr.size == 0:
        raise ToolError("invalid_parameter", "target_ids must not be empty",
                        fix="pass one target entity id per target row")
    if arr.dtype.kind in "US":
        return arr.astype(str)
    if arr.dtype.kind in "iu":
        return arr.astype(np.int64)
    if arr.dtype.kind == "O" and all(isinstance(v, str) for v in arr.tolist()):
        return arr.astype(str)
    raise ToolError(
        "invalid_parameter",
        f"target_ids must be strings or integers, got dtype {arr.dtype}",
        fix="pass a 1-D array of target entity ids")


def _target_descriptor(data, target_ids, target_object, n):
    source_ids = _store._entity_ids(data, n)
    if target_ids is None:
        if target_object is not None:
            raise ToolError(
                "invalid_parameter",
                "target_object is only valid together with target_ids",
                fix="omit target_object for a same-object Link, or pass "
                    "target_ids with the target object's id")
        return source_ids, {"same": True}, n, source_ids
    if not isinstance(target_object, str) or not target_object.strip():
        raise ToolError(
            "invalid_parameter",
            "a cross-object Link needs a non-empty target_object identifier",
            fix="pass target_object='reference' (or another stable id) with target_ids")
    ids = _as_target_ids(target_ids)
    return (source_ids,
            {"same": False, "ids": ids, "object": target_object},
            int(ids.size), ids)


class _EndpointSpace:
    """Resolve integer positions or string labels to 0-based row indices."""

    def __init__(self, ids, n, where):
        self.n = n
        self.where = where
        self._labels = {str(v): i
                        for i, v in enumerate(np.asarray(ids).tolist())}

    def scalar(self, value):
        if isinstance(value, (str, np.str_)):
            key = str(value)
            if key not in self._labels:
                raise ToolError(
                    "invalid_parameter",
                    f"{self.where}: label {key!r} is not in the entity ids",
                    fix="use a label present on the source/target object or "
                        "an integer row index")
            return self._labels[key]
        if isinstance(value, (int, np.integer)) and not isinstance(
                value, (bool, np.bool_)):
            idx = int(value)
            if 0 <= idx < self.n:
                return idx
            raise ToolError(
                "invalid_parameter",
                f"{self.where}: index {idx} is outside 0..{self.n - 1}",
                fix="use an in-range row index or an entity label")
        raise ToolError(
            "invalid_parameter",
            f"{self.where}: endpoint {value!r} is neither a label nor an index",
            fix="use entity labels or integer row indices")

    def array(self, values, where):
        if isinstance(values, np.ndarray):
            arr = values
            if arr.ndim != 1:
                raise ToolError(
                    "invalid_parameter",
                    f"{where} must be 1-D, got shape {arr.shape}",
                    fix="pass one endpoint per edge")
            if arr.size == 0:
                return np.zeros(0, np.int64)
            if arr.dtype.kind in "iu":
                return self._indices(arr.astype(np.int64), where)
            if arr.dtype.kind in "US":
                labels = arr.astype(str).tolist()
            elif arr.dtype.kind == "O":
                labels = arr.tolist()
                if not all(isinstance(v, str) for v in labels):
                    raise ToolError(
                        "invalid_parameter",
                        f"{where} mixes labels and non-strings",
                        fix="pass all string labels or all integer indices")
            else:
                raise ToolError(
                    "invalid_parameter",
                    f"{where} has dtype {arr.dtype}",
                    fix="pass all string labels or all integer indices")
            return self._labels_for(labels, where)
        try:
            items = list(values)
        except TypeError as exc:
            raise ToolError(
                "invalid_parameter", f"{where} must be array-like",
                fix="pass one endpoint per edge") from exc
        if not items:
            return np.zeros(0, np.int64)
        if all(isinstance(v, (str, np.str_)) for v in items):
            return self._labels_for([str(v) for v in items], where)
        if all(isinstance(v, (int, np.integer))
               and not isinstance(v, (bool, np.bool_)) for v in items):
            return self._indices(np.asarray(items, np.int64), where)
        raise ToolError(
            "invalid_parameter",
            f"{where} mixes labels, indices or other values",
            fix="pass all string labels or all integer indices")

    def _indices(self, idx, where):
        if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= self.n):
            raise ToolError(
                "invalid_parameter",
                f"{where} indices fall outside 0..{self.n - 1}",
                fix="use in-range row indices or entity labels")
        return idx

    def _labels_for(self, labels, where):
        out = np.empty(len(labels), np.int64)
        for pos, label in enumerate(labels):
            if label not in self._labels:
                raise ToolError(
                    "invalid_parameter",
                    f"{where}: label {label!r} is not in the entity ids",
                    fix="use labels present on the source/target object or "
                        "integer row indices")
            out[pos] = self._labels[label]
        return out


def _normalize_explicit_edges(data, edges, src_space, dst_space, n_src, n_dst,
                              link_type):
    """Return ``(edges_dict, edge_count)`` with int64 endpoint arrays."""
    if isinstance(edges, Mapping):
        if "kind" in edges:
            kind = edges.get("kind")
            if kind == "csr":
                if n_src != n_dst:
                    raise ToolError(
                        "invalid_parameter",
                        "cross-object Link edges must use pairs, not CSR",
                        fix="pass {'source': labels, 'target': labels} or a "
                            "pairs mapping")
                out = {
                    "kind": "csr",
                    "indptr": np.array(edges.get("indptr"), dtype=np.int64,
                                       copy=True) if isinstance(
                        edges.get("indptr"), np.ndarray) else edges.get("indptr"),
                    "indices": np.array(edges.get("indices"), dtype=np.int64,
                                        copy=True) if isinstance(
                        edges.get("indices"), np.ndarray) else edges.get("indices"),
                    "shape": edges.get("shape"),
                    "directed": edges.get("directed"),
                }
                if "weights" in edges and edges["weights"] is not None:
                    out["weights"] = edges["weights"]
                try:
                    _validate._validate_edges(out, n_src, n_dst, link_type)
                except ToolError as exc:
                    raise ToolError("invalid_parameter", f"invalid edges: {exc.message}",
                                    fix=exc.fix) from None
                out["directed"] = bool(out["directed"])
                if out["indices"] is not None:
                    out["indices"] = out["indices"].copy()
                out["indptr"] = out["indptr"].copy()
                out["shape"] = np.array(out["shape"], dtype=np.int64, copy=True)
                if "weights" in out and isinstance(out["weights"], np.ndarray):
                    out["weights"] = out["weights"].copy()
                count = int(out["indices"].size) if isinstance(
                    out["indices"], np.ndarray) else 0
                if count == 0:
                    raise ToolError("invalid_parameter", "edges must not be empty",
                                    fix="store at least one edge in the Link")
                return out, count
            if kind == "pairs":
                out = {"kind": "pairs"}
                for name in ("source_idx", "target_idx"):
                    val = edges.get(name)
                    if not isinstance(val, np.ndarray):
                        raise ToolError(
                            "invalid_parameter",
                            f"pair {name} must be a numpy int64 array",
                            fix="build the pairs with np.asarray(..., np.int64)")
                    out[name] = np.array(val, dtype=np.int64, copy=True)
                if "weights" in edges and edges["weights"] is not None:
                    if not isinstance(edges["weights"], np.ndarray):
                        raise ToolError(
                            "invalid_parameter",
                            "pair weights must be a numpy numeric array",
                            fix="pass weights as np.asarray(weights)")
                    out["weights"] = edges["weights"].copy()
                try:
                    _validate._validate_edges(out, n_src, n_dst, link_type)
                except ToolError as exc:
                    raise ToolError("invalid_parameter", f"invalid edges: {exc.message}",
                                    fix=exc.fix) from None
                if out["source_idx"].size == 0:
                    raise ToolError("invalid_parameter", "edges must not be empty",
                                    fix="store at least one edge in the Link")
                return out, int(out["source_idx"].size)
            raise ToolError(
                "invalid_parameter",
                f"unknown edges kind {kind!r}",
                fix="use kind='csr' or kind='pairs'")
        if "source" in edges or "target" in edges:
            if "source" not in edges or "target" not in edges:
                raise ToolError(
                    "invalid_parameter",
                    "an edges mapping needs both source and target endpoints",
                    fix="pass {'source': labels, 'target': labels, 'weights': ...}")
            extra = set(edges) - {"source", "target", "weights"}
            if extra:
                raise ToolError(
                    "invalid_parameter",
                    f"edges mapping has unknown key(s) {sorted(extra)}",
                    fix="columnar edges accept source, target and optional weights")
            src = src_space.array(edges["source"], "edges.source")
            dst = dst_space.array(edges["target"], "edges.target")
            if src.size != dst.size:
                raise ToolError(
                    "invalid_parameter",
                    f"edges.source has {src.size} entries for {dst.size} targets",
                    fix="give one target per source endpoint")
            weights = None
            if "weights" in edges and edges["weights"] is not None:
                weights = _feature._as_finite_weights(edges["weights"], "edges.weights")
                if weights.size != src.size:
                    raise ToolError(
                        "invalid_parameter",
                        f"edges.weights has {weights.size} entries for "
                        f"{src.size} edges",
                        fix="give one weight per edge or omit weights")
            if src.size == 0:
                raise ToolError("invalid_parameter", "edges must not be empty",
                                fix="store at least one edge in the Link")
            out = {"kind": "pairs", "source_idx": src.astype(np.int64),
                   "target_idx": dst.astype(np.int64)}
            if weights is not None:
                out["weights"] = weights
            return out, int(src.size)
        raise ToolError(
            "invalid_parameter",
            "edges mapping must have 'kind' or 'source'/'target' columns",
            fix="pass a list of (source, target[, weight]) pairs or "
                "{'source': ..., 'target': ..., 'weights': ...}")
    if isinstance(edges, (str, bytes)):
        raise ToolError("invalid_parameter", "edges must be a pair sequence",
                        fix="pass [(source, target[, weight]), ...]")
    try:
        rows = list(edges)
    except TypeError as exc:
        raise ToolError(
            "invalid_parameter",
            f"edges is {type(edges).__name__}; expected a pair sequence",
            fix="pass [(source, target[, weight]), ...]") from exc
    if not rows:
        raise ToolError("invalid_parameter", "edges must not be empty",
                        fix="store at least one edge in the Link")
    src, dst, weights, any_weight = [], [], [], False
    for edge in rows:
        try:
            parts = list(edge)
        except TypeError as exc:
            raise ToolError(
                "invalid_parameter", f"edge {edge!r} is not a sequence",
                fix="pass (source, target) or (source, target, weight)") from exc
        if len(parts) not in (2, 3):
            raise ToolError(
                "invalid_parameter",
                f"edge {edge!r} has {len(parts)} entries; expected 2 or 3",
                fix="pass (source, target) or (source, target, weight); use a "
                    "modality Link for signed feature guidance")
        src.append(src_space.scalar(parts[0]))
        dst.append(dst_space.scalar(parts[1]))
        if len(parts) == 3:
            any_weight = True
            try:
                weight = float(parts[2])
            except (TypeError, ValueError) as exc:
                raise ToolError(
                    "invalid_parameter",
                    f"edge {edge!r} has a non-numeric weight",
                    fix="pass a numeric edge weight") from exc
            if not np.isfinite(weight):
                raise ToolError(
                    "invalid_parameter", f"edge {edge!r} has a non-finite weight",
                    fix="pass finite edge weights")
        else:
            weight = 1.0
        weights.append(weight)
    out = {"kind": "pairs",
           "source_idx": np.asarray(src, dtype=np.int64),
           "target_idx": np.asarray(dst, dtype=np.int64)}
    if any_weight:
        out["weights"] = np.asarray(weights, dtype=np.float64)
    return out, len(src)


def register_relation(data, link_type, edges, *, target_ids=None,
                      target_object=None, key_added=None) -> dict:
    """Register an explicit-edge Link (slice/reference/image/learned)."""
    if link_type not in _validate.EXPLICIT_LINK_TYPES:
        raise ToolError(
            "invalid_parameter",
            f"register_relation cannot build link_type {link_type!r}",
            fix="use st.link(link_type=...) with a supported Link type")
    source_ids = _store._entity_ids(data, _store._n_obs(data))
    n_src = int(source_ids.shape[0])
    _src_ids, target_desc, n_dst, dst_ids = _target_descriptor(
        data, target_ids, target_object, n_src)
    src_space = _EndpointSpace(source_ids, n_src, "edges.source")
    dst_space = _EndpointSpace(dst_ids, n_dst, "edges.target")
    norm_edges, _count = _normalize_explicit_edges(
        data, edges, src_space, dst_space, n_src, n_dst, link_type)
    key = _store._key_for(link_type, key_added)
    descriptor = {
        "key": key,
        "link_type": link_type,
        "source": {"ids": source_ids, "frame": _store._frame_of(data)},
        "target": target_desc,
        "producer": "probe",
        "edges": norm_edges,
    }
    _store.add_link(data, descriptor, key)
    return descriptor
