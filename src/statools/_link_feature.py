"""Feature-level Link relations: species homolog tables and modality guidance.

Constructors normalize caller input into h5ad-safe params columns and register
the descriptor on one or many AnnData-like objects. STACAME consumes the
species table; STAMO consumes the modality guidance columns.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from statools import _link_store as _store
from statools.errors import ToolError


def _source_scalar(value, where):
    try:
        arr = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ToolError(
            "invalid_parameter", f"{where} is not array-like",
            fix="pass homogeneous 1-D strings or integers") from exc
    if arr.ndim != 1:
        raise ToolError(
            "invalid_parameter",
            f"{where} must be 1-D, got shape {arr.shape}",
            fix="pass homogeneous 1-D strings or integers")
    return arr


def _as_string_array(values, where, *, allow_empty=False) -> np.ndarray:
    arr = _source_scalar(values, where)
    if arr.size == 0 and not allow_empty:
        raise ToolError("invalid_parameter", f"{where} must not be empty",
                        fix=f"pass at least one string for {where}")
    if arr.dtype.kind in "US":
        return arr.astype(str)
    if arr.dtype.kind == "O" and all(isinstance(v, str) for v in arr.tolist()):
        return arr.astype(str)
    raise ToolError(
        "invalid_parameter",
        f"{where} must contain strings, got dtype {arr.dtype}",
        fix="pass feature/entity labels as a 1-D array of strings",
    )


def _as_finite_weights(values, where, *, nonnegative=False) -> np.ndarray:
    arr = _source_scalar(values, where)
    if arr.dtype.kind not in "iuf":
        raise ToolError(
            "invalid_parameter", f"{where} must be numeric, got {arr.dtype}",
            fix="pass a 1-D numeric weight array")
    out = arr.astype(np.float64, copy=False)
    if not np.isfinite(out).all():
        raise ToolError("invalid_parameter", f"{where} contains NaN or inf",
                        fix="pass finite edge weights")
    if nonnegative and np.any(out < 0):
        raise ToolError("invalid_parameter", f"{where} contains a negative weight",
                        fix="pass non-negative edge weights")
    return out


def _normalize_homolog_map(homolog_map) -> dict:
    if not isinstance(homolog_map, Mapping) or not homolog_map:
        raise ToolError(
            "invalid_parameter",
            "species Link needs a non-empty homolog_map mapping",
            fix="pass homolog_map={'human': [...], 'mouse': [...]} with one "
                "gene-name column per species")
    out, width = {}, None
    for species, genes in homolog_map.items():
        if not isinstance(species, str) or not species:
            raise ToolError(
                "invalid_parameter",
                f"homolog_map key {species!r} must be a non-empty string",
                fix="key the table by species name, e.g. 'human'")
        arr = _as_string_array(genes, f"homolog_map[{species!r}]")
        if width is None:
            width = int(arr.size)
        elif int(arr.size) != width:
            raise ToolError(
                "invalid_parameter",
                f"homolog_map columns differ in length: {species!r} has "
                f"{arr.size}, expected {width}",
                fix="give every species the same number of homolog rows")
        out[species] = arr
    return out


def _column_guidance(entries, where):
    """Validate already-columnar guidance and return normalized columns."""
    allowed = {"source", "target", "weights", "signs"}
    extra = sorted(set(entries) - allowed)
    if extra:
        raise ToolError(
            "invalid_parameter",
            f"guidance has unknown key(s) {extra}",
            fix="guidance columns are source, target, optional weights, signs")
    if "source" not in entries or "target" not in entries:
        raise ToolError(
            "invalid_parameter",
            "a guidance column mapping needs 'source' and 'target'",
            fix="pass {'source': labels, 'target': labels, ...} or an edge "
                "sequence [(u, v, weight, sign), ...]")
    source = _as_string_array(entries["source"], f"{where}.source")
    target = _as_string_array(entries["target"], f"{where}.target")
    if source.size != target.size:
        raise ToolError(
            "invalid_parameter",
            f"{where}.source and {where}.target differ in length "
            f"({source.size} vs {target.size})",
            fix="give one target label per source label")
    weights = (np.ones(source.size, np.float64) if "weights" not in entries
               else _as_finite_weights(entries["weights"], f"{where}.weights",
                                       nonnegative=True))
    if weights.size != source.size:
        raise ToolError(
            "invalid_parameter",
            f"{where}.weights has {weights.size} entries for {source.size} edges",
            fix="give one weight per edge or omit weights")
    if "signs" in entries:
        signs = _source_scalar(entries["signs"], f"{where}.signs")
        if signs.dtype.kind not in "iu" or signs.size != source.size:
            raise ToolError(
                "invalid_parameter",
                f"{where}.signs must be {source.size} integer +1/-1 entries",
                fix="give one sign (+1 or -1) per edge or omit signs")
        signs = signs.astype(np.int64)
    else:
        signs = np.ones(source.size, np.int64)
    if not np.isin(signs, (-1, 1)).all():
        raise ToolError("invalid_parameter", f"{where}.signs must be +1 or -1",
                        fix="use sign +1 or -1 for each edge")
    return {"source": source, "target": target,
            "weights": weights, "signs": signs}


def _guidance_from_rows(rows, where="guidance") -> dict:
    if isinstance(rows, (str, bytes)):
        raise ToolError(
            "invalid_parameter", f"{where} must be an edge sequence, not a string",
            fix="pass [(u, v[, weight[, sign]]), ...]")
    try:
        rows = list(rows)
    except TypeError as exc:
        raise ToolError(
            "invalid_parameter",
            f"{where} is {type(rows).__name__}; expected an edge sequence",
            fix="pass [(u, v[, weight[, sign]]), ...]") from exc
    if not rows:
        raise ToolError("invalid_parameter", f"{where} has no edges",
                        fix="pass at least one feature-to-feature edge")
    source, target, weights, signs = [], [], [], []
    for edge in rows:
        try:
            parts = list(edge)
        except TypeError as exc:
            raise ToolError(
                "invalid_parameter", f"guidance edge {edge!r} is not a sequence",
                fix="pass (u, v[, weight[, sign]]) per edge") from exc
        if len(parts) not in (2, 3, 4):
            raise ToolError(
                "invalid_parameter",
                f"guidance edge {edge!r} has {len(parts)} entries; expected 2, 3 or 4",
                fix="pass (u, v), (u, v, weight) or (u, v, weight, sign)")
        u, v = parts[0], parts[1]
        if not isinstance(u, (str, np.str_)) or not isinstance(v, (str, np.str_)):
            raise ToolError(
                "invalid_parameter",
                f"guidance endpoints {u!r}, {v!r} must be feature labels",
                fix="modality Links store string feature labels; pass integer "
                    "positional guidance directly to stamo instead")
        try:
            weight = 1.0 if len(parts) < 3 else float(parts[2])
            sign = 1 if len(parts) < 4 else int(parts[3])
        except (TypeError, ValueError) as exc:
            raise ToolError(
                "invalid_parameter",
                f"guidance edge {edge!r} has a non-numeric weight or sign",
                fix="pass a number for weight and +1/-1 for sign") from exc
        if not np.isfinite(weight) or weight < 0:
            raise ToolError(
                "invalid_parameter",
                f"guidance edge {edge!r} has weight {weight!r}; must be finite "
                "and non-negative",
                fix="pass a non-negative edge weight, or omit it for 1.0")
        if sign not in (-1, 1):
            raise ToolError(
                "invalid_parameter",
                f"guidance edge {edge!r} has sign {sign!r}; use +1 or -1",
                fix="pass sign +1 or -1")
        source.append(str(u))
        target.append(str(v))
        weights.append(weight)
        signs.append(sign)
    return {"source": np.asarray(source, dtype=str),
            "target": np.asarray(target, dtype=str),
            "weights": np.asarray(weights, dtype=np.float64),
            "signs": np.asarray(signs, dtype=np.int64)}


def _normalize_guidance(guidance) -> dict:
    if isinstance(guidance, Mapping):
        if "source" in guidance or "target" in guidance:
            return _column_guidance(guidance, "guidance")
        if "edges" in guidance:
            extra = set(guidance) - {"edges"}
            if extra:
                raise ToolError(
                    "invalid_parameter",
                    f"guidance has unknown key(s) {sorted(extra)}",
                    fix="pass {'edges': [(u, v, weight, sign), ...]}")
            return _guidance_from_rows(guidance["edges"], "guidance")
        raise ToolError(
            "invalid_parameter",
            "a guidance dict needs 'source'/'target' columns or 'edges'",
            fix="pass {'source': [...], 'target': [...]} or "
                "{'edges': [(u, v, weight, sign), ...]}")
    return _guidance_from_rows(guidance, "guidance")


def register_species(objects, homolog_map, key_added=None) -> dict:
    """Validate a homolog table and register it on every object."""
    key = _store._key_for("species", key_added)
    table = _normalize_homolog_map(homolog_map)
    descriptor = {
        "key": key,
        "link_type": "species",
        "source": {"entity": "var"},
        "target": {"entity": "var"},
        "params": {"homolog_map": table},
        "producer": "probe",
    }
    _store.add_link_many(objects, descriptor, key)
    return descriptor


def register_modality(objects, guidance, key_added=None) -> dict:
    """Validate guidance edges and register them on every modality object."""
    key = _store._key_for("modality", key_added)
    columns = _normalize_guidance(guidance)
    descriptor = {
        "key": key,
        "link_type": "modality",
        "source": {"entity": "var"},
        "target": {"entity": "var"},
        "params": {"guidance": columns},
        "producer": "probe",
    }
    _store.add_link_many(objects, descriptor, key)
    return descriptor
