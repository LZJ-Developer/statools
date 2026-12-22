"""Host-side input, parameter and Link validation for the four verbs (ADR 0013).

The facade keeps this boundary separate from dispatch and commit: verbs accept
AnnData-like objects (or a mapping of them for multi-object methods), check the
method parameters against the method's own signature-derived schema, and resolve
each object's spatial Link before any device work starts.
"""
from __future__ import annotations

import inspect
from collections.abc import Mapping
from typing import Any

import numpy as np

from statools import _links, _methods, _resolve, _staging
from statools._registry import TOOLS
from statools.errors import ToolError


def is_adata(value):
    return not isinstance(value, dict) and all(
        hasattr(value, attr) for attr in ("obs", "obsm", "layers", "X"))


def require_adata(data):
    """Verbs take an AnnData-like object; dict arrays belong to methods."""
    if not is_adata(data):
        raise ToolError(
            "unsupported_input",
            f"verbs take an AnnData-like object, got {type(data).__name__}",
            fix="pass an object with obs/obsm/layers/X; dict input stays on "
                "the fourteen method entry points",
        )
    return data


def positional_inputs(fn):
    return tuple(
        p.name for p in inspect.signature(fn).parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                      inspect.Parameter.POSITIONAL_OR_KEYWORD))


def _schema_params(method: str) -> dict[str, dict]:
    spec = TOOLS.get(method)
    if spec is None:
        raise RuntimeError(f"method {method!r} is not a registered tool")
    return {p["name"]: p for p in spec["params"]}


def input_plan(fn, data, method):
    """Wrap the caller's object(s); multi-object methods take a mapping."""
    inputs = positional_inputs(fn)
    schema = _schema_params(method)
    if len(inputs) == 1 and inputs[0] == "data" \
            and schema.get("data", {}).get("type") != "dict":
        require_adata(data)
        return ("single", {"data": data},
                {"data": _staging.StagingAnnData(data)}, inputs)
    if len(inputs) == 1:
        if (not isinstance(data, Mapping) or not data
                or not all(is_adata(value) for value in data.values())):
            raise ToolError(
                "unsupported_input",
                f"{method} takes a mapping of name -> AnnData-like objects, "
                f"got {type(data).__name__}",
                fix="pass a dict of AnnData-like objects; dicts of arrays stay "
                    "on the direct method entry point",
            )
        reals = dict(data)
        proxies = {name: _staging.StagingAnnData(value)
                   for name, value in data.items()}
        return ("mapping", reals, proxies, None)
    if (not isinstance(data, Mapping) or set(data) != set(inputs)
            or not all(is_adata(data[name]) for name in inputs)):
        names = " and ".join(repr(name) for name in inputs)
        raise ToolError(
            "unsupported_input",
            f"{method} takes a mapping with keys {names} of AnnData-like "
            f"objects, got {type(data).__name__}",
            fix=f"pass {{{', '.join(repr(name) + ': ' + name + '_object' for name in inputs)}}}",
        )
    reals = {name: data[name] for name in inputs}
    proxies = {name: _staging.StagingAnnData(data[name]) for name in inputs}
    return "multi", reals, proxies, inputs


def _type_ok(name: str, entry: dict, value) -> bool:
    if callable(value):
        return True
    allowed = [part.strip() for part in entry.get("type", "any").split("|")]
    open_type = any(kind in allowed for kind in ("any", "Any", "typing.Any"))
    if value is None:
        return "None" in allowed or open_type
    for kind in allowed:
        if kind in ("any", "Any", "typing.Any"):
            return True
        if kind == "int" and isinstance(value, (int, np.integer)) \
                and not isinstance(value, (bool, np.bool_)):
            return True
        if kind == "float" and isinstance(value, (int, float, np.integer,
                                                  np.floating)) \
                and not isinstance(value, (bool, np.bool_)):
            return True
        if kind == "str" and isinstance(value, str):
            return True
        if kind == "bool" and isinstance(value, (bool, np.bool_)):
            return True
    known = {"int", "float", "str", "bool", "any", "None"}
    return not any(part in known for part in allowed)


def optional_link_args(spec) -> set[str]:
    return {name for mapping in getattr(spec, "optional_links", {}).values()
            for name in mapping}


def validate_params(spec, method: str, params: dict, link_arg_names: set[str],
                    data_arg_names: set[str]):
    """Reject unknown, missing or out-of-contract method parameters."""
    schema = _schema_params(method)
    optional_names = optional_link_args(spec)
    link_types = ", ".join(spec.link_inputs) or "spatial"
    for name in params:
        if name in link_arg_names:
            raise ToolError(
                "invalid_parameter",
                f"{name!r} is set by the Link, not by the verb",
                fix=f"call statools.link(data, link_type='{link_types}', "
                    f"{name}=...) first, or pass links= and omit {name!r}",
            )
        if name not in schema or name in data_arg_names:
            legal = sorted(n for n in schema
                           if n not in data_arg_names
                           and n not in link_arg_names)
            raise ToolError(
                "invalid_parameter",
                f"unknown parameter {name!r} for method {method!r}",
                fix=f"legal parameters for {method}: {', '.join(legal) or '(none)'}",
            )
    for name, entry in schema.items():
        if name in ("method",) or name in data_arg_names \
                or name in link_arg_names or name in optional_names:
            continue
        if entry.get("required") and name not in params:
            raise ToolError(
                "invalid_parameter",
                f"method {method!r} requires parameter {name!r}",
                fix=f"pass {name}=...",
            )
    for name, value in params.items():
        entry = schema[name]
        if not _type_ok(name, entry, value):
            raise ToolError(
                "invalid_parameter",
                f"{name}={value!r} is not {entry.get('type')}",
                fix=f"pass {name} as {entry.get('type')}",
            )
        choices = entry.get("enum")
        if choices and not callable(value) and value not in choices:
            raise ToolError(
                "invalid_parameter",
                f"{name}={value!r} is not one of {choices}",
                fix=f"pass {name} in {list(choices)}",
                retry_with=({name: entry["default"]}
                            if entry.get("default") in choices else {}),
            )
        if isinstance(value, (int, float, np.integer, np.floating)) \
                and not isinstance(value, (bool, np.bool_)):
            ge, le = entry.get("ge"), entry.get("le")
            if ge is not None and value < ge:
                raise ToolError(
                    "invalid_parameter",
                    f"{name}={value!r} is below {ge}",
                    fix=f"pass {name} >= {ge}",
                    retry_with=({name: entry["default"]}
                                if entry.get("default") is not None else {}),
                )
            if le is not None and value > le:
                raise ToolError(
                    "invalid_parameter",
                    f"{name}={value!r} is above {le}",
                    fix=f"pass {name} <= {le}",
                    retry_with=({name: entry["default"]}
                                if entry.get("default") is not None else {}),
                )


def _for_object(exc, name):
    """Re-wrap a Link refusal with the mapping key that failed."""
    message = f"object {name!r}: {exc.message}"
    if exc.code == "missing_link":
        return ToolError("missing_link", message, fix=exc.fix,
                         retry_with=exc.retry_with)
    if exc.code == "ambiguous_link":
        return ToolError("ambiguous_link", message, fix=exc.fix,
                         retry_with=exc.retry_with)
    if exc.code == "stale_link":
        return ToolError("stale_link", message, fix=exc.fix,
                         retry_with=exc.retry_with)
    if exc.code == "invalid_parameter":
        return ToolError("invalid_parameter", message, fix=exc.fix,
                         retry_with=exc.retry_with)
    return exc


def _optional_explicit(links, link_type, spec):
    if isinstance(links, Mapping):
        return links.get(link_type)
    if isinstance(links, str) and not spec.link_inputs \
            and len(getattr(spec, "optional_links", {})) == 1:
        return links
    return None


def resolve_links_for(objs, spec, links, provided=None):
    """Resolve and validate the method's Links on each caller object.

    Required ``link_inputs`` must resolve for every object.  For
    ``optional_links`` an explicitly passed method kwarg wins and skips the
    Link; otherwise a compatible Link supplies it, and a missing Link is
    tolerated only when the method parameter has a default.
    """
    provided = set(provided or ())
    schema = _schema_params(spec.method)
    kwargs_by = {}
    resolutions_by = {}
    for name, obj in objs.items():
        table = _links.links_of(obj)
        resolutions = {}
        kwargs = {}
        try:
            for link_type in spec.link_inputs:
                resolution = _resolve.resolve_link(
                    table, link_type, explicit=links,
                    retry_with=lambda obj=obj, kind=link_type: _links.suggest_link(obj, kind))
                key = resolution["key"]
                link = table[key]
                _links.validate_link(obj, link, key=key)
                resolutions[link_type] = resolution
                kwargs.update(_methods.link_arguments(spec, link_type, link))
            for link_type, mapping in getattr(spec, "optional_links", {}).items():
                if mapping and set(mapping) <= provided:
                    continue
                explicit = _optional_explicit(links, link_type, spec)
                try:
                    resolution = _resolve.resolve_link(
                        table, link_type, explicit=explicit,
                        retry_with=lambda obj=obj, kind=link_type: _links.suggest_link(obj, kind))
                except ToolError as exc:
                    if exc.code != "missing_link" or explicit is not None:
                        raise
                    required = [kw for kw in mapping if kw not in provided
                                and schema.get(kw, {}).get("required")]
                    if not required:
                        continue
                    names = ", ".join(required)
                    raise ToolError(
                        "missing_link",
                        f"method {spec.method!r} needs {names!r} but no "
                        f"{link_type!r} Link is registered",
                        fix=f"pass {names}=... explicitly or call "
                            f"statools.link(data, link_type='{link_type}', ...)",
                        retry_with={"link_type": link_type},
                    ) from None
                key = resolution["key"]
                link = table[key]
                _links.validate_link(obj, link, key=key)
                resolutions[link_type] = resolution
                kwargs.update(_methods.link_arguments(spec, link_type, link))
        except ToolError as exc:
            if len(objs) == 1:
                raise
            raise _for_object(exc, name) from None
        kwargs_by[name] = kwargs
        resolutions_by[name] = resolutions
    if len(kwargs_by) <= 1:
        kwargs = next(iter(kwargs_by.values()), {})
        return kwargs, resolutions_by
    names = list(kwargs_by)
    merged = {}
    keys = sorted({key for kw in kwargs_by.values() for key in kw})
    for key in keys:
        values = {name: kwargs_by[name][key] for name in names}
        first = values[names[0]]
        if all(_links._same(first, values[name]) for name in names[1:]):
            merged[key] = first
        elif key == "radius":
            merged[key] = values
        else:
            raise ToolError(
                "invalid_parameter",
                f"Link input {key!r} differs across objects: {values}",
                fix=f"register Links with the same {key} on every object",
            )
    return merged, resolutions_by


# ------------------------------------------------------------ st.link helpers
def _reject_link_params(link_type, present, allowed):
    extra = sorted(set(present) - set(allowed))
    if extra:
        raise ToolError(
            "invalid_parameter",
            f"unknown Link parameter(s) {extra} for link_type {link_type!r}",
            fix=f"allowed parameters for {link_type}: {', '.join(allowed)}",
        )


def _link_objects(data, link_type, *, allow_mapping):
    if is_adata(data):
        return {"data": data}, data
    if allow_mapping and isinstance(data, Mapping) and data \
            and all(is_adata(v) for v in data.values()):
        return dict(data), data
    if isinstance(data, Mapping):
        raise ToolError(
            "unsupported_input",
            f"link_type {link_type!r} takes an AnnData-like object"
            + (", or a mapping of name -> AnnData-like objects" if allow_mapping
               else ""),
            fix="pass an object with obs/obsm/layers/X"
                + (" (or a mapping for multi-object feature Links)"
                   if allow_mapping else ""),
        )
    require_adata(data)
    raise AssertionError("unreachable")


def register_link(data, link_type, key_added, *, radius=None,
                  spatial_key="spatial", precompute=False, homolog_map=None,
                  guidance=None, edges=None, target_ids=None,
                  target_object=None, extra=None) -> Any:
    """Validate and register one Link from the public ``st.link`` arguments."""
    extra = dict(extra or {})
    if extra:
        raise ToolError(
            "invalid_parameter",
            f"unknown Link parameter(s) {sorted(extra)}",
            fix="pass the parameters documented for this link_type",
        )
    if link_type not in _links.SUPPORTED_LINK_TYPES:
        raise ToolError(
            "invalid_parameter",
            f"link_type {link_type!r} is not available",
            fix="supported link types: "
                + ", ".join(_links.SUPPORTED_LINK_TYPES),
        )
    if key_added is not None and (
            not isinstance(key_added, str) or not key_added.strip()):
        raise ToolError("invalid_parameter",
                        "key_added must be a non-empty string",
                        fix="pass key_added as a non-empty string or omit it")
    if not isinstance(spatial_key, str) or not spatial_key:
        raise ToolError("invalid_parameter",
                        "spatial_key must be a non-empty string",
                        fix="pass spatial_key='spatial' or your obsm key")
    if not isinstance(precompute, (bool, np.bool_)):
        raise ToolError("invalid_parameter",
                        f"precompute={precompute!r} must be a bool",
                        fix="pass precompute=True or False (default False)")
    present = {}
    if radius is not None:
        present["radius"] = radius
    if spatial_key != "spatial":
        present["spatial_key"] = spatial_key
    if precompute:
        present["precompute"] = precompute
    if homolog_map is not None:
        present["homolog_map"] = homolog_map
    if guidance is not None:
        present["guidance"] = guidance
    if edges is not None:
        present["edges"] = edges
    if target_ids is not None:
        present["target_ids"] = target_ids
    if target_object is not None:
        present["target_object"] = target_object
    if link_type == "spatial":
        _reject_link_params(link_type, present,
                            ("radius", "spatial_key", "precompute"))
        _link_objects(data, link_type, allow_mapping=False)
        _links.register_spatial(
            data, spatial_key=spatial_key, radius=radius,
            key_added=key_added, precompute=precompute)
        return data
    if link_type == "species":
        _reject_link_params(link_type, present, ("homolog_map",))
        if homolog_map is None:
            raise ToolError("invalid_parameter", "species Link needs homolog_map=...",
                            fix="pass homolog_map={'human': genes, 'mouse': genes}")
        objs, original = _link_objects(data, link_type, allow_mapping=True)
        _links.register_species(objs, homolog_map, key_added=key_added)
        return original
    if link_type == "modality":
        _reject_link_params(link_type, present, ("guidance",))
        if guidance is None:
            raise ToolError("invalid_parameter", "modality Link needs guidance=...",
                            fix="pass guidance=[(source_feature, target_feature, "
                                "weight, sign), ...] or {'source': ..., 'target': ...}")
        objs, original = _link_objects(data, link_type, allow_mapping=True)
        _links.register_modality(objs, guidance, key_added=key_added)
        return original
    _reject_link_params(link_type, present,
                        ("edges", "target_ids", "target_object"))
    if edges is None:
        raise ToolError(
            "invalid_parameter", f"{link_type} Link needs edges=...",
            fix="pass edges=[(source, target[, weight]), ...] or a pairs/csr "
                "mapping with source/target columns")
    _link_objects(data, link_type, allow_mapping=False)
    _links.register_relation(data, link_type, edges, target_ids=target_ids,
                             target_object=target_object, key_added=key_added)
    return data
