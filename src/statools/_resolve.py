"""Pure resolution of spatial links and result keys (ADR 0013 §5).

Nothing here reads or writes hidden "current link" state: a Link is resolved
from the object's links table and this call's arguments alone, and result keys
are derived from the method's ``result_roles``. Every function is a pure host
helper (stdlib only) so it can be imported without a device.
"""
from __future__ import annotations

from collections.abc import Mapping

from .errors import ToolError

DEFAULT_LINK_KEYS = {
    "spatial": "spatial", "slice": "slice", "species": "species",
    "modality": "modality", "reference": "reference", "image": "image",
    "learned": "learned",
}


def _missing(link_type, retry_with, *, message):
    # A spatial repair can require a full nearest-neighbour search.
    if callable(retry_with):
        retry_with = retry_with()
    repair = dict(retry_with) if retry_with is not None else {"link_type": link_type}
    fix = f"call statools.link(data, link_type='{link_type}', ...)"
    return ToolError("missing_link", message, fix=fix, retry_with=repair)


def _bad_link_type(link_type):
    return ToolError(
        "invalid_parameter",
        f"link_type must be a non-empty string, got {link_type!r}",
        fix="pass link_type as a non-empty string",
    )


def _invalid_explicit(detail):
    return ToolError(
        "invalid_parameter",
        detail,
        fix="pass links as a Link key string or {link_type: key}",
    )


def _descriptor(links, key):
    desc = links[key]
    if not isinstance(desc, Mapping):
        raise ToolError(
            "invalid_parameter",
            f"Link {key!r} descriptor must be a mapping",
            fix="register the Link again with statools.link(...)",
        )
    return desc


def _params_of(desc, key):
    params = desc.get("params", {})
    if params is None:
        return {}
    if not isinstance(params, Mapping):
        raise ToolError(
            "invalid_parameter",
            f"Link {key!r} params must be a mapping",
            fix="register the Link again with statools.link(...)",
        )
    return dict(params)


def _explicit_key(explicit, link_type):
    if isinstance(explicit, str):
        if not explicit:
            raise _invalid_explicit("explicit Link key must be a non-empty string")
        return explicit
    if isinstance(explicit, Mapping):
        if not explicit:
            raise _invalid_explicit("explicit links mapping must not be empty")
        for name, value in explicit.items():
            if not isinstance(name, str) or not name:
                raise _invalid_explicit(
                    f"explicit links keys must be non-empty strings, got {name!r}")
            if not isinstance(value, str) or not value:
                raise _invalid_explicit(
                    f"explicit Link key for {name!r} must be a non-empty string")
        if link_type not in explicit:
            raise _invalid_explicit(
                f"explicit links mapping has no entry for link_type {link_type!r}")
        return explicit[link_type]
    raise _invalid_explicit(
        f"explicit links must be a Link key string or {{link_type: key}}, got "
        f"{type(explicit).__name__}")


def _selected(links, key, link_type, source):
    desc = _descriptor(links, key)
    actual = desc.get("link_type")
    if actual != link_type:
        raise ToolError(
            "invalid_parameter",
            f"Link {key!r} has link_type {actual!r}, expected {link_type!r}",
            fix="select a Link of this link_type or register one",
        )
    return {
        "source": source,
        "key": key,
        "link_type": link_type,
        "params": _params_of(desc, key),
    }


def resolve_link(links, link_type, explicit=None, *, retry_with=None):
    """Resolve which Link satisfies ``link_type`` without hidden state.

    Priority is fixed: explicit ``links=``, then the fixed default key for the
    type, then a single compatible Link, then ``ambiguous_link`` or
    ``missing_link``. ``links`` and its descriptors are never mutated.
    """
    if not isinstance(link_type, str) or not link_type:
        raise _bad_link_type(link_type)
    if links is None:
        links = {}
    if not isinstance(links, Mapping):
        raise ToolError(
            "invalid_parameter",
            f"links table must be a mapping, got {type(links).__name__}",
            fix="pass the object's links table as a mapping",
        )

    if explicit is not None:
        key = _explicit_key(explicit, link_type)
        if key not in links:
            raise _missing(
                link_type, retry_with,
                message=f"explicit Link {key!r} is not registered for link_type "
                        f"{link_type!r}",
            )
        return _selected(links, key, link_type, "explicit")

    default_key = DEFAULT_LINK_KEYS.get(link_type)
    if default_key is not None and default_key in links:
        desc = _descriptor(links, default_key)
        if desc.get("link_type") == link_type:
            return _selected(links, default_key, link_type, "default_key")

    candidates = sorted(
        key for key, desc in links.items()
        if isinstance(desc, Mapping) and desc.get("link_type") == link_type
    )
    if len(candidates) == 1:
        return _selected(links, candidates[0], link_type, "unique")
    if len(candidates) > 1:
        listed = ", ".join(repr(key) for key in candidates)
        raise ToolError(
            "ambiguous_link",
            f"several Links match link_type {link_type!r}: {listed}",
            fix="choose a Link with links=<key>",
            retry_with={"links": candidates[0]},
        )
    raise _missing(
        link_type, retry_with,
        message=f"no Link is registered for link_type {link_type!r}",
    )


def role_keys(spec, key_added=None):
    """Map each ``spec.result_roles`` role to ``(slot, final_key)``.

    Default keys are ``<role>_<method>``. A valid ``key_added`` renames only
    the primary role (the first role declared by the spec); other roles keep
    their defaults. Pure function of the spec and arguments.
    """
    bad_added = not isinstance(key_added, str) or not key_added.strip()
    if key_added is not None and bad_added:
        raise ToolError(
            "invalid_parameter",
            f"key_added must be a non-empty string, got {key_added!r}",
            fix="pass a non-empty string key_added or omit it",
        )
    roles = list(spec.result_roles)
    if key_added is not None and not roles:
        raise ToolError(
            "invalid_parameter",
            "key_added requires at least one result role",
            fix="pass a non-empty string key_added or omit it",
        )
    primary = roles[0] if roles else None
    out = {}
    for role in roles:
        slot = spec.result_roles[role][0]
        renamed = key_added is not None and role == primary
        key = key_added if renamed else f"{role}_{spec.method}"
        out[role] = (slot, key)
    return out


def cleanup_keys(spec, targets):
    """Return default role keys not written by this call, as ``(slot, key)``.

    ``targets`` is the role -> ``(slot, final_key)`` mapping actually written.
    Every default ``<role>_<method>`` key absent from those pairs is stale and
    should be cleaned, including optional roles skipped this call. Sorted and
    deduplicated so the result is deterministic.
    """
    written = {tuple(value) for value in targets.values()}
    stale = set()
    for role, entry in spec.result_roles.items():
        slot = entry[0]
        default = (slot, f"{role}_{spec.method}")
        if default not in written:
            stale.add(default)
    return sorted(stale)
