"""Pure host registry for the spatial-verb method contract (ADR 0013).

A method declares one ``MethodSpec``: which verb exposes it, which Link inputs
it consumes, and which result roles its low-level writes cover.  This module
owns the shape of that declaration, validates it against the method's
``WRITES`` / ``OPTIONAL_WRITES`` and keeps the process-local registry.

It is host-only logic: no GPU, no optional dependencies, no numpy, and no
import of any tool module or of ``_registry``.  Tools register themselves;
the facade reads the registry to build schemas and dispatch.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from statools.errors import ToolError

VERB_NAMES = ("domain", "align", "dynamics")
_SLOTS = ("obs", "obsm", "layers", "obsp", "uns")

#: method -> (spec, owning module).  A tuple, so reloading a module replaces
#: its own entry while another module cannot claim the same method id.
_REGISTRY: dict[str, tuple[MethodSpec, str | None]] = {}


@dataclass(frozen=True)
class MethodSpec:
    """What one method publishes to the spatial verbs.

    ``result_roles`` is an insertion-ordered mapping from role name to
    ``(slot, low_level_key, optional)``; the first role is the primary result
    (the one ``key_added`` renames).  ``link_inputs`` maps a ``link_type`` to
    ``{method_kwarg: dotted_path_into_the_link_descriptor}`` for links the
    method cannot run without.  ``optional_links`` has the same shape for
    method kwargs that may instead be passed explicitly; an explicit argument
    wins over a Link.
    """

    verb: str
    method: str
    link_inputs: dict
    result_roles: dict
    optional_links: dict = field(default_factory=dict)


def _label(spec) -> str:
    method = getattr(spec, "method", None)
    if isinstance(method, str) and method:
        return repr(method)
    return f"<{type(spec).__name__}>"


def _fail(spec, message: str) -> None:
    raise RuntimeError(f"MethodSpec {_label(spec)}: {message}")


def _validate_slot_keys(spec, mapping, field: str, *,
                        allow_empty: bool = True) -> dict[str, list[str]]:
    """Check a ``{slot: iterable_of_keys}`` table and return slot -> key list."""
    if not isinstance(mapping, dict):
        _fail(spec, f"{field} must be a dict mapping slot -> iterable of keys")
    out: dict[str, list[str]] = {}
    for slot, keys in mapping.items():
        if not isinstance(slot, str) or slot not in _SLOTS:
            _fail(spec, f"{field} has invalid slot {slot!r}; valid slots are {_SLOTS}")
        if isinstance(keys, (str, bytes)) or not isinstance(keys, Iterable):
            _fail(spec, f"{field}[{slot!r}] must be an iterable of keys, "
                        f"not {type(keys).__name__}")
        entries = list(keys)
        for key in entries:
            if not isinstance(key, str) or not key:
                _fail(spec, f"{field}[{slot!r}] has invalid key {key!r}; "
                            "keys must be non-empty strings")
        if len(set(entries)) != len(entries):
            _fail(spec, f"{field}[{slot!r}] lists a key more than once")
        out[slot] = entries
    if not allow_empty and not out:
        _fail(spec, f"{field} must not be empty")
    return out


def _validate_optional(spec, optional, declared: set[tuple[str, str]]) -> dict[str, set[str]]:
    if optional is None:
        return {}
    checked = _validate_slot_keys(spec, optional, "optional")
    out: dict[str, set[str]] = {}
    for slot, keys in checked.items():
        for key in keys:
            if (slot, key) not in declared:
                _fail(spec, f"optional write ({slot!r}, {key!r}) is not declared in writes")
        out[slot] = set(keys)
    return out


def _validate_link_table(spec, table, field: str) -> set[str]:
    if not isinstance(table, dict):
        _fail(spec, f"{field} must be a dict of "
                    "link_type -> {method_kwarg: dotted_path}")
    kwargs: set[str] = set()
    for link_type, mapping in table.items():
        if not isinstance(link_type, str) or not link_type:
            _fail(spec, f"{field} has invalid link_type {link_type!r}; "
                        "expected a non-empty string")
        if not isinstance(mapping, dict):
            _fail(spec, f"{field}[{link_type!r}] must be a dict of "
                        "method_kwarg -> dotted path")
        for kwarg, path in mapping.items():
            if not isinstance(kwarg, str) or not kwarg:
                _fail(spec, f"{field}[{link_type!r}] has invalid method kwarg {kwarg!r}; "
                            "expected a non-empty string")
            if kwarg in kwargs:
                _fail(spec, f"{field} maps method kwarg {kwarg!r} more than once")
            kwargs.add(kwarg)
            if not isinstance(path, str) or not path:
                _fail(spec, f"{field}[{link_type!r}][{kwarg!r}] must be a non-empty "
                            f"dotted path string, got {path!r}")
            if any(not part for part in path.split(".")):
                _fail(spec, f"{field}[{link_type!r}][{kwarg!r}] has malformed dotted "
                            f"path {path!r}")
    return kwargs


def _validate_link_inputs(spec, link_inputs, optional_links=None) -> None:
    required = _validate_link_table(spec, link_inputs, "link_inputs")
    optional = _validate_link_table(spec, optional_links, "optional_links")
    overlap = sorted(required & optional)
    if overlap:
        _fail(spec, f"optional_links repeats link_inputs kwarg(s) {overlap}")


def _validate_roles(spec, result_roles, declared: list[tuple[str, str]],
                    optional: dict[str, set[str]]) -> None:
    if not isinstance(result_roles, dict):
        _fail(spec, "result_roles must be a dict of role -> (slot, key, optional)")
    if not result_roles:
        _fail(spec, "result_roles must declare at least one role; the first is primary")
    declared_set = set(declared)
    seen_roles: set[str] = set()
    targets: dict[tuple[str, str], list[str]] = {}
    for role, target in result_roles.items():
        if not isinstance(role, str) or not role:
            _fail(spec, f"result_roles has invalid role name {role!r}; "
                        "expected a non-empty string")
        if role in seen_roles:
            _fail(spec, f"result_roles lists role {role!r} more than once")
        seen_roles.add(role)
        if not isinstance(target, (tuple, list)) or len(target) != 3:
            _fail(spec, f"result_roles[{role!r}] must be a (slot, key, optional) "
                        f"3-tuple or 3-list, got {target!r}")
        slot, key, is_optional = target
        if not isinstance(slot, str) or slot not in _SLOTS:
            _fail(spec, f"result_roles[{role!r}] has invalid slot {slot!r}; "
                        f"valid slots are {_SLOTS}")
        if not isinstance(key, str) or not key:
            _fail(spec, f"result_roles[{role!r}] has invalid key {key!r}; "
                        "expected a non-empty string")
        if not isinstance(is_optional, bool):
            _fail(spec, f"result_roles[{role!r}] optional flag must be a bool, "
                        f"got {is_optional!r}")
        if (slot, key) not in declared_set:
            _fail(spec, f"result_roles[{role!r}] names ({slot!r}, {key!r}), "
                        "which is not declared in writes")
        expected = key in optional.get(slot, set())
        if is_optional != expected:
            if expected:
                _fail(spec, f"result_roles[{role!r}] marks ({slot!r}, {key!r}) required "
                            "but the key is listed in optional")
            _fail(spec, f"result_roles[{role!r}] marks ({slot!r}, {key!r}) optional "
                        "but the key is not listed in optional")
        targets.setdefault((slot, key), []).append(role)

    missing = [pair for pair in declared if pair not in targets]
    if missing:
        listed = ", ".join(f"({slot!r}, {key!r})" for slot, key in missing)
        _fail(spec, f"result_roles does not cover declared write(s) {listed}; "
                    "every write key needs exactly one role")
    repeated = [(pair, roles) for pair, roles in targets.items() if len(roles) > 1]
    if repeated:
        listed = ", ".join(
            f"({slot!r}, {key!r}) via roles {roles}"
            for (slot, key), roles in repeated)
        _fail(spec, f"result_roles covers write(s) more than once: {listed}")


def validate_spec(spec, writes, optional=None) -> None:
    """Validate one method declaration against its low-level writes.

    Raises ``RuntimeError`` with an actionable message on any mismatch: bad
    verb, empty method or roles, invalid slot/key/optional flag, a write key
    not covered (or covered twice), an undeclared result target, or a
    malformed ``link_inputs`` table.
    """
    verb = getattr(spec, "verb", None)
    if verb not in VERB_NAMES:
        _fail(spec, f"verb {verb!r} is not one of {VERB_NAMES}")
    method = getattr(spec, "method", None)
    if not isinstance(method, str) or not method.strip():
        _fail(spec, f"method must be a non-empty string, got {method!r}")
    _validate_link_inputs(spec, getattr(spec, "link_inputs", None),
                          getattr(spec, "optional_links", {}))

    write_map = _validate_slot_keys(spec, writes, "writes")
    declared = [(slot, key) for slot, keys in write_map.items() for key in keys]
    optional_map = _validate_optional(spec, optional, set(declared))
    _validate_roles(spec, getattr(spec, "result_roles", None), declared, optional_map)


def register(spec, writes, optional=None, *, module=None) -> MethodSpec:
    """Validate and store ``spec``; return it unchanged.

    Re-registering the same method from the same ``module`` replaces the entry
    (module reloads are normal).  A different module claiming an existing
    method id raises ``RuntimeError``.
    """
    validate_spec(spec, writes, optional)
    current = _REGISTRY.get(spec.method)
    if current is not None and current[1] != module:
        _, owner = current
        raise RuntimeError(
            f"method {spec.method!r} is already registered by module {owner!r}; "
            f"{module!r} cannot register the same method -- each method id has "
            "one owning module")
    _REGISTRY[spec.method] = (spec, module)
    return spec


def get(method) -> MethodSpec | None:
    """Return the registered spec for ``method``, or ``None``."""
    entry = _REGISTRY.get(method)
    return None if entry is None else entry[0]


def registered(verb: str | None = None) -> tuple[MethodSpec, ...]:
    """Return registered specs sorted by method id, optionally for one verb."""
    specs = (entry[0] for entry in _REGISTRY.values())
    if verb is not None:
        specs = (spec for spec in specs if spec.verb == verb)
    return tuple(sorted(specs, key=lambda spec: spec.method))


def methods_for(verb: str) -> tuple[str, ...]:
    """Return the sorted method ids registered for ``verb``."""
    return tuple(spec.method for spec in registered(verb))


def primary_role(spec) -> str:
    """Return the first role in ``spec.result_roles`` (the primary result)."""
    roles = getattr(spec, "result_roles", None)
    if not isinstance(roles, dict) or not roles:
        _fail(spec, "result_roles is empty; there is no primary role")
    return next(iter(roles))


def link_arguments(spec, link_type: str, link) -> dict:
    """Map a Link descriptor onto the method kwargs declared in ``spec``.

    Each ``link_inputs[link_type]`` entry is ``method_kwarg -> dotted_path``;
    the path is walked through nested dicts only.  An unknown ``link_type``
    for this spec yields ``{}``.  A missing path means the stored Link no
    longer matches what the method needs, so it raises ``stale_link``.
    """
    mapping = (spec.link_inputs.get(link_type)
               or getattr(spec, "optional_links", {}).get(link_type))
    if not mapping:
        return {}
    out = {}
    for kwarg, path in mapping.items():
        value = link
        for part in path.split("."):
            if not isinstance(value, dict) or part not in value:
                raise ToolError(
                    "stale_link",
                    f"link of type {link_type!r} has no {path!r} required by "
                    f"method {spec.method!r}",
                    fix="rebuild the Link with statools.link(...)",
                    retry_with={"link_type": link_type},
                )
            value = value[part]
        out[kwarg] = value
    return out
