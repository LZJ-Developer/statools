"""The fourteen public entry points, registered where they are defined.

A registry rather than a hand-kept list: the schema an agent reads and the
function a caller invokes are then the same object, so they cannot disagree.
"""
from __future__ import annotations

import inspect

from statools._cards import card_for, not_for_of
from statools._schema import describe

TOOLS: dict[str, dict] = {}
FUNCTIONS: dict[str, object] = {}
VERBS: dict[str, dict] = {}


def tool(fn):
    """Register ``fn`` as the public entry point named after it.

    The card comes in here rather than in ``describe``: a signature cannot say
    what a wrong answer looks like or what the call costs, and an entry point
    that cannot say so is one an agent will reach for at the wrong moment.
    Registering without a card raises at import, which is the earliest point
    that failure can be visible.

    ``not_for`` is read from the docstring instead of the card: the sentence
    already exists next to the code, and a second copy here would be the one
    that drifts.
    """
    spec = describe(fn)
    if not spec["writes"]:
        raise RuntimeError(
            f"{fn.__module__} registers {fn.__name__} without a WRITES table: "
            "every entry point declares the slots it writes once, next to the "
            "code that writes them")
    spec["module"] = fn.__module__
    spec["card"] = card_for(fn.__name__).as_dict(not_for_of(spec["doc"]))
    previous = TOOLS.get(fn.__name__)
    if previous is not None and previous["module"] != fn.__module__:
        # Re-registering from the same module is what a reload does; two
        # modules claiming one id is a copy that drifted, and the loser's
        # schema would disappear without a word -- the agent page and
        # ``python -m statools schema`` would describe a function the caller
        # does not reach.
        raise RuntimeError(
            f"{fn.__module__} registers {fn.__name__}, which "
            f"{previous['module']} already registered: one tool id is one "
            f"entry point, and the second import would replace the first's "
            f"schema silently")
    TOOLS[fn.__name__] = spec
    FUNCTIONS[fn.__name__] = fn
    return fn


def register_verb(fn):
    """Register one of the four user-level verbs (ADR 0013).

    Verbs stay out of ``TOOLS``: the fourteen method cards and their schemas
    remain the agent-facing method inventory. Their schema is emitted from the
    signature the same way, with the method list and enum filled from
    ``_methods`` at read time so there is no second copy of the grouping.
    """
    spec = describe(fn)
    sig = inspect.signature(fn)
    spec["params"] = [
        p for p in spec["params"]
        if sig.parameters[p["name"]].kind is not inspect.Parameter.VAR_KEYWORD]
    spec["module"] = fn.__module__
    VERBS[fn.__name__] = spec
    FUNCTIONS[fn.__name__] = fn
    return fn


def _verb_spec(verb_id: str) -> dict:
    from statools import _links, _methods

    spec = VERBS[verb_id]
    out = {**spec, "params": [dict(p) for p in spec["params"]]}
    if verb_id == "link":
        kinds = list(_links.SUPPORTED_LINK_TYPES)
        out["link_types"] = kinds
        for param in out["params"]:
            if param["name"] == "link_type":
                param["enum"] = kinds
        return out
    methods = _methods.registered(verb_id)
    ids = [m.method for m in methods]
    for param in out["params"]:
        if param["name"] == "method":
            param["enum"] = ids
    out["methods"] = [
        {
            "id": m.method,
            "link_inputs": {kind: dict(mapping)
                            for kind, mapping in m.link_inputs.items()},
            "result_roles": {
                role: {"slot": slot, "key": key, "optional": optional}
                for role, (slot, key, optional) in m.result_roles.items()},
            "schema": f"tools/{m.method}",
        }
        for m in methods
    ]
    return out


def schema(tool_id: str | None = None) -> dict:
    if tool_id is None:
        return {
            "tools": [TOOLS[k] for k in sorted(TOOLS)],
            "verbs": [_verb_spec(k) for k in sorted(VERBS)],
        }
    if tool_id in TOOLS:
        return TOOLS[tool_id]
    if tool_id in VERBS:
        return _verb_spec(tool_id)
    known = sorted(TOOLS) + sorted(VERBS)
    raise KeyError(f"no tool or verb {tool_id!r}; known: {', '.join(known) or '(none yet)'}")
