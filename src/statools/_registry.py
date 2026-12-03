"""The fourteen public entry points, registered where they are defined.

A registry rather than a hand-kept list: the schema an agent reads and the
function a caller invokes are then the same object, so they cannot disagree.
"""
from __future__ import annotations

from statools._cards import card_for, not_for_of
from statools._schema import describe

TOOLS: dict[str, dict] = {}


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
    TOOLS[fn.__name__] = spec
    return fn


def schema(tool_id: str | None = None) -> dict:
    if tool_id is None:
        return {"tools": [TOOLS[k] for k in sorted(TOOLS)]}
    if tool_id not in TOOLS:
        raise KeyError(f"no tool {tool_id!r}; known: {', '.join(sorted(TOOLS)) or '(none yet)'}")
    return TOOLS[tool_id]
