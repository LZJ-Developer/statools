"""The fourteen public entry points, registered where they are defined.

A registry rather than a hand-kept list: the schema an agent reads and the
function a caller invokes are then the same object, so they cannot disagree.
"""
from __future__ import annotations

from statools._schema import describe

TOOLS: dict[str, dict] = {}


def tool(fn):
    """Register ``fn`` as the public entry point named after it."""
    spec = describe(fn)
    spec["module"] = fn.__module__
    TOOLS[fn.__name__] = spec
    return fn


def schema(tool_id: str | None = None) -> dict:
    if tool_id is None:
        return {"tools": [TOOLS[k] for k in sorted(TOOLS)]}
    if tool_id not in TOOLS:
        raise KeyError(f"no tool {tool_id!r}; known: {', '.join(sorted(TOOLS)) or '(none yet)'}")
    return TOOLS[tool_id]
