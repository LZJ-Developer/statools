"""One source of truth for parameters: the function signature.

The product's tool cards carry a hand-written ``params`` block. Hand-written
copies drift, and a drifted schema is worse than none: an agent then builds
arguments against a contract the code does not honour. So the schema here is
*emitted* from the signature — types, defaults, ranges and enums live in
``Annotated`` metadata next to the code that validates them, and the prose that
cannot be derived (when to use this tool, what it returns) comes from the
docstring and the registry entry.
"""
from __future__ import annotations

import inspect
import typing
from dataclasses import dataclass


@dataclass(frozen=True)
class Param:
    """Metadata that cannot be expressed by a Python type."""
    description: str = ""
    ge: float | None = None
    le: float | None = None
    choices: tuple[str, ...] | None = None
    unit: str = ""


def _type_name(tp) -> str:
    if tp is inspect.Parameter.empty:
        return "any"
    if tp is bool:
        return "bool"
    if tp is int:
        return "int"
    if tp is float:
        return "float"
    if tp is str:
        return "str"
    return getattr(tp, "__name__", str(tp))


def describe(fn, *, tool_id: str | None = None) -> dict:
    """Emit a tool's contract from its signature and docstring."""
    hints = typing.get_type_hints(fn, include_extras=True)
    sig = inspect.signature(fn)
    params = []
    for name, p in sig.parameters.items():
        tp = hints.get(name, p.annotation)
        meta = Param()
        base = tp
        if typing.get_origin(tp) is typing.Annotated:
            base, *rest = typing.get_args(tp)
            meta = next((r for r in rest if isinstance(r, Param)), Param())
        entry = {
            "name": name,
            "type": _type_name(base),
            "required": p.default is inspect.Parameter.empty,
            "default": None if p.default is inspect.Parameter.empty else p.default,
        }
        if meta.description:
            entry["note"] = meta.description
        if meta.ge is not None:
            entry["ge"] = meta.ge
        if meta.le is not None:
            entry["le"] = meta.le
        if meta.choices:
            entry["enum"] = list(meta.choices)
        if meta.unit:
            entry["unit"] = meta.unit
        params.append(entry)

    doc = inspect.getdoc(fn) or ""
    summary = doc.split("\n", 1)[0] if doc else ""
    ret = hints.get("return")
    return {
        "id": tool_id or fn.__name__,
        "summary": summary,
        "doc": doc,
        "params": params,
        "returns": _type_name(ret),
    }
