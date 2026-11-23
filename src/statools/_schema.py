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
    # How a caller justifies leaving the default, when the default is a choice
    # rather than a fact of the method. Three kinds, because a default can be
    # derived from the slice (``scale``), read from a table (``lookup``) or
    # defensible only by naming evidence (``claim``). An agent that changes a
    # parameter without one of these is guessing, and the skill says so.
    basis: dict | None = None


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


def annotated_of(tp) -> tuple[object, Param]:
    """The declared type and its ``Param``, wherever ``typing`` put the Annotated.

    A module with ``from __future__ import annotations`` has its hints
    re-evaluated, and typing distributes an ``Annotated`` inside a union:
    ``Annotated[float | None, Param(...)]`` comes back as
    ``Optional[Annotated[float, Param(...)]]``. Reading only the top level
    therefore drops the Param there -- and with it the note, the range and the
    unit the agent reads -- from every optional parameter of every tool. The
    union's other member is ``None``, and ``required``/``default`` already say
    the parameter may be omitted, so the type stays the declared one.
    """
    if typing.get_origin(tp) is typing.Annotated:
        base, *rest = typing.get_args(tp)
        return base, next((r for r in rest if isinstance(r, Param)), Param())
    for arg in typing.get_args(tp):
        if typing.get_origin(arg) is typing.Annotated:
            base, *rest = typing.get_args(arg)
            return base, next((r for r in rest if isinstance(r, Param)), Param())
    return tp, Param()


def describe(fn, *, tool_id: str | None = None) -> dict:
    """Emit a tool's contract from its signature and docstring."""
    hints = typing.get_type_hints(fn, include_extras=True)
    sig = inspect.signature(fn)
    params = []
    for name, p in sig.parameters.items():
        base, meta = annotated_of(hints.get(name, p.annotation))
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
        if meta.basis:
            entry["basis"] = meta.basis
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
