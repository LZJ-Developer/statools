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

import dataclasses
import inspect
import re
import sys
import types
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


def _type_text(tp) -> str:
    """A readable type for a result field: unions and containers spelled out."""
    if tp is inspect.Parameter.empty or tp is typing.Any:
        return "any"
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):
        return " | ".join(_type_text(a) for a in typing.get_args(tp))
    if origin in (list, dict, tuple, set):
        args = ", ".join(_type_text(a) for a in typing.get_args(tp))
        return f"{origin.__name__}[{args}]" if args else origin.__name__
    return getattr(tp, "__name__", str(tp))


#: ``obsm['X']``, ``data.obs['y']``, ``data[m].layers['z']`` -- the shapes a
#: docstring's Writes section uses to name a slot. The target is optional:
#: several tools write to a bare ``obsm`` and say which object in prose.
_WRITES_KEY = re.compile(
    r"(?:(?P<target>[A-Za-z_]\w*(?:\[[^\]]*\])?)\.)?"
    r"(?P<slot>obsm|obs|layers|uns|var|varm|obsp)"
    r"\s*\[\s*['\"](?P<key>[^'\"]+)['\"]\s*\]")


def writes_of(doc: str) -> list[dict]:
    """The structured output slots from the docstring's ``Writes`` bullets.

    The Writes section is already the one place a tool says what it left
    behind, and the API checks require it to exist. Parsing it here means the
    schema cannot list a different set of keys than the page an agent reads:
    an entry the docstring does not name does not appear, and a renamed key
    moves both at once.
    """
    entries, bullet, inside, indent = [], None, False, None
    for line in (doc or "").splitlines():
        stripped = line.strip()
        if stripped == "Writes":
            inside = True
            continue
        if not inside:
            continue
        if stripped in ("Example", "Use when", "Not for"):
            break
        lead = len(line) - len(line.lstrip())
        if stripped.startswith("- "):
            if bullet:
                entries.append(bullet)
            bullet = stripped[2:].strip()
            if indent is None:
                indent = lead
        elif bullet and lead > (indent or 0):
            bullet = f"{bullet} {stripped}"
        else:
            break
    if bullet:
        entries.append(bullet)

    out = []
    for text in entries:
        flat = text.replace("``", "`")
        what = flat.split(":", 1)[1].strip() if ":" in flat else ""
        for m in _WRITES_KEY.finditer(flat):
            out.append({"target": m.group("target"),
                        "slot": m.group("slot"),
                        "key": m.group("key"),
                        "what": what.rstrip(".")})
    return out


def result_class(fn):
    """The dataclass a tool's array/dict form returns, found by convention.

    Every entry point is annotated ``-> Any`` on purpose: the AnnData form
    returns the objects it was given, the array form returns this dataclass,
    and one annotation cannot honestly name both. The class itself already
    sits in the tool's module under ``<Tool>Result`` or ``Result``; reading it
    from there keeps the field list derived rather than copied.
    """
    mod = sys.modules.get(fn.__module__)
    if mod is None:
        return None
    want = "".join(part.capitalize() for part in fn.__name__.split("_"))
    want += "Result"
    found = {}
    for name, obj in vars(mod).items():
        if isinstance(obj, type) and dataclasses.is_dataclass(obj):
            found[name] = obj
    return found.get(want) or found.get("Result")


def result_fields(cls) -> list[dict]:
    hints = typing.get_type_hints(cls)
    return [{"name": f.name, "type": _type_text(hints.get(f.name, f.type))}
            for f in dataclasses.fields(cls)]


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
    cls = result_class(fn)
    return {
        "id": tool_id or fn.__name__,
        "summary": summary,
        "doc": doc,
        "params": params,
        "returns": _type_name(ret),
        "result": ({"type": cls.__name__, "fields": result_fields(cls)}
                   if cls else None),
        "writes": writes_of(doc),
    }
