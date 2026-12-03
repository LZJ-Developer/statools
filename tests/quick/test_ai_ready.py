"""The agent-facing contract, re-derived from the source and the schema.

An agent chooses from the card and repairs from the error. Two promises make
that possible, and both were conventions until this file: every refusal
carries a non-empty ``fix``, and every ``retry_with`` key names a parameter
the tool actually declares. A raise that forgets its repair, or a retry that
names a typo, would otherwise surface only inside an agent's retry loop.

The scan is AST-based on the fourteen public tool modules; the parameter
names come from the published schema, so the two faces of the same tool are
checked against each other rather than against a copy.
"""
import ast
import pathlib

from statools._registry import TOOLS, schema

SRC = pathlib.Path(__file__).resolve().parents[2] / "src" / "statools"


def _tool_sources(tid):
    """Every file that implements ``tid``: one module or a package."""
    path = SRC / f"{tid}.py"
    if path.exists():
        return [path]
    return sorted((SRC / tid).glob("*.py"))


def _raises():
    """``(tool_id, call_node)`` for every ``ToolError`` raised by a tool."""
    for tid in TOOLS:
        for path in _tool_sources(tid):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                fn = node.func
                name = fn.attr if isinstance(fn, ast.Attribute) else getattr(
                    fn, "id", "")
                if name == "ToolError":
                    yield tid, node


def test_every_refusal_carries_a_repair():
    seen = 0
    for tid, node in _raises():
        seen += 1
        keywords = {k.arg: k.value for k in node.keywords}
        assert "fix" in keywords, f"{tid}:{node.lineno} raises without fix="
        value = keywords["fix"]
        if isinstance(value, ast.Constant):
            assert isinstance(value.value, str) and value.value.strip(), (
                f"{tid}:{node.lineno} has an empty fix")
    assert seen > 300, seen


def _parents(tree):
    parent = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parent[child] = node
    return parent


def _literal_sequence(node, tree, before):
    """A tuple/list literal, or the literal last assigned to a Name."""
    if isinstance(node, (ast.Tuple, ast.List)):
        return node
    if not isinstance(node, ast.Name):
        return None
    found = None
    for sub in ast.walk(tree):
        if not isinstance(sub, (ast.Assign, ast.AnnAssign)):
            continue
        targets = sub.targets if isinstance(sub, ast.Assign) else [sub.target]
        if (any(isinstance(t, ast.Name) and t.id == node.id
                for t in targets)
                and isinstance(sub.value, (ast.Tuple, ast.List))
                and sub.lineno < before):
            found = sub.value
    return found


def _enclosing_function(node, parents):
    current = node
    while current in parents:
        current = parents[current]
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return current
    return None


def _call_argument_values(function, parameter, tree):
    """Literal values passed for ``parameter`` at every call in this module."""
    args = [a.arg for a in function.args.posonlyargs + function.args.args]
    if parameter not in args:
        return None
    index = args.index(parameter)
    values, found = [], False
    for sub in ast.walk(tree):
        if not isinstance(sub, ast.Call):
            continue
        fn = sub.func
        name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
        if name != function.name:
            continue
        found = True
        if index >= len(sub.args) or not isinstance(sub.args[index], ast.Constant):
            return None
        values.append(sub.args[index].value)
    return values if found else None


def _key_values(key, node, tree, parents):
    """The literal values a ``retry_with`` key can take at this raise."""
    if isinstance(key, ast.Constant):
        return [key.value]
    if not isinstance(key, ast.Name):
        return None
    current = node
    while current in parents:
        current = parents[current]
        if not isinstance(current, ast.For):
            continue
        if not isinstance(current.target, ast.Tuple):
            continue
        names = [t.id if isinstance(t, ast.Name) else None
                 for t in current.target.elts]
        if key.id not in names:
            continue
        index = names.index(key.id)
        sequence = _literal_sequence(current.iter, tree, current.lineno)
        if sequence is None:
            return None
        values = []
        for entry in sequence.elts:
            if not isinstance(entry, (ast.Tuple, ast.List)):
                return None
            if index >= len(entry.elts):
                return None
            item = entry.elts[index]
            if not isinstance(item, ast.Constant):
                return None
            values.append(item.value)
        return values
    function = _enclosing_function(node, parents)
    if function is not None:
        return _call_argument_values(function, key.id, tree)
    return None


def test_every_retry_names_a_declared_parameter():
    seen = 0
    for tid in TOOLS:
        declared = {p["name"] for p in schema(tid)["params"]}
        for path in _tool_sources(tid):
            tree = ast.parse(path.read_text())
            parents = _parents(tree)
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                fn = node.func
                name = fn.attr if isinstance(fn, ast.Attribute) else getattr(
                    fn, "id", "")
                if name != "ToolError":
                    continue
                for keyword in node.keywords:
                    if keyword.arg != "retry_with":
                        continue
                    value = keyword.value
                    if not isinstance(value, ast.Dict):
                        continue
                    for key in value.keys:
                        values = _key_values(key, node, tree, parents)
                        assert values is not None, (
                            f"{tid}:{node.lineno} retries with a key the check "
                            f"cannot resolve; name it literally or loop over a "
                            f"literal table")
                        for item in values:
                            assert item in declared, (
                                f"{tid}:{node.lineno} retries with {item!r}, "
                                f"which is not a parameter of {tid}")
                            seen += 1
    assert seen > 50, seen
