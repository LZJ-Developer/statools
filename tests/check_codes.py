"""The failure contract and the source agree, in both directions.

``errors.CODES`` is what ``ToolError`` accepts; ``errors.RAISED`` and
``errors.RESERVED`` split that contract into what the package actually raises
and what it keeps for tools it does not expose yet. This check re-derives the
raised codes from ``src/statools`` and compares:

* a code raised in the source but absent from ``RAISED`` is a contract that
  exists only at runtime -- and ``ToolError`` would reject it with a
  ``ValueError`` instead of the structured failure a caller can act on;
* a code in ``RAISED`` that the source never raises is a published promise
  with no failure behind it;
* a ``RESERVED`` code that starts being raised belongs in ``RAISED``.

The scan is AST-based, not a text regex, so a raise split across lines still
counts. Three helpers raise ``ToolError(code, ...)`` with a parameter
(``kernels.stavag._checked_expression`` and ``stalocator._get``), and a text
scan of ``ToolError("<code>"`` would miss ``no_tvgs`` and ``missing_source``,
the only places those codes appear. The check follows that parameter to the
literal at each call site; a call that passes anything but a literal fails the
check rather than being skipped, so a future f-string cannot slip through.

    python -m tests.check_codes
"""
import ast
import pathlib

from statools.errors import CODES, RAISED, RESERVED

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "statools"


def _is_toolerror(node):
    """True for a call to ``ToolError(...)`` (bare or attribute-qualified)."""
    if not isinstance(node, ast.Call):
        return False
    fn = node.func
    return (isinstance(fn, ast.Name) and fn.id == "ToolError") or (
        isinstance(fn, ast.Attribute) and fn.attr == "ToolError")


def _literal_str(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _helper_specs(tree):
    """Functions that raise ``ToolError(<param>, ...)``, and their defaults.

    Returns ``{name: (flows, defaults)}`` where ``flows`` is a set of
    ``(kind, index_or_name, param_name)`` entries feeding the code, and
    ``defaults`` maps a parameter name to its default AST node.
    """
    specs = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        pos = [a.arg for a in node.args.posonlyargs + node.args.args]
        kwonly = [a.arg for a in node.args.kwonlyargs]
        defaults = {}
        for name, default in zip(pos[len(pos) - len(node.args.defaults):],
                                 node.args.defaults):
            defaults[name] = default
        for name, default in zip(kwonly, node.args.kw_defaults):
            if default is not None:
                defaults[name] = default
        flows = set()
        for sub in ast.walk(node):
            if _is_toolerror(sub) and sub.args and isinstance(sub.args[0], ast.Name):
                param = sub.args[0].id
                if param in pos:
                    flows.add(("pos", pos.index(param), param))
                elif param in kwonly:
                    flows.add(("kw", param, param))
        if flows:
            specs[node.name] = (flows, defaults)
    return specs


def _merge_specs(trees):
    """One helper table for the whole package, refusing name collisions.

    A helper defined in one module can be called from another, so the table is
    global; two modules defining the same name with a different failure
    parameter would make the call-site resolution ambiguous, which is reported
    rather than silently resolved to one of them.
    """
    specs, conflicts = {}, []
    for path, tree in trees.items():
        for name, spec in _helper_specs(tree).items():
            if name not in specs:
                specs[name] = spec
            elif specs[name][0] != spec[0]:
                conflicts.append((name, path))
    return specs, conflicts


class _Scan(ast.NodeVisitor):
    def __init__(self, path, specs):
        self.path = path
        self.specs = specs
        self.raised = set()
        self.unresolved = []
        self._functions = []          # (function name, parameter names)

    def visit_FunctionDef(self, node):
        params = {a.arg for a in node.args.posonlyargs + node.args.args
                  + node.args.kwonlyargs}
        self._functions.append((node.name, params))
        self.generic_visit(node)
        self._functions.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def _here(self, node):
        return f"{self.path.relative_to(ROOT)}:{node.lineno}"

    def visit_Call(self, node):
        if _is_toolerror(node):
            code = _literal_str(node.args[0]) if node.args else None
            if code is not None:
                self.raised.add(code)
            elif not self._flows_from_parameter(node):
                self.unresolved.append(
                    f"{self._here(node)}: ToolError's code is not a literal "
                    "and does not flow from a helper parameter")
        else:
            self._resolve_helper_call(node)
        self.generic_visit(node)

    def _flows_from_parameter(self, node):
        """True when this ``ToolError(param, ...)`` is a helper's own raise."""
        if not (node.args and isinstance(node.args[0], ast.Name)):
            return False
        param = node.args[0].id
        if not self._functions:
            return False
        name, params = self._functions[-1]
        return name in self.specs and param in params

    def _resolve_helper_call(self, node):
        fn = node.func
        name = fn.id if isinstance(fn, ast.Name) else (
            fn.attr if isinstance(fn, ast.Attribute) else None)
        if name not in self.specs:
            return
        flows, defaults = self.specs[name]
        keywords = {k.arg: k.value for k in node.keywords}
        for kind, key, param in flows:
            if kind == "pos" and len(node.args) > key:
                value = node.args[key]
            elif param in keywords:
                value = keywords[param]
            elif param in defaults:
                value = defaults[param]
            else:
                value = None
            code = _literal_str(value)
            if code is not None:
                self.raised.add(code)
            else:
                self.unresolved.append(
                    f"{self._here(node)}: call to {name}() passes no literal "
                    f"for {param!r}, so its failure code cannot be checked")


def _report(label, codes):
    return f"  {label}: {', '.join(sorted(codes))}"


def main():
    files = sorted(SRC.rglob("*.py"))
    trees = {path: ast.parse(path.read_text()) for path in files}
    specs, conflicts = _merge_specs(trees)

    raised, unresolved = set(), []
    for path, tree in trees.items():
        scan = _Scan(path, specs)
        scan.visit(tree)
        raised |= scan.raised
        unresolved.extend(scan.unresolved)

    missing = raised - CODES               # raised but not declared
    never = RAISED - raised                # declared raised but never is
    leaked = raised & RESERVED             # a reserved code got raised
    orphan = RESERVED - CODES              # reserved but not accepted

    problems = []
    if missing:
        problems.append(_report("raised but not in CODES", missing))
    if never:
        problems.append(_report("in RAISED but never raised", never))
    if leaked:
        problems.append(_report("raised while only RESERVED", leaked))
    if orphan:
        problems.append(_report("in RESERVED but not in CODES", orphan))
    if unresolved:
        problems.append("  dynamic codes the scan could not resolve:\n"
                        + "\n".join(f"    {u}" for u in unresolved))
    for name, path in conflicts:
        problems.append(f"  helper {name!r} is defined twice with different "
                        f"failure parameters (last seen in {path})")

    print(f"scanned {len(files)} modules under "
          f"{SRC.relative_to(ROOT)}")
    print(f"  contract: {len(CODES)} codes = {len(RAISED)} raised "
          f"+ {len(RESERVED)} reserved")
    print(f"  source raises {len(raised)} distinct codes")

    if problems:
        for problem in problems:
            print(problem)
        print("\nFAIL the failure contract and the source disagree")
        return 1
    print("\nPASS every raised code is declared and every declared code is raised")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
