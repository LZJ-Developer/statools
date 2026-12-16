"""The dependency direction, asserted: host tools do not import each other.

The package has three layers, and only one arrow between them:

* ``kernels/*`` -- the engines; they reach the rest of the package only for
  ``statools.errors`` (a leaf with no imports of its own);
* the fourteen tool modules (``stagate``, ``stamo``, ...) -- each reaches
  ``kernels`` and the shared host modules, never another tool;
* the shared host modules -- ``_clustering``, ``_graph``, ``prep``, ``errors``,
  ``_state``, ``_runrecord``, ... -- they reach each other and ``errors``,
  never a tool.

The failure this is built to explain: ``stax`` and ``stamarker`` each carried a
verbatim copy of the ARI formula and ``stamo`` imported ``stamarker``'s copy;
``stacame`` and ``stalocator`` reached ``stagate`` for helpers that actually
live in ``_clustering`` and ``_graph``. Each of those worked, and each made one
tool's behaviour depend on another tool's release. None of the other guards
would notice: ``test_import_invariant`` asks whether ``wgpu`` loads and
``test_dependency_surface`` asks which third-party libraries appear, neither
asks who may import whom.

A tool importing a tool has exactly one honest fix -- move the shared fact down
into a shared module -- so the test names the edge rather than the symptom.
"""
from __future__ import annotations

import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "statools"

# Host modules a tool may import. Everything starting with "_" is shared by
# construction (the underscore is the package's word for "not an entry point"),
# plus these three, which are shared without one.
SHARED = {"errors", "prep"}

# What a kernel may import from the host side: the error type, nothing else.
KERNEL_MAY_IMPORT = {"statools.errors"}


def _modules():
    """``{file: (is_tool, is_kernel)}`` for every module under ``src/statools``."""
    out = {}
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC)
        tree = ast.parse(path.read_text())
        is_kernel = rel.parts[0] == "kernels"
        is_tool = (not is_kernel and rel.parts[0] != "_registry.py"
                   and any(isinstance(n, ast.FunctionDef) and n.decorator_list
                           and any(_decorator_is_tool(d) for d in n.decorator_list)
                           for n in tree.body))
        out[rel] = (is_tool, is_kernel, tree)
    return out


def _decorator_is_tool(node):
    if isinstance(node, ast.Name):
        return node.id == "tool"
    if isinstance(node, ast.Attribute):
        return node.attr == "tool"
    return False


def _tool_name(p):
    """The tool a module implements: ``stagate.py`` or ``stamapper/__init__.py``."""
    if len(p.parts) == 1:
        return p.stem
    if len(p.parts) == 2 and p.name == "__init__.py":
        return p.parts[0]
    return None


def _module_of(p) -> str:
    """``Path('stagate.py') -> 'stagate'``; nested paths keep their folders."""
    parts = list(p.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _imports(tree):
    """``(module, line)`` for every import, function-level ones included.

    Function-level imports are the ones that hid these edges: ``import
    stagate._cluster`` inside a helper reads as local until you look.
    """
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            if n.level:      # a relative import inside the package
                continue
            base = n.module or ""
            for a in n.names:
                yield f"{base}.{a.name}" if base else a.name, n.lineno
            yield base, n.lineno
        elif isinstance(n, ast.Import):
            for a in n.names:
                yield a.name, n.lineno


MODULES = _modules()
TOOL_MODULES = {_tool_name(p) for p, (is_tool, _, _) in MODULES.items()
                if is_tool and _tool_name(p)}


def test_tool_modules_are_found_by_their_decorator():
    """The rule below is vacuous if this set is empty, so name its size."""
    assert len(TOOL_MODULES) == 14, (
        "expected the fourteen registered entry points, found "
        f"{sorted(TOOL_MODULES)}; a tool whose @tool decorator is spelled "
        "some other way would escape the layering rule below")


def test_no_tool_imports_another_tool():
    violations = []
    for path, (is_tool, _, tree) in MODULES.items():
        if not is_tool or path.parts[0] == "_registry.py":
            continue
        for target, line in _imports(tree):
            parts = target.split(".")
            if len(parts) >= 2 and parts[0] == "statools" and parts[1] in TOOL_MODULES \
                    and parts[1] != _tool_name(path):
                violations.append(f"{path}:{line} imports {target}")
    assert not violations, (
        "a tool may not import another tool -- move the shared fact into "
        "_clustering / _graph / prep and import it from both:\n  "
        + "\n  ".join(violations))


def test_shared_modules_do_not_import_tools():
    violations = []
    for path, (is_tool, is_kernel, tree) in MODULES.items():
        if is_tool or is_kernel or len(path.parts) != 1:
            continue
        name = path.stem
        if name == "__init__" or name == "__main__":
            continue          # the package root is the registry; the CLI drives
        if not (name.startswith("_") or name in SHARED):
            continue
        for target, line in _imports(tree):
            parts = target.split(".")
            if len(parts) >= 2 and parts[0] == "statools" and parts[1] in TOOL_MODULES:
                violations.append(f"{path}:{line} imports {target}")
    assert not violations, (
        "a shared module may not import a tool -- that is the arrow pointing "
        "backwards:\n  " + "\n  ".join(violations))


def test_kernels_reach_the_host_only_for_errors():
    violations = []
    for path, (_, is_kernel, tree) in MODULES.items():
        if not is_kernel:
            continue
        for target, line in _imports(tree):
            parts = target.split(".")
            if len(parts) >= 2 and parts[0] == "statools":
                top = ".".join(parts[:2])
                if top not in KERNEL_MAY_IMPORT and top != "statools.kernels":
                    violations.append(f"{path}:{line} imports {target}")
    assert not violations, (
        "kernels may import statools.kernels.* and statools.errors, nothing "
        "else on the host side:\n  " + "\n  ".join(violations))


def test_the_error_type_is_a_leaf():
    """``errors`` is what both directions import, so it must import nobody."""
    tree = ast.parse((SRC / "errors.py").read_text())
    internal = [t for t, _ in _imports(tree) if t.startswith("statools")]
    assert not internal, (
        "errors.py must stay a leaf or the allowed edges form a cycle: "
        f"{internal}")


def test_no_downstream_checkout_required():
    """Watch package, fixtures and drivers for reverse dependencies and UI paths."""
    import re

    downstream = re.compile(
        r"(?<![a-z])spatia(?![a-z])|\bservice[./]tools[./]runners\b|"
        r"paper[\\/]figure[\\/]|\bworkbench\b", re.IGNORECASE)
    hits = []
    this_file = pathlib.Path(__file__).resolve()
    for folder in (SRC, ROOT / "tools", ROOT / "tests", ROOT / "scripts"):
        for path in folder.rglob("*"):
            if path.suffix not in {".py", ".md", ".sh"} or path == this_file:
                continue
            for number, line in enumerate(path.read_text().splitlines(), 1):
                if downstream.search(line):
                    hits.append(f"{path.relative_to(ROOT)}:{number}")
    assert not hits, "Move downstream integrations out of the toolbox: " + ", ".join(hits)
