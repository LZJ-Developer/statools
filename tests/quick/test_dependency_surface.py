"""The rule, enforced: a library is pulled in at one call site, never at import.

The port exists to avoid the CUDA stack, and the way that erodes is not one big
decision — it is a `import pandas` added to a module because a helper "needed
it". So the surface is asserted, two ways:

* **module level** — inside ``src/statools``, a module may import only the
  standard library, ``numpy`` and this package. Anything else has to sit inside
  the function that uses it, which keeps ``import statools`` free of it and
  keeps the dependency visible at the call site;
* **function level** — a third-party import made inside a function must be in
  :data:`LAZY`, the list of libraries this package is allowed to reach for, and
  each entry names the one thing it is reached for. Adding a library therefore
  means editing one list on purpose, which is the point.

The policy behind the list is not "fewer libraries": the one dependency win
this port was built for — torch/CUDA out, numpy + wgpu in — is already taken,
and hand-writing a mature implementation to drop one more is work off the
bottleneck. What this test protects is the two costs that do not depend on how
many libraries there are: importing the package must not import them (a module
level `import pandas` makes `import statools` slow and fragile for everyone),
and an install without an extra must still run everything else. A library
reached for real work goes in LAZY; a library pulled in for one formula is the
case to write out instead.
"""
import ast
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "statools"

STDLIB = set(sys.stdlib_module_names)

# The only third-party module the library imports at module level.
MODULE_LEVEL = {"numpy"}

# Libraries a function may import at the moment it needs them, and what for.
LAZY = {
    "wgpu": "the Vulkan device, constructed by core.Device",
    "scanpy": "seurat_v3's LOESS variance fit (hvg_flavor='seurat_v3')",
    "anndata": "the CLI's .h5ad input path (`statools run --in x.h5ad`), "
              "which arrives with statools[prep]",
    "mclust_py": "the EEE clustering the tool cards name",
    "h5py": "the Keras VGG16 weight file",
    "sklearn": "the k nearest neighbours behind the MNN pairing",
    "scipy": "the sparse matrices LSI's TF-IDF and SVD stay on; it arrives "
             "with either statools[prep] or statools[knn]",
    "lightgbm": "STAVAG's gradient-boosted importance, as upstream",
}


def _imports(path):
    """(module_level, function_level) as sets of top-level module names."""
    tree = ast.parse(path.read_text(), filename=str(path))
    mod, lazy = set(), set()

    def root(node):
        if isinstance(node, ast.Import):
            return [a.name.split(".")[0] for a in node.names]
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            return [node.module.split(".")[0]]
        return []

    def walk(node, at_module_level):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for sub in ast.walk(child):
                    if isinstance(sub, (ast.Import, ast.ImportFrom)):
                        lazy.update(root(sub))
                continue
            if isinstance(child, (ast.Import, ast.ImportFrom)):
                (mod if at_module_level else lazy).update(root(child))
            elif isinstance(child, (ast.ClassDef, ast.Try, ast.If, ast.With)):
                walk(child, at_module_level)
            else:
                walk(child, False)

    walk(tree, True)
    return mod - {"statools"}, lazy - {"statools"}


def _files():
    return sorted(SRC.rglob("*.py"))


def test_module_level_imports_are_stdlib_numpy_or_this_package():
    bad = {}
    for path in _files():
        mod, _ = _imports(path)
        extra = {m for m in mod if m not in STDLIB and m not in MODULE_LEVEL}
        if extra:
            bad[str(path.relative_to(ROOT))] = sorted(extra)
    assert not bad, (
        "module-level third-party imports in the library: "
        f"{bad}. Import it inside the function that uses it, and add it to "
        "tests/quick/test_dependency_surface.LAZY if it is the only way."
    )


def test_lazy_imports_are_on_the_list():
    bad = {}
    for path in _files():
        _, lazy = _imports(path)
        extra = {m for m in lazy if m not in STDLIB and m not in MODULE_LEVEL
                 and m not in LAZY}
        if extra:
            bad[str(path.relative_to(ROOT))] = sorted(extra)
    assert not bad, (
        f"lazy third-party imports not on the list: {bad}. Either use an "
        "allowed library or add the new one to LAZY with the reason."
    )


def test_the_wheel_needs_only_its_declared_dependencies():
    """`pip install statools` pulls what pyproject says -- no more."""
    import tomllib

    with open(ROOT / "pyproject.toml", "rb") as fh:
        deps = tomllib.load(fh)["project"]["dependencies"]
    names = {d.split(">")[0].split("=")[0].split("[")[0].strip().lower()
             for d in deps}
    assert names == {"numpy", "wgpu"}, (
        f"runtime dependencies are {sorted(names)}; the port's claim is a "
        "small wheel. Put anything else behind an extra."
    )


def test_py_typed_marker_is_shipped_with_the_package():
    from pathlib import Path

    import statools

    assert (Path(statools.__file__).parent / "py.typed").is_file()
