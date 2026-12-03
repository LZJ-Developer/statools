"""One answer to "which statools is this".

Three places used to answer it: the installed metadata for ``__version__``,
a ``pyproject.toml`` fallback in ``__init__``, and fourteen module-level
``_package_version`` copies that returned ``0+unknown`` on an uninstalled
checkout. The record said ``0+unknown`` while ``statools.__version__`` said
0.3.0, in the same process -- and the record's version is what a number is
traced back to.

The installed distribution wins when there is one (it is what the wheel
carries); a checkout falls back to the same ``pyproject.toml`` that metadata
is built from. Nothing else reads a version literal.
"""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def _resolve() -> str:
    # A source checkout answers from its own ``pyproject.toml`` first. That
    # ordering matters: the venv used to validate a checkout can hold an older
    # installed statools, and installed-metadata-first then rendered a plugin
    # manifest declaring 0.2.1 while the repository said 0.3.0 -- the check
    # passed because it compared against the same wrong answer.
    pj = Path(__file__).resolve().parents[2] / "pyproject.toml"
    if pj.is_file():
        import tomllib

        try:
            return tomllib.loads(pj.read_text())["project"]["version"]
        except (OSError, KeyError):
            pass
    try:
        return version("statools")
    except PackageNotFoundError:  # an unpacked tree with no project file
        return "0+unknown"


__version__ = _resolve()
