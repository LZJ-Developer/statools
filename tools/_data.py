"""Where this machine keeps the tutorial datasets and the workbench checkout.

Both are machine-local, so neither path is in the repository. Resolution, in
order:

1. the environment variable (``STATOOLS_DATA`` / ``STATOOLS_SPATIA``);
2. a one-line file next to this module (``tools/.data_root`` /
   ``tools/.spatia_root``), which is gitignored.

Every driver script goes through here instead of hard-coding a path: an L2
reproduction has to be re-runnable on another machine, and a path in the source
is the one thing that quietly stops it from being so.
"""
from __future__ import annotations

import os
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def _resolve(env: str, local: str, what: str) -> Path:
    value = os.environ.get(env)
    if value:
        return Path(value).expanduser().resolve()
    marker = _HERE / local
    if marker.exists():
        text = marker.read_text().strip()
        if text:
            return Path(text).expanduser().resolve()
    raise SystemExit(
        f"{what} not configured: export {env}=<path> or write the path into "
        f"tools/{local} (gitignored)")


def root() -> Path:
    """The directory holding ``dlpfc/``, ``tutorial/``, ``c3/`` …"""
    return _resolve("STATOOLS_DATA", ".data_root", "dataset root")


def data(*parts: str) -> str:
    """Absolute path of a dataset file, as a ``str``."""
    return str(root().joinpath(*parts))


def spatia(*parts: str) -> str:
    """Absolute path inside the Spatia workbench checkout, as a ``str``."""
    return str(_resolve("STATOOLS_SPATIA", ".spatia_root",
                        "workbench checkout").joinpath(*parts))
