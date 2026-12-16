"""Resolve the tutorial data root from STATOOLS_DATA or tools/.data_root."""
from __future__ import annotations

import os
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def root() -> Path:
    value = os.environ.get("STATOOLS_DATA")
    if value:
        return Path(value).expanduser().resolve()
    marker = _HERE / ".data_root"
    if marker.exists():
        text = marker.read_text().strip()
        if text:
            return Path(text).expanduser().resolve()
    raise SystemExit("Set STATOOLS_DATA or write the dataset root to tools/.data_root")


def data(*parts: str) -> str:
    """Absolute path of a dataset file, as a ``str``."""
    return str(root().joinpath(*parts))
