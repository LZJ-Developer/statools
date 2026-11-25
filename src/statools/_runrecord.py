"""The record of one computation: ``run.manifest.json``.

A number that leaves this package should say how it was made. The record holds
the three things a reader cannot reconstruct from the number alone:

* **params** -- the value *and* the rule that produced it. A default carried
  through unchanged says so ("tool default (unchanged)"); a value derived from
  the data carries the measurement it came from. That distinction is what lets
  a record answer "was this fitted to the slice, or copied from a habit?".
* **inputs / outputs** -- a sha256 over dtype, shape and bytes, so a second run
  can be compared to this one without opening either file.
* **environment / determinism** -- the interpreter, the package versions, the
  device, and how repeatable the result is; an ARI without a noise floor is an
  ambiguous number.

There is deliberately no verdict here. The producer can say *what it computed
and how stable it is*; whether that answers the question is not visible from
inside the package, so the field does not exist.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

SCHEMA = "statools.run/1"


def digest(arr) -> dict:
    """``{sha256, shape, dtype}`` over the array's dtype, shape and bytes.

    The dtype and shape go into the hash so an int32 matrix and the float32
    matrix of the same numbers do not collide -- they are not the same input.
    """
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(a.dtype.str.encode())
    h.update(repr(tuple(int(v) for v in a.shape)).encode())
    h.update(a.tobytes())
    return {"sha256": h.hexdigest(),
            "shape": [int(v) for v in a.shape],
            "dtype": a.dtype.str}


def param(value, rule: str, evidence=None) -> dict:
    """One parameter: the value, the rule that produced it, its evidence.

    ``rule`` is prose on purpose. The package knows why its default is what it
    is; a sidecar file of enumerated rule ids would only be a second place to
    keep that knowledge, and it would drift.
    """
    out = {"value": value, "rule": rule}
    if evidence is not None:
        out["evidence"] = evidence
    return out


def environment(device=None) -> dict:
    try:
        pkg = version("statools")
    except PackageNotFoundError:  # a checkout that was never installed
        pkg = "0+unknown"
    env = {"python": sys.version.split()[0], "numpy": np.__version__,
           "statools": pkg, "platform": platform.platform()}
    if device is not None:
        env["device"] = _plain(device)
    return env


def build(*, tool: str, params: dict, inputs: dict | None = None,
          outputs: dict | None = None, device=None,
          determinism: dict | None = None, model_inferred=(),
          upstream_commit: str | None = None, status: str = "completed",
          note: str | None = None) -> dict:
    """Assemble a manifest. ``status`` is the run's state, never a verdict."""
    m = {
        "schema": SCHEMA,
        "tool": tool,
        "status": status,
        "params": _plain(params),
        "inputs": _plain(inputs or {}),
        "outputs": _plain(outputs or {}),
        "environment": environment(device),
        "determinism": _plain(determinism or {"class": "unmeasured"}),
        "model_inferred": list(model_inferred),
    }
    if upstream_commit:
        m["upstream_commit"] = upstream_commit
    if note:
        m["note"] = note
    return m


def write(manifest: dict, path) -> Path:
    """Write ``manifest`` as JSON, creating its directory."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(_plain(manifest), indent=2) + "\n")
    return p


def _plain(v):
    """JSON-safe: numpy scalars and arrays become Python values."""
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, Path):
        return str(v)
    return v
