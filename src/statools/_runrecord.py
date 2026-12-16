"""The record of one computation: ``run.manifest.json``.

A number that leaves this package should say how it was made. The record holds
the three things a reader cannot reconstruct from the number alone:

* **params** -- the value *and* the rule that produced it. A default carried
  through unchanged says so ("tool default (unchanged)"); a value derived from
  the data carries the measurement it came from. That distinction is what lets
  a record answer "was this fitted to the slice, or copied from a habit?".
* **inputs / outputs** -- a sha256 over dtype, shape and content, so a second
  run can be compared to this one without opening either file.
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
import struct
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from statools._version import __version__ as _pkg_version

SCHEMA = "statools.run/1"
MANIFEST_NAME = "run.manifest.json"     # the file a run leaves beside its output


def digest(arr) -> dict:
    """``{sha256, shape, dtype}`` over the array's dtype, shape and content.

    The dtype and shape go into the hash so an int32 matrix and the float32
    matrix of the same numbers do not collide -- they are not the same input.
    String and object arrays are encoded element by element instead of through
    ``tobytes()``: on an object array that method writes the element pointers,
    so two equal label arrays built separately hashed differently and the
    digest changed from one process to the next.
    """
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(a.dtype.str.encode())
    h.update(repr(tuple(int(v) for v in a.shape)).encode())
    if a.dtype.kind in "USO":
        h.update(_element_bytes(a))
    else:
        h.update(a)                     # the buffer itself; tobytes() copies
    return {"sha256": h.hexdigest(),
            "shape": [int(v) for v in a.shape],
            "dtype": a.dtype.str}


def _element_bytes(a: np.ndarray) -> bytes:
    """Content bytes for a string or object array.

    Each element is framed as a one-letter kind tag, its payload length and
    its payload, so the encoding is unambiguous and ``'a'`` in an object array
    cannot collide with ``1`` or with the missing-value marker. String content
    is UTF-8; surrogate escapes are passed through because numpy's ``<U``
    dtype can hold lone code points that strict UTF-8 rejects.
    """
    out = bytearray()
    for i, v in enumerate(a.reshape(-1).tolist()):
        tag, body = _one_element(v, i)
        out += tag + len(body).to_bytes(8, "little") + body
    return bytes(out)


def _one_element(v, index: int):
    """``(kind tag, payload)`` for one element of a string or object array."""
    if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)):
        return b"m", b""                       # explicit missing marker
    if isinstance(v, str):
        return b"s", v.encode("utf-8", "surrogatepass")
    if isinstance(v, bytes):
        return b"b", v
    if isinstance(v, (bool, np.bool_)):
        return b"o", b"\x01" if v else b"\x00"
    if isinstance(v, (int, np.integer)):
        return b"i", str(int(v)).encode("ascii")
    if isinstance(v, (float, np.floating)):
        return b"f", struct.pack("<d", float(v))
    raise TypeError(
        f"digest() cannot encode element {index} of type "
        f"{type(v).__name__} in an object array; it hashes strings, bytes, "
        f"bools, integers, floats and missing values by content, and an "
        f"arbitrary object has no content that is stable across processes")


def flat(params: dict) -> dict:
    """The ruled params table reduced to its values.

    ``provenance["params"]`` is what a caller reads for a quick look; the
    record is the same table with each value's rule beside it. Deriving the
    first from the second is what keeps "was this a default or a choice?"
    answerable: two hand-written tables per tool let a value and its rule
    disagree, and let a key exist in one and not the other.
    """
    return {k: (v["value"] if isinstance(v, dict) and "value" in v else v)
            for k, v in params.items()}


def _ruled(tool: str, params: dict) -> dict:
    """Refuse a bare value: every record param carries the rule that made it."""
    bare = sorted(k for k, v in params.items()
                  if not (isinstance(v, dict) and "value" in v))
    if bare:
        raise TypeError(
            f"{tool}: record params {bare} carry a bare value; build the "
            "table with `_record.param(value, rule)` so the record says why "
            "the number is what it is")
    return params


def rule_for(fn, name: str, value) -> str:
    """Whether ``value`` is the signature's default, carried through unchanged.

    Read off the entry point's own signature, so the rule cannot describe a
    default the function does not have. One copy serves all fourteen tools;
    the per-module copies had already started to differ in wording.
    """
    import inspect

    dflt = inspect.signature(fn).parameters[name].default
    return "tool default (unchanged)" if value == dflt else "caller"


def domains_rule(fn, n_domains, *, tutorial=None, detail=None) -> str:
    """What the record says about a domain count.

    The default is the tutorial's own count, and "tool default" would hide
    that it is a convention copied from one dataset rather than something read
    off this slice. A count chosen by the engine carries its clause; a count
    typed by the caller says so.
    """
    if n_domains is None:
        return "engine's BIC sweep (see evidence)"
    import inspect

    dflt = inspect.signature(fn).parameters["n_domains"].default
    if n_domains != dflt:
        return "caller"
    # ``tutorial``/``detail`` are the tool's own fact (what its default is,
    # and the case it does not hold for); inferring them from the tool name
    # is how the count ends up described by a sentence about another slice.
    base = tutorial or "the tutorial's count (comparable to a published ARI)"
    return f"{base}; {detail}" if detail else base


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


#: Optional engines a tool may reach for, keyed by the module that gets
#: imported and mapped to the distribution the version comes from. An engine
#: is recorded only when this process actually imported it: the version that
#: matters is the one that ran, not the one installed somewhere.
_ENGINES = {
    "scanpy": "scanpy",
    "skmisc": "scikit-misc",
    "mclust_py": "pymclustR",
    "sklearn": "scikit-learn",
    "lightgbm": "lightgbm",
    "h5py": "h5py",
    "anndata": "anndata",
    "pandas": "pandas",
    "scipy": "scipy",
}


def _dist_version(dist: str):
    try:
        return version(dist)
    except PackageNotFoundError:
        return None


def environment(device=None) -> dict:
    # The same answer ``statools.__version__`` gives, from the same module: a
    # record that says 0+unknown while the package says 0.3.0 makes the number
    # untraceable, and it did on every uninstalled checkout.
    pkg = _pkg_version
    engines = {}
    for module, dist in _ENGINES.items():
        if module in sys.modules:
            engines[dist] = _dist_version(dist) or "unknown"
    env = {"python": sys.version.split()[0], "numpy": np.__version__,
           "statools": pkg, "platform": platform.platform(),
           # The kernel stack is part of the result: two wgpu versions can
           # compile the same WGSL differently.
           "wgpu": _dist_version("wgpu"),
           "dependencies": engines}
    if device is not None:
        env["device"] = _plain(device)
    return env


def build(*, tool: str, params: dict, inputs: dict | None = None,
          outputs: dict | None = None, device=None,
          determinism: dict | None = None, model_inferred=(),
          upstream_commit: str | None = None, note: str | None = None) -> dict:
    """Assemble a manifest.

    ``status`` is fixed at ``"completed"``, and the parameter that used to set
    it is gone. A record is written when a run finishes and never when one
    stops, so ``"completed"`` was the only value any caller could honestly
    pass, and the knob offered a way to write a manifest describing a run that
    never got there -- the one thing a record must not do. The field stays: it
    is in ``statools.run/1`` and a reader checks it.
    """
    m = {
        "schema": SCHEMA,
        "tool": tool,
        "status": "completed",
        "params": _plain(_ruled(tool, params)),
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


def fingerprint(manifest: dict) -> str:
    """sha256 over a record's canonical JSON: the handle a chain points at.

    Sorted keys and compact separators, so two runs that produced the same
    record hash the same regardless of insertion order. A chain stores this
    and nothing else -- a pointer, not a copy, or every record would grow by
    the length of the history behind it.
    """
    body = json.dumps(_plain(manifest), sort_keys=True,
                      separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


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
