"""The ``run`` command: execute one tool or verb and place its evidence on disk.

Kept separate from ``__main__`` dispatch so the command's input/output
transaction (fresh output directory, atomic writes, manifest and summary) has
one home and stays importable without the discovery commands.
"""
from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from statools import _runrecord
from statools._runrecord import MANIFEST_NAME


def _load_input(path):
    """``(data, inputs)`` from a ``.npz`` of arrays or an ``.h5ad``.

    The ``.npz`` form needs no optional dependency and is what a driver or a
    shell script can write: ``x``, ``coords``, and optionally ``genes``,
    ``truth``, ``spliced``/``unspliced``, or ``modalities.<name>.x`` rows.
    ``.h5ad`` goes through anndata, which is the ``[prep]`` extra.
    """
    from pathlib import Path

    import numpy as np

    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path) as z:
            flat = {k: z[k] for k in z.files}
        # A dotted key nests: `rna.x`, `rna.coords` is the two-modality form
        # stamo and stacame take, and it is the only way an npz can carry one.
        data = {}
        for k, v in flat.items():
            if k in ("genes", "truth", "var_names") and v.dtype.kind in "US":
                v = v.astype(str)
            node, parts = data, k.split(".")
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = v
        if "x" not in data and not any(isinstance(v, dict) for v in data.values()):
            raise SystemExit(f"{path} has no 'x' array; keys: {sorted(flat)}")
        return data, {str(path): "npz"}
    try:
        import anndata as ad
    except ImportError:
        raise SystemExit(
            f"{path.suffix} needs anndata; install statools[prep] or write "
            "an .npz with 'x' and 'coords'") from None
    adata = ad.read_h5ad(path)
    return adata, {str(path): "h5ad"}


def _summary_of(value):
    """A JSON-able view of a result: arrays become shape/dtype, not values."""
    import dataclasses

    import numpy as np

    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _summary_of(getattr(value, f.name))
                for f in dataclasses.fields(value)}
    if isinstance(value, np.ndarray):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, dict):
        return {str(k): _summary_of(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_summary_of(v) for v in value]
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    return value


def _is_adata_like(value) -> bool:
    """Whether ``value`` is an object a tool wrote into and handed back."""
    return all(hasattr(value, attr)
               for attr in ("uns", "obs", "obsm", "write_h5ad"))


def _write_adata(result, name, out, *, summary=None, summary_key=None,
                 find_summary=True, record=None, find_record=True,
                 expect_record=True) -> int:
    """Persist an in-place result: the object, its record, its summary.

    The in-place form returns the AnnData it wrote into, so there are no
    dataclass fields to collect. The object itself is the result
    (``results.h5ad``); its ``uns['statools']['record']`` is the manifest; and
    a tool that leaves its summary in ``uns`` (under its name or
    ``<name>_summary``) also gets ``summary.json``. A tool that left no record
    produced a result nobody can check, so the run names the missing file on
    stderr and in the printed JSON, and still exits 0: the computation
    finished, and "ran without evidence" is not "failed".
    """
    _atomic_write(out / "results.h5ad", result.write_h5ad)
    written = ["results.h5ad"]
    missing = []
    if summary is None and find_summary:
        if summary_key is not None:
            summary = result.uns.get(summary_key)
        else:
            wanted = {name.lower(), f"{name.lower()}_summary"}
            summary = next((v for k, v in result.uns.items()
                            if str(k).lower() in wanted), None)
    if summary is None:
        if find_summary:
            missing.append("summary.json")
    else:
        _atomic_write(out / "summary.json", lambda p: p.write_text(
            json.dumps(_summary_of(summary), ensure_ascii=False, indent=2,
                       default=str), encoding="utf-8"))
        written.append("summary.json")
    if record is None and find_record:
        meta = result.uns.get("statools")
        record = meta.get("record") if isinstance(meta, Mapping) else None
    # The manifest is written last: ``_OCCUPIED`` reads its presence as proof
    # that everything ahead of it reached the disk.
    if record is None:
        if expect_record:
            missing.append(MANIFEST_NAME)
            print(f"{name} left no uns['statools']['record']; "
                  f"{MANIFEST_NAME} was not written", file=sys.stderr)
    else:
        _atomic_write(out / MANIFEST_NAME,
                      lambda p: _runrecord.write(record, p))
        written.append(MANIFEST_NAME)
    _mark_complete(out)
    print(json.dumps({"tool": name, "out": str(out), "files": written,
                      "missing": missing}, ensure_ascii=False))
    return 0


def _write_verb_result(result, verb, method, out) -> int:
    """Persist a verb result using the run record of the method just run."""
    uns = result.uns
    meta = uns.get("statools") if isinstance(uns, Mapping) else None
    runs = meta.get("runs") if isinstance(meta, Mapping) else None
    record = runs.get(method) if isinstance(runs, Mapping) else None
    summary = None
    for key in (f"summary_{method}", f"{method}_summary"):
        if key in uns:
            summary = uns[key]
            break
    return _write_adata(result, verb, out, summary=summary, record=record,
                        find_record=False, find_summary=True)


# What ``run`` writes. ``_OCCUPIED`` is the proof that a *whole* run lives in
# the directory: ``_COMPLETE`` is written last by every run, and the manifest
# is written last by the runs that have a record, so either one marks a
# finished run rather than a crashed one. A directory holding only
# ``results.h5ad`` is a run that died inside the write, and the next run fills
# it instead of nesting beside it.
_RUN_FILES = (MANIFEST_NAME, "results.h5ad", "arrays.npz")
_COMPLETE = ".run-complete"
_OCCUPIED = (_COMPLETE, MANIFEST_NAME)
_CLAIM = ".run-lock"


def _fresh_out(out):
    """The directory this run writes into: ``out``, or a child if it is taken.

    A directory that already holds a finished run is another run's evidence.
    Overwriting it would destroy the only copy of a number somebody may be
    citing, and silently -- so the second run goes into a timestamped child and
    says so on stderr. A directory with other files in it is still this run's
    to use.

    Both decisions are check-then-act by nature, so both are claimed with an
    atomic primitive instead of by inspecting the directory twice:
    ``O_CREAT|O_EXCL`` on ``.run-lock`` takes ``out`` -- two runs that both
    read it as empty cannot both create that file -- and ``mkdir`` without
    ``exist_ok`` takes a timestamped child, because two runs in the same
    second compute the same name. ``run_cli`` drops the lock when the run
    ends; a run killed outright leaves it, so the next one nests rather than
    overwrites, which is the safe direction to be wrong in.
    """
    from datetime import UTC, datetime

    out.mkdir(parents=True, exist_ok=True)
    if not any((out / name).is_file() for name in _OCCUPIED) and _claim(out):
        return out
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    n = 0
    while True:
        target = out / (stamp if n == 0 else f"{stamp}-{n}")
        try:
            target.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            n += 1
            if n > 1000:
                raise RuntimeError(
                    f"{out} took 1000 runs within one second; move them out "
                    f"before running again") from None
            continue
        break
    print(f"{out} already holds a run; writing this one to {target}",
          file=sys.stderr)
    return target


def _claim(out) -> bool:
    """Take ``out`` for this process; ``False`` when another run holds it."""
    try:
        fd = os.open(out / _CLAIM, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    os.write(fd, f"{os.getpid()}\n".encode())
    os.close(fd)
    return True


def _release(out):
    """Give the directory back, so a later run may take it."""
    try:
        (out / _CLAIM).unlink()
    except FileNotFoundError:
        pass


def _atomic_write(path, write):
    """Place ``path`` whole: a crash leaves nothing, or the finished file.

    ``write`` fills the temporary name. A run that dies inside ``write_h5ad``
    otherwise leaves a truncated h5ad under the real name, which reads as a
    result until somebody opens it. The suffix is kept so the writer still
    picks its format from it (``np.savez`` appends ``.npz`` to a name that
    does not end with one).
    """
    tmp = path.with_name(f"{path.stem}.partial{path.suffix}")
    write(tmp)
    os.replace(tmp, path)


def _mark_complete(out):
    (out / _COMPLETE).write_text("", encoding="utf-8")


def _parse_links_flag(text):
    if text is None:
        return None
    if text.lstrip().startswith("{"):
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise TypeError("--links JSON must be an object of link_type -> key")
        return parsed
    return text


def run_cli(argv):
    """``python -m statools run <tool-or-verb> --in <file> --out <dir> ...``

    Runs one method entry point or one of the four verbs and writes what a
    reader needs to check the number: ``run.manifest.json`` (the record the
    tool/verb built), ``summary.json`` (the human summary, arrays reduced to
    shape), and ``arrays.npz`` (every ndarray the result carries, under its
    field name). A tool or verb handed an AnnData writes into it and returns
    it, so that form persists ``results.h5ad`` instead of ``arrays.npz``.

    Verb options: ``--method NAME`` (domain/align/dynamics), ``--links KEY`` or
    JSON ``{link_type: key}``, ``--key-added NAME``, and ``--params JSON``.
    The link verb takes ``--link-type NAME``, ``--key-added NAME`` and
    ``--params JSON``; its output is the object with the new Link. Verbs take
    a single AnnData input; multi-object mappings stay on the Python API.
    Exit 0 only when the result reached the disk; a run that left no record
    still exits 0 and names the missing manifest on stderr. An ``--out`` that
    already holds a manifest is not overwritten: this run writes into a
    timestamped child of it and says so on stderr.
    """
    import dataclasses

    import statools
    from statools._registry import TOOLS, VERBS
    from statools.errors import ToolError

    if not argv:
        print("usage: python -m statools run <tool-or-verb> --in <file> "
              "--out <dir> [--params JSON]", file=sys.stderr)
        return 2
    name = argv[0]
    if name not in TOOLS and name not in VERBS:
        print(f"unknown tool or verb {name!r}; tools: "
              + ", ".join(sorted(TOOLS)) + "; verbs: "
              + ", ".join(sorted(VERBS)), file=sys.stderr)
        return 2
    rest = argv[1:]

    def flag(f, default=None):
        if f not in rest:
            return default
        idx = rest.index(f)
        if idx + 1 >= len(rest):
            raise ValueError(f"{f} needs a value")
        return rest[idx + 1]

    try:
        path_in, path_out = flag("--in"), flag("--out")
        params = json.loads(flag("--params", "{}"))
        if not isinstance(params, dict):
            raise TypeError("--params must be a JSON object")
        is_verb = name in VERBS
        method = links = key_added = link_type = None
        if is_verb:
            if name == "link":
                if flag("--method") is not None or flag("--links") is not None:
                    raise ValueError("the link verb does not take --method/--links")
                link_type = flag("--link-type")
                key_added = flag("--key-added")
                if link_type is not None:
                    if "link_type" in params:
                        raise ValueError("pass link_type with --link-type or in "
                                         "--params, not both")
                    params["link_type"] = link_type
                if key_added is not None:
                    if "key_added" in params:
                        raise ValueError("pass key_added with --key-added or in "
                                         "--params, not both")
                    params["key_added"] = key_added
            else:
                method = flag("--method")
                if not method:
                    raise ValueError(f"{name} needs --method <method-id>; run "
                                     "'python -m statools schema "
                                     f"{name}' for the list")
                clash = sorted(set(params) & {"method", "links", "key_added"})
                if clash:
                    raise ValueError(f"pass {clash} as flags, not inside --params")
                links = _parse_links_flag(flag("--links"))
                key_added = flag("--key-added")
        elif any(f in rest for f in ("--method", "--links", "--key-added",
                                     "--link-type")):
            raise ValueError("--method/--links/--key-added/--link-type are "
                             "verb flags; direct tools take --params JSON")
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"run: {exc}", file=sys.stderr)
        return 2
    if not path_in or not path_out:
        print("run needs --in <file> and --out <dir>", file=sys.stderr)
        return 2

    data, _inputs = _load_input(path_in)
    try:
        if is_verb and name != "link":
            result = getattr(statools, name)(
                data, method=method, links=links, key_added=key_added,
                **params)
        else:
            result = getattr(statools, name)(data, **params)
    except ToolError as exc:
        print(json.dumps(exc.as_dict(), ensure_ascii=False, indent=2),
              file=sys.stderr)
        return 1

    out = _fresh_out(Path(path_out))
    try:
        if _is_adata_like(result):
            if name == "link":
                meta = result.uns.get("statools")
                table = meta.get("links") if isinstance(meta, Mapping) else None
                summary = {"links": sorted(table) if isinstance(table, Mapping)
                           else []}
                return _write_adata(result, name, out, summary=summary,
                                    find_summary=False, find_record=False,
                                    expect_record=False)
            if is_verb:
                return _write_verb_result(result, name, method, out)
            return _write_adata(result, name, out)
        arrays = {}
        if dataclasses.is_dataclass(result) and not isinstance(result, type):
            for f in dataclasses.fields(result):
                value = getattr(result, f.name)
                if isinstance(value, np.ndarray):
                    arrays[f.name] = value
        if arrays:
            _atomic_write(out / "arrays.npz",
                          lambda p: np.savez_compressed(p, **arrays))

        summary = _summary_of(result)
        record = summary.get("record") if isinstance(summary, dict) else None
        provenance = summary.get("provenance") if isinstance(summary, dict) else None
        if isinstance(provenance, dict) and "record" in provenance:
            record = provenance["record"]
        _atomic_write(out / "summary.json", lambda p: p.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8"))
        missing = []
        if record is not None:
            _atomic_write(out / MANIFEST_NAME,
                          lambda p: _runrecord.write(record, p))
        else:
            missing.append(MANIFEST_NAME)
            print(f"{name} left no provenance record; "
                  f"{MANIFEST_NAME} was not written", file=sys.stderr)
        _mark_complete(out)
        print(json.dumps({"tool": name, "out": str(out),
                          "arrays": sorted(arrays), "missing": missing},
                         ensure_ascii=False))
        return 0
    finally:
        _release(out)
