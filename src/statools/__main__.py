"""``python -m statools``: what an agent runs before it runs anything else.

    python -m statools doctor          # can this machine run the tools at all?
    python -m statools schema          # every registered tool, as JSON
    python -m statools schema stagate  # one tool
    python -m statools find velocity   # rank entry points by a query
    python -m statools find --category=mapping
    python -m statools acceptance      # each tool's upstream-parity class
    python -m statools skill           # render the agent skill into the package
    python -m statools skill --check   # exit 1 if the shipped skill is stale
    python -m statools skill --path    # print the plugin root a host loads
    python -m statools skill --install # render to ~/.claude/skills/statools

JSON on stdout, exit 0 only when the answer is "yes" / the schema was emitted.
``doctor`` is the first-run check: the usual way a fresh install fails is a
missing Vulkan ICD driver, which surfaces as an empty adapter list rather than
an error, so it is reported as a named failure with a fix.
"""
from __future__ import annotations

import json
import sys

from statools import __version__, _runrecord
from statools._registry import TOOLS, schema
from statools._runrecord import MANIFEST_NAME


def _importable(name: str) -> bool:
    from importlib.util import find_spec

    try:
        return find_spec(name) is not None
    except (ImportError, ValueError):  # a broken or half-installed package
        return False


def doctor() -> tuple[dict, int]:
    import numpy
    import wgpu

    report = {"version": __version__, "numpy": numpy.__version__,
              "wgpu": wgpu.__version__, "registry": len(TOOLS),
              # Optional engines, one per extra in pyproject: a tool that needs
              # one says so in its failure code and fix, so a missing engine is
              # not a broken install -- but the reader should be able to see
              # which ones are here without running a tool to find out.
              "optional": {"mclust_py": _importable("mclust_py"),   # [cluster]
                           "scanpy": _importable("scanpy"),         # [prep]
                           "sklearn": _importable("sklearn"),       # [knn]
                           "lightgbm": _importable("lightgbm"),     # [lgbm]
                           "h5py": _importable("h5py")}}            # [keras]
    try:
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    # Any exception here is the driver, not this package's bug: wgpu raises its
    # own error type, a missing ICD raises OSError, and a broken loader raises
    # ImportError -- the one answer that matters is "tell the user to install
    # the driver", so none of them may escape as a traceback.
    except Exception as exc:  # noqa: BLE001
        report.update(adapter=None, ok=False,
                      fix="install the GPU vendor's Vulkan driver "
                          "(on NVIDIA: the driver package provides "
                          "/etc/vulkan/icd.d/nvidia_icd.json)",
                      error=f"{type(exc).__name__}: {exc}")
        return report, 1
    if adapter is None:
        report.update(adapter=None, ok=False,
                      fix="no Vulkan adapter found; check `vulkaninfo` and the "
                          "ICD files in /etc/vulkan/icd.d/")
        return report, 1
    info = adapter.info
    report.update(ok=True, adapter={
        "device": info.get("device"),
        "vendor": info.get("vendor"),
        "driver": info.get("description"),   # the driver version string
        "type": info.get("adapter_type"),
        "backend": info.get("backend_type"),
    })
    return report, 0


def main(argv: list[str]) -> int:
    """Dispatch one command, logging the call when a log was asked for.

    The log is written here rather than in each command so that the count a
    cold-start measurement reads covers every way an agent can reach this
    package -- discovery calls included, which is what makes the number about
    the interface rather than about the tool.
    """
    from statools import _events

    cmd = argv[0] if argv else "schema"
    code = _dispatch(cmd, argv[1:])
    _events.log(cmd, argv[1:], code)
    return code


def _dispatch(cmd: str, rest: list[str]) -> int:
    if cmd == "doctor":
        report, code = doctor()
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return code
    if cmd == "find":
        from statools._catalog import CATEGORIES, list_tools, search

        terms = [a for a in rest if not a.startswith("--category=")]
        cat = next((a.split("=", 1)[1] for a in rest
                    if a.startswith("--category=")), None)
        query = " ".join(terms)
        hits = list_tools(cat) if not query else search(query, k=None)
        if cat is not None:
            hits = [h for h in hits if h["category"] == cat]
        print(json.dumps({"query": " ".join(terms) or None,
                          "category": cat,
                          "categories": sorted(CATEGORIES),
                          "hits": hits}, ensure_ascii=False, indent=2))
        return 0
    if cmd == "acceptance":
        # The parity claim per tool, as the card states it. The numbers live
        # in docs/acceptance.md; this is the one query an agent or a reviewer
        # runs to see which claims are exact, which are inside a spread, and
        # which are structural or partial.
        rows = [{"tool": tid, **TOOLS[tid]["card"]["fidelity"]}
                for tid in sorted(TOOLS)]
        if "--json" in rest:
            print(json.dumps({"schema": "statools.acceptance/1",
                              "tools": rows}, ensure_ascii=False, indent=2))
        else:
            width = max(len(r["tool"]) for r in rows)
            for row in rows:
                # The evidence pointer is the command's reason to exist: an
                # agent that sees "close" has to reach the numbers behind it.
                # The class itself needs no re-check here -- Fidelity refuses
                # an unknown one at import, so a bad row cannot exist.
                print(f"{row['tool']:<{width}}  {row['class']:<14}  "
                      f"{row['note']}  [{row['evidence']}]")
        return 0
    if cmd == "schema":
        which = rest[0] if rest else None
        print(json.dumps(schema(which), ensure_ascii=False, indent=2))
        return 0
    if cmd == "skill":
        from pathlib import Path

        from statools._skill import DEFAULT_ROOT, bare, check_skill, write_skill

        root = DEFAULT_ROOT
        if "--out" in rest:
            root = Path(rest[rest.index("--out") + 1])
        if "--path" in rest:
            # The plugin root, for a host that loads one whole: Claude Code's
            # `--plugin-dir` and the Agent SDK's `plugins` option read the same
            # directory. Printing it keeps the layout a fact of this package
            # rather than of whoever copies it.
            print(root)
            return 0
        if "--install" in rest:
            # Where Claude Code reads personal skills. A user who installed the
            # wheel has no repository to symlink from, so the command renders
            # the same document one level up from a plugin's `skills/`.
            target = (Path(rest[rest.index("--to") + 1]) if "--to" in rest
                      else Path.home() / ".claude" / "skills" / "statools")
            written = write_skill(target, bare())
            print(f"installed {len(written)} file(s) under {target}")
            print("restart Claude Code or run /reload-skills to pick it up")
            return 0
        if "--check" in rest:
            stale = check_skill(root)
            if stale:
                print(f"skill is stale: {len(stale)} file(s) differ from the "
                      f"registry:\n  " + "\n  ".join(stale), file=sys.stderr)
                print("run: python -m statools skill", file=sys.stderr)
                return 1
            print(f"skill matches the registry ({len(check_skill(root))} stale)")
            return 0
        written = write_skill(root)
        print(f"wrote {len(written)} file(s) under {root}")
        return 0
    if cmd == "run":
        return run_cli(rest)
    print(f"unknown command {cmd!r}; try: doctor | schema | find | "
          f"acceptance | skill | run", file=sys.stderr)
    return 2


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


def _write_adata(result, name, out) -> int:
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
    import json

    result.write_h5ad(out / "results.h5ad")
    written = ["results.h5ad"]
    missing = []
    record = result.uns.get("statools", {}).get("record")
    if record is None:
        missing.append(MANIFEST_NAME)
        print(f"{name} left no uns['statools']['record']; "
              f"{MANIFEST_NAME} was not written", file=sys.stderr)
    else:
        _runrecord.write(record, out / MANIFEST_NAME)
        written.append(MANIFEST_NAME)
    wanted = {name.lower(), f"{name.lower()}_summary"}
    summary = next((v for k, v in result.uns.items()
                    if str(k).lower() in wanted), None)
    if summary is None:
        missing.append("summary.json")
    else:
        (out / "summary.json").write_text(
            json.dumps(_summary_of(summary), ensure_ascii=False, indent=2,
                       default=str))
        written.append("summary.json")
    print(json.dumps({"tool": name, "out": str(out), "files": written,
                      "missing": missing}, ensure_ascii=False))
    return 0


# What ``run`` writes. Presence of any of them says "a run lives here"; a tool
# that leaves no record still leaves one of the other two, and overwriting
# either is the same silent loss.
_RUN_FILES = (MANIFEST_NAME, "results.h5ad", "arrays.npz")


def _fresh_out(out):
    """The directory this run writes into: ``out``, or a child if it is taken.

    A directory that already holds a run's files is another run's evidence.
    Overwriting them would destroy the only copy of a number somebody may be
    citing, and silently -- so the second run goes into a timestamped child and
    says so on stderr. A directory with other files in it is still this run's
    to use.
    """
    from datetime import UTC, datetime

    out.mkdir(parents=True, exist_ok=True)
    if not any((out / name).is_file() for name in _RUN_FILES):
        return out
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    target, n = out / stamp, 1
    while target.exists():
        n += 1
        target = out / f"{stamp}-{n}"
    target.mkdir(parents=True)
    print(f"{out} already holds a run; writing this one to {target}",
          file=sys.stderr)
    return target


def run_cli(argv):
    """``python -m statools run <tool> --in <file> --out <dir> [--params JSON]``

    Runs one entry point and writes what a reader needs to check the number:
    ``run.manifest.json`` (the record the tool built), ``summary.json`` (the
    human summary, arrays reduced to shape), and ``arrays.npz`` (every ndarray
    the result carries, under its field name). A tool handed an AnnData writes
    into it and returns it, so that form persists ``results.h5ad`` instead of
    ``arrays.npz``. Exit 0 only when the result reached the disk; a tool that
    left no record still exits 0 and names the missing manifest on stderr.
    An ``--out`` that already holds a manifest is not overwritten: this run
    writes into a timestamped child of it and says so on stderr.
    """
    import dataclasses
    import json
    from pathlib import Path

    import numpy as np

    import statools
    from statools._registry import TOOLS

    if not argv:
        print("usage: python -m statools run <tool> --in <file> --out <dir> "
              "[--params JSON]", file=sys.stderr)
        return 2
    name = argv[0]
    if name not in TOOLS:
        print(f"unknown tool {name!r}; tools: " + ", ".join(sorted(TOOLS)),
              file=sys.stderr)
        return 2
    rest = argv[1:]

    def flag(f, default=None):
        return rest[rest.index(f) + 1] if f in rest else default

    path_in, path_out = flag("--in"), flag("--out")
    if not path_in or not path_out:
        print("run needs --in <file> and --out <dir>", file=sys.stderr)
        return 2
    params = json.loads(flag("--params", "{}"))
    data, _inputs = _load_input(path_in)

    result = getattr(statools, name)(data, **params)

    out = _fresh_out(Path(path_out))
    if _is_adata_like(result):
        return _write_adata(result, name, out)
    arrays = {}
    if dataclasses.is_dataclass(result) and not isinstance(result, type):
        for f in dataclasses.fields(result):
            value = getattr(result, f.name)
            if isinstance(value, np.ndarray):
                arrays[f.name] = value
    if arrays:
        np.savez_compressed(out / "arrays.npz", **arrays)

    summary = _summary_of(result)
    record = summary.get("record") if isinstance(summary, dict) else None
    provenance = summary.get("provenance") if isinstance(summary, dict) else None
    if isinstance(provenance, dict) and "record" in provenance:
        record = provenance["record"]
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    missing = []
    if record is not None:
        _runrecord.write(record, out / MANIFEST_NAME)
    else:
        missing.append(MANIFEST_NAME)
        print(f"{name} left no provenance record; "
              f"{MANIFEST_NAME} was not written", file=sys.stderr)
    print(json.dumps({"tool": name, "out": str(out),
                      "arrays": sorted(arrays), "missing": missing},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
