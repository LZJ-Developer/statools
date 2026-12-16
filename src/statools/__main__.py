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

from statools import __version__, _cli
from statools._registry import TOOLS, schema

run_cli = _cli.run_cli
_fresh_out = _cli._fresh_out
_COMPLETE = _cli._COMPLETE
_OCCUPIED = _cli._OCCUPIED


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


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
