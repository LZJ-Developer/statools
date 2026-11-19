"""Is this machine's dataset collection actually the one the drivers expect?

``tools/_data.py`` answers "where is the data"; this answers "is it there, and
is it the right version". The L2 drivers fail one dataset at a time, which is
fine when you are running one driver and useless when you have just copied
9 GB onto a new machine and want to know what did not come with it.

    python tools/data_check.py                 # problems only + summary
    python tools/data_check.py --all           # every entry
    python tools/data_check.py --only seareg   # substring filter on path
    python tools/data_check.py --root /mnt/ax  # check a candidate root
    python tools/data_check.py --no-shape      # size only (no h5py open)
    python tools/data_check.py --json          # machine-readable
    python tools/data_check.py --refresh       # re-read bytes/link/shape, rewrite the manifest
    python tools/data_check.py --lint          # validate the manifest only (no data needed)

Exit code is the verdict, in the same four states as ``tests/check_*.py``:

    0   every entry present and verified
    77  something is absent or could not be verified -- not a pass
    1   a file is present but wrong (size or shape mismatch)
    2   the manifest itself is malformed

``--strict`` turns 77 into 1 for callers that refuse to accept "unverified".

The manifest is ``docs/datasets/manifest.json``; ``docs/datasets/INDEX.md`` is
the prose appendix, not the criterion. Regenerate the manifest when data is
added -- see the note at the top of that file.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE.parent / "docs" / "datasets" / "manifest.json"


class ManifestError(Exception):
    """The manifest is missing or does not describe what the checker expects."""


def load_manifest(path: Path) -> dict:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ManifestError(f"manifest not found: {path}") from None
    except json.JSONDecodeError as exc:
        raise ManifestError(f"manifest is not valid JSON ({path}): {exc}") from None
    problems = []
    if manifest.get("schema") != 1:
        problems.append(f"schema is {manifest.get('schema')!r}, expected 1")
    groups = manifest.get("groups")
    entries = manifest.get("entries")
    if not isinstance(groups, dict):
        problems.append("'groups' must be an object")
    if not isinstance(entries, list) or not entries:
        problems.append("'entries' must be a non-empty list")
    seen = set()
    for i, entry in enumerate(entries or []):
        where = f"entries[{i}]"
        if not isinstance(entry, dict):
            problems.append(f"{where} is not an object")
            continue
        rel = entry.get("path")
        if not isinstance(rel, str) or not rel:
            problems.append(f"{where} has no 'path'")
            continue
        if Path(rel).is_absolute() or ".." in Path(rel).parts:
            problems.append(f"{where}.path must stay inside the root: {rel}")
        if rel in seen:
            problems.append(f"duplicate path: {rel}")
        seen.add(rel)
        if not isinstance(entry.get("group"), str) or entry["group"] not in (groups or {}):
            problems.append(f"{where}.group is not a declared group: {rel}")
        if "bytes" in entry and not isinstance(entry["bytes"], int):
            problems.append(f"{where}.bytes must be an integer: {rel}")
        shape = entry.get("shape", [0, 0])
        if shape is not None and (
            not isinstance(shape, list)
            or len(shape) != 2
            or not all(isinstance(v, int) for v in shape)
        ):
            problems.append(f"{where}.shape must be [rows, cols] or null: {rel}")
    if problems:
        raise ManifestError("manifest is malformed:\n  " + "\n  ".join(problems))
    return manifest


def read_shape(path: Path):
    """``X`` shape from an h5ad, or ``None`` when it has no ``X``."""
    import h5py

    with h5py.File(path) as handle:
        x = handle.get("X")
        if x is None:
            return None
        if hasattr(x, "shape"):
            return [int(v) for v in x.shape]
        return [int(v) for v in x.attrs["shape"]]


def dump_manifest(manifest: dict, path: Path) -> None:
    """Write the manifest with one entry per line so a refresh diffs readably."""
    head = {k: v for k, v in manifest.items() if k != "entries"}
    text = json.dumps(head, ensure_ascii=False, indent=1)[:-2] + ',\n "entries": [\n'
    text += ",\n".join(
        "  " + json.dumps(e, ensure_ascii=False) for e in manifest["entries"]
    )
    text += "\n ]\n}\n"
    path.write_text(text, encoding="utf-8")


def refresh(manifest: dict, root: Path) -> int:
    """Re-read bytes/link/shape from disk for every entry that still exists.

    The curated fields -- path, group, and the group's source/used_by -- are
    left alone; only what the disk can answer is rewritten. A file that has
    disappeared keeps its entry and is reported, because dropping it would
    quietly lower the bar.
    """
    changed, gone, unreadable = 0, [], []
    for entry in manifest["entries"]:
        target = root / entry["path"]
        if not target.exists():
            gone.append(entry["path"])
            continue
        before = dict(entry)
        entry["bytes"] = target.stat().st_size
        if target.is_symlink():
            entry["link"] = os.readlink(target)
        else:
            entry.pop("link", None)
        if entry["path"].endswith(".h5ad"):
            try:
                entry["shape"] = read_shape(target)
            except ImportError:
                unreadable.append(f"{entry['path']} (h5py not installed)")
                continue
            except Exception as exc:  # noqa: BLE001 - report, keep the old shape
                unreadable.append(f"{entry['path']} ({type(exc).__name__}: {exc})")
                continue
        if entry != before:
            changed += 1
    dump_manifest(manifest, MANIFEST)
    print(f"refreshed {MANIFEST}: {changed} entries changed, "
          f"{len(manifest['entries'])} total")
    for rel in gone:
        print(f"  MISSING (kept in the list) {rel}")
    for line in unreadable:
        print(f"  UNREADABLE {line}")
    return 1 if unreadable else (77 if gone else 0)


def check(manifest: dict, root: Path, only: str, want_shape: bool) -> list[dict]:
    results = []
    for entry in manifest["entries"]:
        rel = entry["path"]
        if only and only not in rel:
            continue
        target = root / rel
        row = {"path": rel, "group": entry["group"]}
        if not target.exists():
            row["state"] = "missing"
            row["detail"] = (
                f"symbolic link points to {entry['link']}" if entry.get("link")
                else "not on disk"
            )
            results.append(row)
            continue
        size = target.stat().st_size
        row["bytes"] = size
        if entry.get("bytes") is not None and size != entry["bytes"]:
            row["state"] = "wrong-size"
            row["detail"] = f"{size} bytes on disk, manifest says {entry['bytes']}"
            results.append(row)
            continue
        # 只有 .h5ad 有 "X" 可比；.h5（motif 注释）与 .zip（原始件）核到大小为止。
        if not rel.endswith(".h5ad") or not want_shape or entry.get("shape") is None:
            row["state"] = "ok"
            results.append(row)
            continue
        expected = entry["shape"]
        try:
            shape = read_shape(target)
        except ImportError:
            row["state"] = "unverified"
            row["detail"] = "h5py not installed; shape unverified"
            results.append(row)
            continue
        except Exception as exc:  # noqa: BLE001 - a corrupt file is a finding, not a crash
            row["state"] = "unreadable"
            row["detail"] = f"{type(exc).__name__}: {exc}"
            results.append(row)
            continue
        row["shape"] = shape
        if shape != expected:
            row["state"] = "wrong-shape"
            row["detail"] = f"X is {shape}, manifest says {expected}"
        else:
            row["state"] = "ok"
        results.append(row)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", help="data root to check (default: same resolution as tools/_data.py)")
    parser.add_argument("--manifest", default=str(MANIFEST), help="manifest path")
    parser.add_argument("--only", default="", help="substring filter on the relative path")
    parser.add_argument("--all", action="store_true", help="print entries that are fine too")
    parser.add_argument("--no-shape", action="store_true", help="skip opening h5ad files")
    parser.add_argument("--json", action="store_true", help="emit JSON")
    parser.add_argument("--lint", action="store_true",
                        help="only validate the manifest (no data needed); used by ci_local.sh")
    parser.add_argument("--refresh", action="store_true",
                        help="re-read bytes/link/shape from disk and rewrite the manifest")
    parser.add_argument("--strict", action="store_true", help="treat 'unverified' as a failure")
    args = parser.parse_args(argv)

    try:
        manifest = load_manifest(Path(args.manifest))
    except ManifestError as exc:
        print(exc, file=sys.stderr)
        return 2

    if args.lint:
        print(f"manifest ok: {len(manifest['entries'])} entries, "
              f"{len(manifest['groups'])} source groups")
        return 0
    if args.root:
        root = Path(args.root).expanduser().resolve()
    else:
        sys.path.insert(0, str(HERE))
        from _data import root as configured_root

        try:
            root = configured_root()
        except SystemExit as exc:
            print(f"{exc}\n(use --root to check a candidate directory)", file=sys.stderr)
            return 77

    if not root.is_dir():
        print(f"data root does not exist: {root}", file=sys.stderr)
        return 77

    if args.refresh:
        return refresh(manifest, root)

    results = check(manifest, root, args.only, want_shape=not args.no_shape)
    if not results:
        print(f"--only {args.only!r} matched nothing in the manifest", file=sys.stderr)
        return 2
    counts: dict[str, int] = {}
    for row in results:
        counts[row["state"]] = counts.get(row["state"], 0) + 1

    if args.json:
        print(json.dumps({"root": str(root), "counts": counts, "entries": results},
                         ensure_ascii=False, indent=1))
    else:
        print(f"data root: {root}")
        for row in results:
            if row["state"] == "ok" and not args.all:
                continue
            label = row["state"].upper()
            line = f"  {label:<12} {row['path']}"
            if row.get("detail"):
                line += f"  ({row['detail']})"
            print(line)
        print(
            f"\nverified {counts.get('ok', 0)}, "
            f"missing {counts.get('missing', 0)}, "
            f"wrong {counts.get('wrong-size', 0) + counts.get('wrong-shape', 0) + counts.get('unreadable', 0)}, "
            f"unverified {counts.get('unverified', 0)}"
        )
        if counts.get("unverified"):
            print("形状未验证：装 h5py（pip install h5py）或去掉 --no-shape 后再跑。")

    if counts.get("wrong-size") or counts.get("wrong-shape") or counts.get("unreadable"):
        return 1
    if counts.get("missing") or counts.get("unverified"):
        return 1 if args.strict else 77
    return 0


if __name__ == "__main__":
    sys.exit(main())
