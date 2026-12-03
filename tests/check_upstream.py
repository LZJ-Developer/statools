"""``upstream/`` is the copy ``upstream/MANIFEST.json`` records.

The patched trees beside this package exist for one purpose: the L0t
comparisons read the authors' own code. A silent edit to one of them would turn
that comparison into a comparison of our copy against itself, and nothing in
the ports would notice -- which is why the manifest hashes every file and this
check is mechanical.

    python -m tests.check_upstream

Exit 0 when every tree is the recorded copy, 77 when there is no ``upstream/``
in this checkout (a wheel has none), 1 otherwise. The digest, the exclusion
rules and the "added file" test are the same ones the manifest was recorded
with, so this proves the trees, not merely that some files exist.

A hash alone does not prove the release contains a file: a vendored tree's own
``.gitignore`` can keep part of it out of the index, so the working tree matches
the manifest while a clean clone never receives it. Every recorded path must
therefore also be tracked, read from ``git ls-files``. A checkout without a git
index -- an sdist, or no git installed -- cannot answer that question; it says
so and the hash check alone decides.
"""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "upstream" / "MANIFEST.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def keep(path: Path, base: Path, skip_dir: re.Pattern, suffixes: tuple) -> bool:
    rel = path.relative_to(base)
    if any(skip_dir.match(part) for part in rel.parts[:-1]):
        return False
    if path.name in (".git", ".DS_Store"):
        return False
    return not path.name.endswith(suffixes)


def git_tracked(root: Path):
    """The repository-relative paths git tracks under ``root``, or ``None``.

    ``None`` means git could not answer -- no ``.git`` (an sdist) or no git
    binary -- so the caller reports that the tracking check was skipped instead
    of reading a missing index as "nothing is tracked".
    """
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"],
            capture_output=True, check=False,
        )
    except FileNotFoundError:
        return None
    if out.returncode != 0:
        return None
    return {p for p in out.stdout.decode("utf-8", "surrogateescape").split("\0") if p}


def untracked_error(tool_id: str, rel: str, tracked) -> str | None:
    """The failure line when recorded path ``rel`` is absent from the index."""
    if tracked is not None and rel not in tracked:
        return f"{tool_id}: untracked {rel}"
    return None


def main() -> int:
    if not MANIFEST.is_file():
        print("SKIP: no upstream/ in this checkout")
        return 77
    manifest = json.loads(MANIFEST.read_text())
    excluded = manifest["excluded"]
    skip_dir = re.compile(excluded["dirs"], re.DOTALL)
    suffixes = tuple(excluded["suffixes"])
    tracked = git_tracked(ROOT)
    if tracked is None:
        print("NOTE: no git index here (sdist, or git absent); "
              "recorded paths were not checked for tracking")

    bad, checked = [], 0
    for tool in manifest["tools"]:
        base = ROOT / "upstream" / tool["vendor_dir"] / tool["source_dir"]
        recorded = tool["files"]
        for name, want in recorded.items():
            path = base / name
            checked += 1
            if not path.is_file():
                bad.append(f"{tool['id']}: missing {name}")
                continue
            if (got := sha256(path)) != want:
                bad.append(f"{tool['id']}: changed {name} ({got[:12]})")
            rel = path.relative_to(ROOT).as_posix()
            if line := untracked_error(tool["id"], rel, tracked):
                bad.append(line)
        if base.is_dir():
            for path in base.rglob("*"):
                if path.is_file() and keep(path, base, skip_dir, suffixes):
                    rel = path.relative_to(base).as_posix()
                    if rel not in recorded:
                        bad.append(f"{tool['id']}: added {rel}")
        else:
            bad.append(f"{tool['id']}: tree missing under {base}")

    for line in bad[:20]:
        print(line)
    if len(bad) > 20:
        print(f"... and {len(bad) - 20} more")
    trees = len(manifest["tools"])
    print(f"upstream: {trees - len({b.split(':')[0] for b in bad})}/{trees} "
          f"trees match the manifest ({checked} files)")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
