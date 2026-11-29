"""The manifest names the release contents, so the git index must hold them too.

``tests/check_upstream.py`` hashes every vendored file, which proves the
working tree matches the manifest but not that a clean clone receives it: a
tree's own ``.gitignore`` can hide part of it from ``git add``, and the hash
then records a file the index never carried. That is the stadiffuser
``scripts/`` hole -- 13/13 only because the checker read the working tree.

These assert the two halves of the guard: a manifest path git does not track is
reported by name, and a checkout without a git index degrades to "untracked
check skipped" instead of raising.
"""
import shutil
import subprocess
import tempfile
from pathlib import Path

from tests.check_upstream import git_tracked, untracked_error


def test_an_untracked_manifest_path_is_reported_by_name():
    line = untracked_error("stadiffuser",
                           "upstream/stadiffuser/STADiffuser/scripts/main.py",
                           {"upstream/stadiffuser/STADiffuser/scripts/__init__.py"})
    assert line == ("stadiffuser: untracked "
                    "upstream/stadiffuser/STADiffuser/scripts/main.py"), line


def test_a_tracked_path_is_silent():
    assert untracked_error("t", "upstream/a/T/keep.py",
                           {"upstream/a/T/keep.py"}) is None


def test_without_a_git_index_the_tracking_check_is_silent():
    # ``None`` is how git_tracked says it could not answer; the hash check
    # alone decides, so no path is reported as untracked.
    assert untracked_error("t", "upstream/a/T/x.py", None) is None


def test_git_tracked_returns_none_outside_a_repository():
    with tempfile.TemporaryDirectory() as tmp:
        assert git_tracked(Path(tmp)) is None


def test_git_tracked_reads_what_the_index_holds():
    if shutil.which("git") is None:
        return
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        (root / "kept.py").write_text("")
        (root / "loose.py").write_text("")
        subprocess.run(["git", "-C", str(root), "add", "kept.py"], check=True)
        tracked = git_tracked(root)
        assert tracked is not None
        assert "kept.py" in tracked, tracked
        assert "loose.py" not in tracked, tracked
