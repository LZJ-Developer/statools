"""The runner's module list is hand-written; this is what makes forgetting it fail.

``tests/quick/_runner.py`` imports modules by name so collection order is the
same on every machine. The cost of that choice is a new ``test_*.py`` that
nobody adds to ``MODULES``: it sits on disk, looks like a test, and never runs.
This file compares the directory with the constant, so the omission fails the
run instead of living silently beside the tests that do run.

Only membership is asserted. The explicit order in ``MODULES`` stays the
runner's to decide, including ``test_import_invariant`` last.
"""
import pathlib

from tests.quick import _runner

HERE = pathlib.Path(__file__).resolve().parent


def test_every_test_module_on_disk_is_registered():
    on_disk = {p.stem for p in HERE.glob("test_*.py") if p.is_file()}
    missing = sorted(on_disk - set(_runner.MODULES))
    assert not missing, (
        f"{', '.join(missing)} is under tests/quick but not in "
        f"_runner.MODULES, so it never runs")


def test_every_registered_module_exists():
    on_disk = {p.stem for p in HERE.glob("test_*.py") if p.is_file()}
    extra = sorted(set(_runner.MODULES) - on_disk)
    assert not extra, (
        f"_runner.MODULES names {', '.join(extra)}, which does not exist")
