"""A tiny runner: every ``test_*`` function in this package, in file order.

No pytest -- the repository has no test dependency and should not gain one --
and no fixtures: a test is a function that takes no arguments and asserts.
Imports are explicit so the order is the same on every machine and a new file
is a one-line edit rather than a directory scan that silently changes meaning.

    python -m tests.quick              # every unit test
    python -m tests.quick mnn          # the tests whose name contains "mnn"

The exit code is the verdict. The runner also fails the run if ``wgpu`` ended
up in ``sys.modules``: the tier's whole contract is that it never builds a
device, and that is cheaper to check here than to diagnose in a test that
suddenly needs a card.

A comparison that could not run is not a pass. A test whose optional reference
library is absent declares that by raising :class:`SystemExit` with
:data:`tests.SKIP` (77, the same code the ``check_*`` scripts use) or by
calling :func:`skip`/:func:`require`. The runner counts those as **skipped**:
the summary prints them, and the exit code stays 0 because a developer may
legitimately not have an extra installed -- but the line never says every test
passed.

The older pattern, a test that catches ``ImportError`` and silently returns, is
caught too: a finder at the end of ``sys.meta_path`` records every module no
other finder could resolve, so a test that returns after a missing optional
import is reported as skipped instead of as a pass.

``MODULES`` stays hand-written; ``test_registration`` fails the run when a
``test_*.py`` file on disk is not in it, so a forgotten file is visible instead
of absent.
"""
import importlib
import importlib.abc
import inspect
import sys
import time
import traceback

from tests import SKIP

MODULES = (
    "test_catalog",
    "test_cards",
    "test_output_contract",
    "test_ai_ready",
    "test_upstream_index",
    "test_errors_schema",
    "test_mnn",
    "test_stamo_host",
    "test_stamo_fit",
    "test_stamo_entry_host",
    "test_stagate_host",
    "test_seareg_host",
    "test_seareg_regulatory",
    "test_stalocator_host",
    "test_stamarker_host",
    "test_stamapper_host",
    "test_check_stamapper_nan",
    "test_stadiffuser_host",
    "test_stax_host",
    "test_staligner_host",
    "test_stage_host",
    "test_stascan_host",
    "test_stavag_host",
    "test_skill",
    "test_stavelo_host",
    "test_prep",
    "test_capabilities",
    "test_scene",
    "test_scene_share",
    "test_methods",
    "test_resolve",
    "test_staging",
    "test_links",
    "test_verbs_host",
    "test_runrecord",
    "test_state",
    "test_events",
    "test_run_cli",
    "test_dependency_surface",
    "test_layering",
    "test_stacame_blocks",
    "test_version",
    "test_registration",
    "test_import_invariant",   # last: it reads sys.modules after everything ran
)


class _Skipped(Exception):
    """Raised by :func:`skip`; carries why the comparison could not run."""


def skip(reason=""):
    """Declare this test skipped, naming what is missing."""
    raise _Skipped(reason)


def require(*names):
    """Import each module, or skip the test naming the ones that are absent."""
    missing = []
    for name in names:
        try:
            importlib.import_module(name)
        except ImportError:
            missing.append(name)
    if missing:
        skip("not installed: " + ", ".join(missing))


class _MissingImportFinder(importlib.abc.MetaPathFinder):
    """The last finder on ``sys.meta_path``: what reaches it does not exist.

    A test written as ``try: import sklearn ... except ImportError: return``
    leaves no trace afterwards, so the runner reads the trace at import time
    instead. Only third-party names are kept; a missing standard-library module
    is a broken test, not an absent extra.
    """

    def __init__(self):
        self.names = set()

    def find_spec(self, fullname, path=None, target=None):
        # Only an import made *by a test module itself* counts. scipy and
        # scikit-learn probe dozens of optional peers while they load; those
        # failures are theirs to swallow, not a skipped comparison here.
        frame = sys._getframe(1)
        while frame is not None and frame.f_globals.get(
                "__name__", "").startswith("importlib"):
            frame = frame.f_back
        importer = "" if frame is None else frame.f_globals.get("__name__", "")
        if (importer.startswith(f"{__package__}.")
                and fullname.partition(".")[0] not in sys.stdlib_module_names):
            self.names.add(fullname)

    def take(self):
        """The names seen since the last call, sorted, and forget them."""
        seen = sorted(self.names)
        self.names.clear()
        return seen


_MISSING = _MissingImportFinder()
if _MISSING not in sys.meta_path:
    sys.meta_path.append(_MISSING)


def _tests():
    """Yield ``(label, function)`` for every public test in MODULES.

    A module that cannot be imported yields its exception instead of a function,
    so the failure is reported against that module and the rest still run.
    """
    for name in MODULES:
        try:
            mod = importlib.import_module(f"{__package__}.{name}")
        except Exception as exc:  # noqa: BLE001 -- report it as that module's failure
            yield f"{name}.<import>", exc
            continue
        for attr in sorted(vars(mod)):
            fn = getattr(mod, attr)
            if (attr.startswith("test_") and inspect.isfunction(fn)
                    and fn.__module__ == mod.__name__):
                yield f"{name}.{attr}", fn


def _summary(passed, skipped, failed, wall):
    line = f"{passed} passed, {skipped} skipped"
    if failed:
        line += f", {failed} failed"
    return f"\n{line} in {wall:.2f}s"


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    only = args[0] if args else ""
    t0 = time.perf_counter()
    total = passed = skipped = failed = 0
    for label, fn in _tests():
        if only and only not in label:
            continue
        total += 1
        _MISSING.take()   # forget imports made while collecting this module
        if isinstance(fn, BaseException):
            failed += 1
            print(f"FAIL  {label}", flush=True)
            # The three-argument form: the one-argument form is 3.10+, and a
            # failure reporter that raises on an older interpreter replaces
            # the failure with a TypeError about itself.
            traceback.print_exception(type(fn), fn, fn.__traceback__)
            continue
        try:
            fn()
        except _Skipped as exc:
            skipped += 1
            print(f"skip  {label}  ({exc})" if str(exc) else f"skip  {label}",
                  flush=True)
        except SystemExit as exc:
            if exc.code == SKIP:
                skipped += 1
                print(f"skip  {label}", flush=True)
            else:
                failed += 1
                print(f"FAIL  {label}", flush=True)
                traceback.print_exc()
        except Exception:  # noqa: BLE001 -- a failing test is any exception
            failed += 1
            print(f"FAIL  {label}", flush=True)
            traceback.print_exc()
        else:
            missed = _MISSING.take()
            if missed:
                # The test caught an ImportError and returned: its comparison
                # never ran, which is exactly what "skipped" has to mean.
                skipped += 1
                print(f"skip  {label}  (missing import: {', '.join(missed)})",
                      flush=True)
            else:
                passed += 1
                print(f"ok    {label}", flush=True)
    wall = time.perf_counter() - t0
    if not total:
        print(f"no unit test matched {only!r}")
        return 1
    print(_summary(passed, skipped, failed, wall))
    # Checked even when a test failed: the tier's contract is no device, and a
    # leaked wgpu import is a second, independent failure worth seeing.
    if "wgpu" in sys.modules:
        print("FAIL  the unit tier imported wgpu; it must run without a device")
        return 1
    return 1 if failed else 0
