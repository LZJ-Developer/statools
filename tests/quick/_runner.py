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
"""
import importlib
import inspect
import sys
import time
import traceback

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
    "test_runrecord",
    "test_state",
    "test_events",
    "test_run_cli",
    "test_dependency_surface",
    "test_layering",
    "test_import_invariant",   # last: it reads sys.modules after everything ran
)


def _tests():
    """Yield ``(label, function)`` for every public test in MODULES."""
    for name in MODULES:
        mod = importlib.import_module(f"{__package__}.{name}")
        for attr in sorted(vars(mod)):
            fn = getattr(mod, attr)
            if (attr.startswith("test_") and inspect.isfunction(fn)
                    and fn.__module__ == mod.__name__):
                yield f"{name}.{attr}", fn


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    only = args[0] if args else ""
    t0 = time.perf_counter()
    total = failed = 0
    for label, fn in _tests():
        if only and only not in label:
            continue
        total += 1
        try:
            fn()
        except Exception:  # noqa: BLE001 -- a failing test is any exception
            failed += 1
            print(f"FAIL  {label}", flush=True)
            traceback.print_exc()
        else:
            print(f"ok    {label}", flush=True)
    wall = time.perf_counter() - t0
    if not total:
        print(f"no unit test matched {only!r}")
        return 1
    print(f"\n{total - failed}/{total} unit tests passed in {wall:.2f}s")
    # Checked even when a test failed: the tier's contract is no device, and a
    # leaked wgpu import is a second, independent failure worth seeing.
    if "wgpu" in sys.modules:
        print("FAIL  the unit tier imported wgpu; it must run without a device")
        return 1
    return 1 if failed else 0
