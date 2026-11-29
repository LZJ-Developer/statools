"""The checker's verdict on a non-finite row: it must fail, not be swallowed.

``Rows`` folds every ratio into the worst with ``max``, and ``max`` keeps the
finite side of a NaN (every comparison with NaN is false).  Before this test a
NaN row printed FAIL and left ``worst`` finite, so ``check_stamapper`` exited 0
on a value it had just called wrong.  These rows run through the same ``Rows``
the check uses, and the verdict is read exactly as ``main`` reads it; the class
is imported, not a device, so no GPU is needed here.

The reproduction, on the checker itself: a NaN row must make
``.venv/bin/python -m tests.check_stamapper`` exit non-zero.
"""
import contextlib
import io
import math

import numpy as np

from tests.check_stamapper import Rows


def _exit_code(rows):
    """``main``'s decision, verbatim: a worst ratio below its bar is a pass."""
    return 0 if rows.worst < 1.0 else 1


def _add(got, want, floor_ref):
    rows = Rows()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rows.add("nan injection", got, want, floor_ref)
    return rows, out.getvalue()


def test_a_finite_row_still_passes():
    want = np.array([1.0, 2.0, 3.0])
    rows, text = _add(want, want, want)
    assert rows.worst == 0.0 and _exit_code(rows) == 0
    assert "ok" in text and "FAIL" not in text


def test_nan_in_the_measurement_fails_the_run():
    want = np.array([1.0, 2.0, 3.0])
    rows, text = _add(np.array([1.0, np.nan, 3.0]), want, want)
    assert math.isinf(rows.worst) and _exit_code(rows) == 1
    assert "FAIL" in text


def test_nan_in_the_reference_fails_the_run():
    got = np.array([1.0, 2.0, 3.0])
    rows, text = _add(got, np.array([1.0, np.nan, 3.0]), got)
    assert math.isinf(rows.worst) and _exit_code(rows) == 1
    assert "FAIL" in text


def test_nan_in_the_float32_floor_fails_the_run():
    # got and want are fine; only the witness the bar is measured from is not
    arr = np.array([1.0, 2.0, 3.0])
    rows, text = _add(arr, arr, np.array([1.0, np.nan, 3.0]))
    assert math.isinf(rows.worst) and _exit_code(rows) == 1
    assert "FAIL" in text


def test_an_infinity_is_not_finite_either():
    arr = np.array([1.0, 2.0, 3.0])
    rows, text = _add(np.array([1.0, np.inf, 3.0]), arr, arr)
    assert math.isinf(rows.worst) and _exit_code(rows) == 1
    assert "FAIL" in text


def test_the_witness_path_fails_on_a_nan():
    # the central-difference witnesses call record() directly
    rows = Rows()
    ok = rows.record(float("nan"), 1e-9, 2e-6, float("nan"))
    assert ok is False and math.isinf(rows.worst) and _exit_code(rows) == 1
