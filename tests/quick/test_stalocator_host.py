"""The stalocator entry point's host helpers: join, scale, geometry.

The parts that run before the device are where this tool differs from stagate:
two objects instead of one, so the gene join is by name and the two blocks are
scaled separately; and the two unit-carrying numbers (``sf_coord``,
``rad_cutoff``) have data-derived defaults. Each of those is a place a silent
drift would not show up in a check of the model, so they are asserted here
against hand-computed answers.

``_standardise`` is the one worth writing down: scanpy's ``scale`` divides by
the *unbiased* standard deviation, and using the biased one instead is wrong by
sqrt(n/(n-1)) -- 1.00005 at 10,000 cells, which no test at tutorial scale would
notice, and 1.11 at 10 cells, which this one does.
"""
import numpy as np

from statools.errors import ToolError
from statools.stalocator import _normalise, _positions, _resolve_geometry, _standardise

# Three cells, two genes: gene 0 is constant, gene 1 varies.
SMALL = np.array([[5.0, 1.0], [5.0, 2.0], [5.0, 6.0]], np.float32)


def test_normalise_divides_by_the_row_total_and_logs():
    # Row sums are 6, 7, 11; to 1e4 and log1p.
    out = _normalise(SMALL)
    expected = np.log1p(SMALL / SMALL.sum(axis=1, keepdims=True) * 1e4)
    assert np.allclose(out, expected, rtol=1e-6)
    # An empty row stays zero instead of dividing by zero.
    empty = _normalise(np.array([[0.0, 0.0], [1.0, 3.0]], np.float32))
    assert np.array_equal(empty[0], np.zeros(2, np.float32))


def test_standardise_uses_the_unbiased_variance_scanpy_uses():
    out = _standardise(SMALL)
    mean = SMALL.mean(axis=0, dtype=np.float64)
    var = ((SMALL - mean) ** 2).sum(axis=0) / (SMALL.shape[0] - 1)
    std = np.sqrt(var)
    assert np.allclose(out[:, 1], (SMALL[:, 1] - mean[1]) / std[1], rtol=1e-5)
    # The biased form is a different number, so this test would catch the swap.
    biased = np.sqrt(((SMALL - mean) ** 2).mean(axis=0))
    assert not np.allclose(out[:, 1], (SMALL[:, 1] - mean[1]) / biased[1],
                           rtol=1e-3)
    # A constant gene scales to zero rather than to inf or NaN.
    assert np.array_equal(out[:, 0], np.zeros(3, np.float32))
    # The clip is scanpy's max_value=10: one 1.0 among 200 zeros is z ~ 14.
    spike = np.zeros((200, 1), np.float32)
    spike[-1, 0] = 1.0
    assert float(_standardise(spike).max()) == 10.0


def test_resolve_geometry_derives_both_numbers_from_the_section():
    # A 3x3 unit grid spanning 2 in each axis: sf = 2/2 = 1, spacing 1.
    grid = np.array([[i, j] for i in range(3) for j in range(3)], np.float64)
    sf, rad, p50 = _resolve_geometry(grid, None, None)
    assert (sf, rad) == (1.0, 1.0)
    assert p50 == 1.0
    # Explicit values pass through untouched; the measurement is still reported.
    assert _resolve_geometry(grid, 6000.0, 80.83) == (6000.0, 80.83, 1.0)
    # A degenerate section is refused instead of dividing by zero.
    try:
        _resolve_geometry(np.zeros((4, 2)), None, None)
    except ToolError as exc:
        assert exc.code == "coordinate_frame_mismatch", exc.code
    else:
        raise AssertionError("a zero-extent section must be refused")


def test_positions_join_by_name_and_refuse_a_missing_one():
    names = ["b", "a", "c"]
    assert _positions(names, np.array(["a", "c"])).tolist() == [1, 2]
    try:
        _positions(names, np.array(["a", "zzz"]))
    except ToolError as exc:
        assert exc.code == "incompatible_experiment", exc.code
    else:
        raise AssertionError("a name that is not in the panel must be refused")
