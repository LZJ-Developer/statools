"""Host-side pieces of the SEAREG entry point; no device, no data files.

The engine is held against its reference by ``tests/check_seareg.py``. What is
checked here is the arithmetic that decides *which* peaks and *which* edges the
engine ever sees -- the peak window, the interval join, the normalisation and
the sampler's determinism -- because a wrong one of those changes the model's
input without changing any number the L2 driver compares.
"""
import numpy as np

from statools.seareg import (
    _block_adjacency,
    _coo,
    _filter_peaks,
    _interval,
    _readout,
    _Sampler,
)


def test_interval_accepts_the_three_spellings():
    assert _interval("chr1-100-200") == ("chr1", 100, 200)
    assert _interval("chr1:100-200") == ("chr1", 100, 200)
    assert _interval("chr1_100_200") == ("chr1", 100, 200)
    assert _interval("geneA") is None
    assert _interval("chr1-100") is None


def test_peak_window_drops_absent_and_ubiquitous_peaks():
    # 100 spots: the small-section ratio gives low=1, high=99.
    x = np.zeros((100, 4), np.float32)
    x[:50, 0] = 1.0          # present in half the spots -> kept
    x[:, 1] = 1.0            # everywhere -> dropped
    x[0, 2] = 1.0            # one spot -> kept
    # column 3 is empty -> dropped
    rows, cols, vals = _coo(x)
    stats, keep = _filter_peaks((rows, cols, vals), None, 100, 4)
    assert keep.tolist() == [True, False, True, False]
    assert stats["n_peak"] == 2
    assert stats["window"]["low"] == 1
    assert stats["window"]["high"] == 99
    assert stats["spot_degree"][0] == 2   # spot 0 keeps columns 0 and 2
    assert stats["peak_degree"].tolist() == [50, 1]


def test_peak_names_must_be_intervals():
    from statools.errors import ToolError

    x = np.ones((100, 2), np.float32)
    rows, cols, vals = _coo(x)
    try:
        _filter_peaks((rows, cols, vals), ["geneA", "geneB"], 100, 2)
    except ToolError as exc:
        assert exc.code == "invalid_peak_names"
    else:
        raise AssertionError("a gene matrix was accepted as a peak matrix")


def test_block_adjacency_is_symmetric_and_degree_normalised():
    # Two spots, one peak each, one shared peak: every node has degree 2.
    src, dst, att = _block_adjacency(
        np.array([0, 1, 0], np.int64), np.array([0, 0, 1], np.int64), 2, 2)
    assert src.tolist() == [0, 1, 0, 2, 2, 3]
    assert dst.tolist() == [2, 2, 3, 0, 1, 0]
    # degree: spot0=2, spot1=1, peak0=2, peak1=1
    expected = np.array([0.5, 1 / np.sqrt(2), 1 / np.sqrt(2),
                         0.5, 1 / np.sqrt(2), 1 / np.sqrt(2)])
    assert np.allclose(att, expected, atol=1e-6)


class _Csr:
    """The three fields `_Sampler` reads, built from a dense matrix."""

    def __init__(self, x):
        self.shape = x.shape
        nz = np.nonzero(x)
        order = np.lexsort((nz[1], nz[0]))
        rows = nz[0][order]
        self.indices = nz[1][order].astype(np.int64)
        counts = np.bincount(rows, minlength=x.shape[0])
        self.indptr = np.r_[0, np.cumsum(counts)].astype(np.int64)

    def nonzero(self):
        rows = np.repeat(np.arange(self.shape[0]), np.diff(self.indptr))
        return rows, self.indices


def test_sampler_is_seed_deterministic_and_collision_free():
    rng = np.random.default_rng(0)
    x = np.zeros((40, 60), np.float32)
    x[rng.random(x.shape) < 0.2] = 1.0
    csr = _Csr(x)
    first = _Sampler(csr, seed=7, shards=4, pn_r=3).at_epoch(0)
    again = _Sampler(csr, seed=7, shards=4, pn_r=3).at_epoch(0)
    other = _Sampler(csr, seed=8, shards=4, pn_r=3).at_epoch(0)
    assert len(first) == len(again) == 4
    for a, b in zip(first, again):
        assert np.array_equal(a["users"], b["users"])
        assert np.array_equal(a["positive"], b["positive"])
        assert np.array_equal(a["negative"], b["negative"])
    assert any(not np.array_equal(a["negative"], b["negative"])
               for a, b in zip(first, other))
    # A negative is never an observed positive for that user.
    observed = set(zip(*np.nonzero(x)))
    for batch in first:
        for u, p in zip(batch["users"], batch["negative"]):
            assert (int(u), int(p)) not in observed


def test_readout_is_row_normalised_then_projected():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(30, 64))
    out = _readout(z)
    assert out.shape == (30, 20)
    assert np.isfinite(out).all()
