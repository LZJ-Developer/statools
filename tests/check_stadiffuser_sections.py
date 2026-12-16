"""Check the development protocol on artificial inputs, independent of fly.h5ad."""

import sys
from pathlib import Path

import numpy as np


def check():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from stadi_diffusion import encode, target, training_frame
    from stadi_metrics import bins, stats

    from statools.kernels.stadiffuser._alignment import mutual

    train = np.array([[0.0, 0.0, 0.0], [4.0, 7.0, 1.4], [2.0, 6.0, 4.2]])
    q = np.array([[0.0, -1.0, 0.7], [0.0, -1.0, 2.8]])
    codes, frame = training_frame(train, "quantized")
    np.testing.assert_array_equal(encode(train, 1.0, 0.1, "quantized", frame)[0], codes)
    other, _ = encode(q, 1.0, 0.1, "quantized", frame)
    assert other.min() >= 0 and other[0, 1] == codes[0, 1] - 1
    np.testing.assert_array_equal(other[:, 2], [7, 28])
    xy, _ = training_frame(train[:, :2], "continuous")
    np.testing.assert_array_equal(xy, np.tile(xy[:, :2], (1, 32)))
    rng = np.random.default_rng(141)
    z = rng.normal(size=(27, 32)).astype("f")
    z[:, 0] += 8.0
    for mode in ["scaled", "quantized", "direct"]:
        u, center, half = target(z, mode)
        np.testing.assert_allclose(u * half + center, z, atol=1e-6)
        if mode != "direct":
            np.testing.assert_allclose(u.min(0), -1, atol=1e-6)
            np.testing.assert_allclose(u.max(0), 1, atol=1e-6)
        else:
            np.testing.assert_array_equal(u, z)
    with np.testing.assert_raises(ValueError):
        target(z * 0, "scaled")
    i, j = mutual(np.ones((5, 3)), np.ones((6, 3)), 2)
    np.testing.assert_array_equal(i, np.arange(5))
    np.testing.assert_array_equal(j, np.zeros(5))
    p = np.repeat([[0.0, 0.0], [4.0, 0.0], [8.0, 0.0], [0.0, 4.0]], (5, 7, 4, 6), axis=0)
    b = bins(p, np.zeros(2))
    assert b.shape == (3, len(p))
    assert b[:, 12:16].sum() == 0
    y = rng.normal(size=(len(p), 3))
    y[:, 2] = 0
    a = y.copy()
    a[:, 0] = 0
    # Constant predicted genes remain in the average. Constant truth is excluded.
    r = stats(a, y, b)
    np.testing.assert_allclose([r["bin_r"], r["gene_r"]], [0.5, 0.5], atol=1e-12)
    print("PASS section controls")


if __name__ == "__main__":
    check()
