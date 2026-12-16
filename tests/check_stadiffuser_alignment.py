"""Device gradients vs independently accumulated float64 triplets and parameter means."""

import sys

import numpy as np

from statools.kernels.core import Device
from statools.kernels.stadiffuser import Autoencoder, init_ae_weights
from statools.kernels.stadiffuser._alignment import Pair, mutual


def check(dev):
    rng = np.random.RandomState(154)
    w = init_ae_weights(rng, 80, H=64, F=64)

    def make(size, shared=None):
        ids = np.arange(size, dtype=np.uint32)
        return Autoencoder(dev, size, w, ids, ids, H=64, F=64, shared=shared)

    a = make(37)
    b = make(43, a.shared_buffers())
    pair = Pair(a, b)
    x, y = [m.run(rng.rand(m.n, 80).astype("f"))[0].astype(float) for m in (a, b)]
    d = np.linalg.norm(x[:, None] - y, axis=2)
    i, j = mutual(x, y)
    expected = []
    for r in range(len(x)):
        cand = [s for s in d[r].argsort()[:15] if r in d[:, s].argsort()[:15]]
        if cand:
            expected.append((r, cand[0]))
    np.testing.assert_array_equal(np.column_stack((i, j)), expected)
    n = rng.randint(1, len(x), len(i))
    n = (n + i) % len(x)
    grads = {}
    for weight in [1.0, 0.0, 0.25]:
        pair.extra(i, j, n, weight)
        xa, yb = np.zeros_like(x), np.zeros_like(y)
        loss = []
        for r, s, t in zip(i, j, n):
            u, v = x[r] - y[s] + 1e-6, x[r] - x[t] + 1e-6
            l, h = np.linalg.norm(u), np.linalg.norm(v)
            loss.append(max(l - h + 1, 0))
            if l - h + 1 > 0:
                xa[r] += u / l - v / h
                xa[t] += v / h
                yb[s] -= u / l
        stored = dev.read("D", (len(i), 4), scope=pair.work)
        np.testing.assert_allclose(stored[:, 2], loss, atol=3e-6)
        for m, ref in ((a, xa), (b, yb)):
            got = m.read("triplet", ref.shape)
            delta = np.max(np.abs(got - 2 * weight / len(i) * ref))
            print("triplet max abs", delta)
            assert delta < 2e-7
            m.backward("triplet")
        ga, gb = a.grads(), b.grads()
        pair.average()
        grads[weight] = a.grads()
        for k, g in grads[weight].items():
            np.testing.assert_allclose(g, (ga[k].astype(float) + gb[k]) * 0.5, atol=2e-7)
    # The addition belongs exactly at the encoder output. A missing call
    # or a factor of two is invisible to a test of the scatter alone.
    key = "encoder.0.norm2.weight"
    bias = w["encoder.0.norm2.bias"]
    extra = (((x - bias) * xa).sum(0) + ((y - bias) * yb).sum(0)) / (w[key].astype(float) * len(i))
    for weight in (1.0, 0.25):
        diff = grads[weight][key] - grads[0.0][key]
        np.testing.assert_allclose(diff, weight * extra, atol=2e-6)
        for k in grads[weight]:
            if k.startswith(("decoder.", "out_gat.")):
                np.testing.assert_array_equal(grads[weight][k], grads[0.0][k])
    pair.release()
    b.release()
    a.release()


if __name__ == "__main__":
    check(Device(*map(int, sys.argv[1:])))
