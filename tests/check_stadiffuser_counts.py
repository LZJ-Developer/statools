"""Independent double precision E5 likelihood, directional gradients and query invariance."""

import sys

import numpy as np
from scipy.special import expit, gammaln, softmax

from statools.kernels.core import Device
from statools.kernels.stadiffuser._counts import CountVAE, PointDecoder, init_count


def oracle(w, x, src, dst, mask, noise, beta):
    def linear(x, key):
        return x @ w[key + ".weight"].T + w[key + ".bias"]

    def act(x, key):
        y = (x - x.mean(1, keepdims=True)) / np.sqrt(x.var(1, keepdims=True) + 1e-5)
        y = y * w[key + ".weight"] + w[key + ".bias"]
        return y * expit(y)

    u = act(linear(np.log1p(x), "stem"), "sn") * mask
    proj = u @ w["gat.lin.weight"].T
    scores = proj[src] @ w["gat.att_src"] + proj[dst] @ w["gat.att_dst"]
    a = np.maximum(scores, 0.2 * scores)
    feat = np.stack([softmax(a[dst == j]) @ proj[src[dst == j]] for j in range(len(x))])
    feat = act(feat + w["gat.bias"], "act")
    m = linear(feat, "mean")
    lv = linear(feat, "logvar").clip(-12, 6)
    z = m + noise * np.exp(0.5 * lv)
    rho = softmax(linear(act(linear(z, "up"), "tn"), "tail"), axis=1)
    mu = rho * x.sum(1, keepdims=True)
    t = np.exp(w["logtheta"].clip(-8, 8))
    ll = (
        gammaln(t + x)
        - gammaln(t)
        - gammaln(1 + x)
        + t * np.log(t / (t + mu))
        + x * np.log(mu.clip(1e-12) / (t + mu))
    )
    obj = -ll.mean() + beta * 0.5 * (m * m + np.exp(lv) - 1 - lv).sum() / x.size
    return obj, m, z, np.log1p(1e4 * rho), -ll


def main(dev):
    rng = np.random.RandomState(830)
    n, g, h, l = 13, 80, 64, 32
    ids = np.arange(n, dtype=np.uint32)
    src = np.r_[ids, ids, np.roll(ids, 2)]
    dst = np.r_[ids, np.roll(ids, 1), ids]
    w = init_count(rng, g, h, l)
    w["logtheta"] = rng.uniform(-2, 2, g).astype("f")
    c = rng.poisson(0.8, (n, g)).astype(float)
    c[0] = 0
    c[4, 1] = 120
    mask = (rng.rand(n, h) > 0.1) / 0.9
    noise = rng.randn(n, l)
    beta = 0.73
    args = (c, src, dst, mask, noise, beta)
    wd = {k: v.astype(float) for k, v in w.items()}
    _, mu, z, y, nll = oracle(wd, *args)
    m = CountVAE(dev, n, w, src, dst)
    with np.testing.assert_raises(ValueError):
        m.counts(c + 0.5)
    m.counts(c)
    m.forward_count(mask, noise)
    m.backward_count(beta)
    m.reduce()
    np.testing.assert_allclose(m.latent(), mu, atol=4e-6)
    np.testing.assert_allclose(m.read("expr", c.shape), y, atol=1e-5)
    np.testing.assert_allclose(m.read("nll", c.shape), nll, atol=2e-5, rtol=3e-6)
    np.testing.assert_allclose(m.stats()[0], nll.mean(), atol=2e-6)
    grads = m.grads()
    errors = []
    for k, v in wd.items():
        # Direction with a strong signal, and one independent random projection.
        for d in (grads[k].astype(float), rng.randn(*v.shape)):
            d /= np.linalg.norm(d)
            eps = 1e-5
            f = [oracle({**wd, k: v + sign * eps * d}, *args)[0] for sign in (1, -1)]
            ref = (f[0] - f[1]) / (2 * eps)
            got = (grads[k] * d).sum()
            errors.append(abs(got - ref))
            np.testing.assert_allclose(got, ref, atol=2e-6, rtol=2e-4, err_msg=k)
    for idx in ([3], [2, 3, 8], [8, 3, 3, 1]):
        decoder = PointDecoder(dev, len(idx), w)
        np.testing.assert_allclose(decoder.decode(z[idx]), y[idx], atol=1e-5)
        decoder.release()
    m.apply()
    m.release()
    print("PASS E5", len(errors), "directional derivatives, max abs", max(errors))


if __name__ == "__main__":
    main(Device(*map(int, sys.argv[1:])))
