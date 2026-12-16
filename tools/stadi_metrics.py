"""AE4 observed mask, independently evaluated on spots and occupied XY bins."""

import sys

import numpy as np
from stadi_sections import ROOT, Device, data, normalise, plane


def bins(q, origin):
    _, idx, n = np.unique(
        np.floor((q[:, :2] - origin) / 4), axis=0, return_inverse=True, return_counts=True
    )
    m = (idx.reshape(1, -1) == np.arange(len(n))[:, None])[n >= 5].astype(float)
    return m / m.sum(1, keepdims=True)


def unit(a):
    x = a - a.mean(0)
    return x / np.maximum(np.linalg.norm(x, axis=0), 1e-12)


def stats(a, y, b):
    a, y = a.astype(float), y.astype(float)
    u, v = b @ a, b @ y
    return {
        "bin_r": (unit(u) * unit(v)).sum(0)[v.std(0) > 1e-12].mean(),
        "gene_r": (unit(a) * unit(y)).sum(0)[y.std(0) > 1e-12].mean(),
        "sd_ratio": np.sqrt(u.var(0).mean() / v.var(0).mean()),
    }


def weights(path):
    with np.load(path) as d:
        return {k: d[k] for k in d if k != "z"}


def reconstruct(dev, path, q, c):
    m = plane(dev, q, weights(path))
    _z, y = m.run(normalise(c))
    m.release()
    return y


if __name__ == "__main__":
    dev = Device(int(sys.argv[1]))
    q, c = data([7], True)[0]
    p = np.concatenate([p for p, _ in data()])
    b = bins(q, p[:, :2].min(0))
    print(len(q), len(b), p.min(0), p.max(0))
    for path in sorted(ROOT.glob(sys.argv[2])):
        y = reconstruct(dev, path, q, c)
        print(path, *stats(y, normalise(c), b).values())
