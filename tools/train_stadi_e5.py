"""AE4 E5 whole-section training from raw counts. No held-out expression reads."""

import itertools
import sys
import time
from pathlib import Path

import numpy as np
from stadi_sections import Device, data

from statools._stadiffuser_input import _build_graph
from statools.kernels.stadiffuser._alignment import Pair, mutual
from statools.kernels.stadiffuser._counts import CountVAE, init_count


def make(dev, w, p, c, shared=None):
    src, dst, *_ = _build_graph(p[:, :2], 1.4)
    m = CountVAE(dev, len(p), w, src, dst, shared)
    m.counts(c)
    return m


def encode_all(models):
    for m in models:
        m.forward_count(np.ones((m.n, m.H), "f"), np.zeros((m.n, m.L), "f"))
    return [m.latent() for m in models]


def phase(dev, rng, d, w, root, weight=None):
    models = []
    for p, c in d:
        models.append(make(dev, w, p, c, models[0].shared_buffers() if models else None))
    paired = weight is not None
    pairs = [Pair(a, b) for a, b in itertools.pairwise(models)] if paired else []
    epochs = 300 if paired else 200
    step = 0
    start = time.perf_counter()
    for ep in range(epochs):
        if paired and ep % 50 == 0:
            matches = [mutual(x, y) for x, y in itertools.pairwise(encode_all(models))]
            print("pairs", [len(i) for i, j in matches])
        beta = 1.0 if paired else ep / 199
        for idx in range(len(models) - int(paired)):
            a = models[idx]
            a.lr = 5e-5 * (1 + np.cos(np.pi * ep / epochs))
            a.step_no = step
            for m in models[idx : idx + 1 + int(paired)]:
                mask = (rng.random((m.n, m.H), dtype=np.float32) >= 0.1) / np.float32(0.9)
                m.forward_count(mask, rng.standard_normal((m.n, m.L), dtype=np.float32))
            if paired:
                i, j = matches[idx]
                pair = pairs[idx]
                pair.extra(i, j, (i + rng.integers(1, a.n, len(i))) % a.n, weight)
                pair.b.backward_count(beta, True)
            a.backward_count(beta, paired)
            if paired:
                pair.average()
            a.reduce()
            a.apply()
            step += 1
        stats = np.stack([m.stats() for m in models[: len(models) - int(paired)]])
        if not np.isfinite(stats).all():
            raise ValueError("nonfinite E5 loss or gradient")
        if ep == 0 or (ep + 1) % 25 == 0:
            print(ep + 1, step, stats.mean(0), time.perf_counter() - start)
    z = np.concatenate(encode_all(models))
    w = models[0].params_now()
    print("latent", z.var(0).mean(), "weight", weight)
    np.savez(root / ("e5" if paired else "pre"), z=z, **w)
    for pair in pairs:
        pair.release()
    for m in reversed(models):
        m.release()
    return w, float(stats[:, 0].mean()) / 0.33 * 0.25


def fit(dev, seed):
    root = Path("exp") / str(seed)
    root.mkdir(parents=True)
    d = data(counts=True)
    assert sum(len(p) for p, c in d) == 8996
    rng = np.random.default_rng(seed)
    w, weight = phase(dev, rng, d, init_count(rng), root)
    print("triplet weight", weight)
    phase(dev, rng, d, w, root, weight)


if __name__ == "__main__":
    fit(Device(int(sys.argv[1])), int(sys.argv[2]))
