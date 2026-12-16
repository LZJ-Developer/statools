"""Matched continuation after 200 epochs. The null arm keeps both reconstructions."""

import itertools
import sys
import time

import numpy as np
from stadi_metrics import weights
from stadi_sections import ROOT, Device, data, forward, latents, plane

from statools.kernels.stadiffuser._alignment import Pair, mutual


def align(dev, seed, weight):
    root = ROOT / str(seed)
    w = weights(root / "pre200.npz")
    rng = np.random.RandomState(seed + 100)
    models = []
    for p, x in data():
        m = plane(dev, p, w, models[0].shared_buffers() if models else None)
        m.set_input(x)
        models.append(m)
    z = latents(models)
    np.testing.assert_allclose(np.concatenate(z), np.load(root / "pre200.npz")["z"], atol=1e-5)
    pairs = [Pair(a, b) for a, b in itertools.pairwise(models)]
    start = time.monotonic()
    step = 0
    for ep in range(300):
        if ep % 50 == 0:
            z = latents(models)
            matches = [mutual(x, y) for x, y in itertools.pairwise(z)]
            print("mnn", ep, [len(i) for i, j in matches])
        for pair, (i, j) in zip(pairs, matches):
            a, b = pair.a, pair.b
            a.lr = 5e-5 * (1 + np.cos(np.pi * ep / 300))
            a.step_no = step
            forward(a, rng)
            forward(b, rng)
            n = (i + rng.randint(1, a.n, len(i))) % a.n
            pair.extra(i, j, n, weight)
            a.backward("triplet")
            b.backward("triplet")
            pair.average()
            a.reduce()
            a.apply()
            step += 1
        stats = a.stats()
        assert np.isfinite(stats).all()
        if ep == 0 or (ep + 1) % 10 == 0:
            print(ep + 1, step, stats, time.monotonic() - start)
        if ep + 1 in (10, 50, 300):
            z = np.concatenate(latents(models))
            assert np.isfinite(z).all()
            np.savez(root / f"w{weight}_{ep + 1}", z=z, **a.params_now())
    for pair in pairs:
        pair.release()
    for m in reversed(models):
        m.release()


if __name__ == "__main__":
    gpu, seed, weight = map(int, sys.argv[1:])
    align(Device(gpu), seed, weight)
