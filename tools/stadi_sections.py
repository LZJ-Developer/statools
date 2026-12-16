"""Whole-section T4 research protocol. Run from a private experiment directory."""

import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from run_stadiffuser_gap import TRAIN as PLANES
from run_stadiffuser_gap import rows

from statools._stadiffuser_input import _build_graph
from statools.kernels.core import Device
from statools.kernels.stadiffuser import Autoencoder, init_ae_weights
from statools.prep import normalise

GAP = os.environ.get("STADI_GAP", "standard")
if GAP not in ("standard", "wide"):
    raise ValueError("STADI_GAP must be standard or wide")
WIDE = GAP == "wide"
TRAIN = tuple(i for i in PLANES if not WIDE or i not in (6, 8))
ROOT = Path("wide" if WIDE else "exp")
SIZE = 6789 if WIDE else 8996


def data(ids=TRAIN, counts=False):
    with h5py.File("fly.h5ad") as f:
        s = f["obs/slice_id"][:]
        p = f["obsm/spatial"][:]
        index = [np.flatnonzero(s == i) for i in ids]
        return [(p[i], rows(f, i) if counts else normalise(rows(f, i))) for i in index]


def plane(dev, p, w, shared=None):
    src, dst, *_ = _build_graph(p[:, :2], 1.4)
    return Autoencoder(dev, len(p), w, src, dst, shared=shared)


def forward(m, rng=None):
    masks = (
        None if rng is None else {key: rng.rand(m.e) >= prob for key, _, _, prob in m.gats if prob}
    )
    m.set_masks(masks)
    enc = m.dev.create_command_encoder()
    cp = enc.begin_compute_pass()
    m.forward_layers(cp)
    cp.end()
    m.dev.submit(enc)


def latents(models):
    for m in models:
        forward(m)
    return [m.latent() for m in models]


def fit(dev, seed, root):
    rng = np.random.RandomState(seed)
    d = data()
    assert sum(len(p) for p, x in d) == SIZE
    w = init_ae_weights(rng, 2000)
    models = []
    for p, x in d:
        m = plane(dev, p, w, models[0].shared_buffers() if models else None)
        m.set_input(x)
        models.append(m)
    print([(m.n, m.e) for m in models])
    start = time.monotonic()
    step = 0
    for ep in range(200):
        for m in models:
            m.lr = 5e-5 * (1 + np.cos(np.pi * ep / 200))
            m.step_no = step
            forward(m, rng)
            m.backward()
            m.reduce()
            m.apply()
            step += 1
        stats = np.stack([m.stats() for m in models])
        assert np.isfinite(stats).all()
        if ep < 3 or (ep + 1) % 10 == 0:
            print(ep + 1, step, stats.mean(0), time.monotonic() - start)
        if ep + 1 in (30, 100, 200):
            z = np.concatenate(latents(models))
            print("latent", z.var(0).mean(), (abs(z) > 1).mean())
            assert np.isfinite(z).all()
            np.savez(root / f"pre{ep + 1}", z=z, **m.params_now())
    for m in reversed(models):
        m.release()


if __name__ == "__main__":
    gpu, seed = map(int, sys.argv[1:])
    root = ROOT / str(seed)
    root.mkdir(parents=True)
    fit(Device(gpu), seed, root)
