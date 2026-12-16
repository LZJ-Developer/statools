"""Carried device buffers vs a rebuild per batch: same numbers, measured time.

The batched paths rebuild the autoencoder / denoiser per sampled batch. The
weights and both Adam moments do not depend on the batch, so they are handed
to the next model (``shared=``) instead of being uploaded and read back every
step. This check holds the two designs to identical losses and parameters, on
a graph small enough to run on any GPU, and prints the per-step times so the
speedup is visible without a tutorial-scale run.

    python -m tests.check_stadiffuser_resident

The equivalence is the bar; the timings are a reading of this machine
(2026-12-03: autoencoder 105 -> 53 ms/batch, denoiser 613 -> 367 ms/step at
tutorial width, both bit-identical).
"""
from __future__ import annotations

import sys
import time

import numpy as np

from statools.kernels.core import Device
from statools.kernels.stadiffuser import (
    Autoencoder,
    Train,
    init_ae_weights,
    init_weights,
)

KW_AE = {"H": 128, "L": 32, "F": 64, "drop": 0.1, "lr": 1e-4, "wd": 1e-6,
         "max_norm": 5.0}
KW_DN = {"lr": 1e-4, "wd": 1e-6, "max_norm": 5.0}


def _graph(n, e, rng):
    return (rng.randint(0, n, e).astype(np.uint32),
            rng.randint(0, n, e).astype(np.uint32))


def check_autoencoder(dev, rng):
    n, G, m = 60, 240, 90
    xs = rng.negative_binomial(2, 0.3, size=(n, G)).astype(np.float32)
    w0 = init_ae_weights(rng, G, H=KW_AE["H"], L=KW_AE["L"], F=KW_AE["F"])

    def fresh():
        w = {k: np.array(v, copy=True) for k, v in w0.items()}
        state = {"m": {k: np.zeros_like(v) for k, v in w.items()},
                 "v": {k: np.zeros_like(v) for k, v in w.items()},
                 "step": 0}
        losses = []
        t = time.perf_counter()
        for _ in range(3):
            src, dst = _graph(m, 300, np.random.RandomState(5))
            ae = Autoencoder(dev, m, w, src, dst, **KW_AE)
            ae.set_optimizer(state)
            losses.append(float(ae.train_step(xs)[0]))
            w = ae.params_now()
            state = ae.optimizer_state()
            ae.release()
        return losses, w, time.perf_counter() - t

    def carried():
        shared = None
        losses = []
        t = time.perf_counter()
        for _ in range(3):
            src, dst = _graph(m, 300, np.random.RandomState(5))
            ae = Autoencoder(dev, m, w0, src, dst, shared=shared, **KW_AE)
            losses.append(float(ae.train_step(xs)[0]))
            shared = ae.shared_buffers()
            ae.release(keep_buffers=shared)
        train = Autoencoder(dev, m, w0, src, dst, shared=shared, **KW_AE)
        params = train.params_now()
        train.release(keep_buffers=shared)
        return losses, params, time.perf_counter() - t

    l_fresh, w_fresh, t_fresh = fresh()
    l_carried, w_carried, t_carried = carried()
    assert l_fresh == l_carried, (l_fresh, l_carried)
    for k in w_fresh:
        assert np.array_equal(w_fresh[k], w_carried[k]), k
    # A constant full graph needs only one upload, including the eval masks.
    src, dst = _graph(m, 300, np.random.RandomState(5))
    ae = Autoencoder(dev, m, w0, src, dst, **KW_AE)
    ae.set_input(xs)
    ae.set_masks(None)
    assert [float(ae.train_resident()[0]) for _ in range(3)] == l_fresh
    for k, value in ae.params_now().items():
        np.testing.assert_array_equal(value, w_fresh[k])
    ae.release()
    return 3, t_fresh, t_carried


def check_denoiser(dev, rng):
    n, steps = 160, 8          # 8 disjoint batches of 20, one per step
    latent = rng.randn(n, 32).astype(np.float32)
    # positional codes as `_quantise` emits them: one column per spatial axis
    codes = np.stack([np.arange(n) % 40, (np.arange(n) // 40) % 7],
                     axis=1).astype(np.float32)
    w0 = init_weights(rng)
    batches = [np.arange(i * 20, min(i * 20 + 20, n)) for i in range(steps)]
    noises = [np.random.RandomState(10 + i).randn(b.size * 32).astype(np.float32)
              for i, b in enumerate(batches)]
    tss = [np.random.RandomState(20 + i).randint(0, 1000, b.size)
           for i, b in enumerate(batches)]

    def fresh():
        w = {k: np.array(v, copy=True) for k, v in w0.items()}
        state = None
        losses = []
        t = time.perf_counter()
        for i, b in enumerate(batches):
            tr = Train(dev, b.size, w, codes[b], **KW_DN)
            if state is None:
                state = {"m": {k: np.zeros_like(v) for k, v in tr.params.items()},
                         "v": {k: np.zeros_like(v) for k, v in tr.params.items()},
                         "step": 0}
            tr.set_optimizer(state)
            losses.append(float(tr.train_step(latent[b].reshape(-1),
                                              noises[i], tss[i])[0]))
            w = {**{k: v for k, v in w.items() if k in tr.FROZEN},
                 **tr.params_now()}
            state = tr.optimizer_state()
            tr.release()
        return losses, w, time.perf_counter() - t

    def carried():
        shared = None
        losses = []
        t = time.perf_counter()
        for i, b in enumerate(batches):
            tr = Train(dev, b.size, w0, codes[b], shared=shared, **KW_DN)
            losses.append(float(tr.train_step(latent[b].reshape(-1),
                                              noises[i], tss[i])[0]))
            shared = tr.shared_buffers()
            tr.release(keep_buffers=shared)
        train = Train(dev, n, w0, codes, shared=shared, **KW_DN)
        params = {**{k: v for k, v in w0.items() if k in Train.FROZEN},
                  **train.params_now()}
        train.release(keep_buffers=shared)
        return losses, params, time.perf_counter() - t

    l_fresh, w_fresh, t_fresh = fresh()
    l_carried, w_carried, t_carried = carried()
    assert l_fresh == l_carried, (l_fresh, l_carried)
    for k in w_fresh:
        assert np.array_equal(w_fresh[k], w_carried[k]), k
    return steps, t_fresh, t_carried


def main():
    dev = Device()
    rng = np.random.RandomState(0)
    for name, (steps, t_fresh, t_carried) in (
            ("autoencoder", check_autoencoder(dev, rng)),
            ("denoiser", check_denoiser(dev, rng))):
        print(f"{name}: {steps} steps bit-identical; "
              f"rebuild {1000 * t_fresh / steps:.1f} ms/step, "
              f"carried {1000 * t_carried / steps:.1f} ms/step "
              f"({t_fresh / t_carried:.2f}x)")
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
