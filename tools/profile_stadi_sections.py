"""Fixed-input, paired replay of synchronous and resident T4 training paths."""

import sys
import time

import numpy as np
from stadi_diffusion import BATCH, coords, encode, target
from stadi_metrics import weights
from stadi_sections import ROOT, TRAIN, Device, data, forward, plane

from statools.kernels.stadiffuser._mlp import MLPTrain, init_mlp


def ae(dev, p, x, w, resident):
    m = plane(dev, p, w)
    m.set_input(x)
    rng = np.random.RandomState(78)

    def step():
        if resident:
            forward(m, rng)
            m.backward()
            m.reduce()
            m.apply()
        else:
            masks = {k: rng.rand(m.e) >= prob for k, _, _, prob in m.gats if prob}
            m.train_step(x, masks)

    result = measure(m, step, 9)
    m.release()
    return result


def denoiser(dev, pos, z, deferred):
    rng = np.random.RandomState(78)
    w = init_mlp(rng)
    m = MLPTrain(dev, BATCH, w, pos[:BATCH])

    def step():
        idx = rng.choice(len(z), BATCH, replace=False)
        dev.queue.write_buffer(m.b["spat"], 0, np.ascontiguousarray(pos[idx]))
        args = (z[idx], rng.randn(BATCH, 32), rng.randint(1000, size=BATCH))
        if deferred:
            m.forward_step(*args)
            m.backward()
            m.reduce()
            m.apply()
        else:
            m.train_step(*args)

    result = measure(m, step, 35)
    m.release()
    return result


def measure(m, step, k):
    times = []
    for _ in range(6):
        start = time.perf_counter()
        for _ in range(k):
            step()
        stat = m.stats()
        m.dev.queue.on_submitted_work_done_sync()
        times.append((time.perf_counter() - start) * 1000 / k)
    return np.median(times[1:]), dict(m.params_now(), stat=stat)


def main(dev):
    path = ROOT / "2024/pre200.npz"
    p, x = data([5])[0]
    z = target(np.load(path)["z"], "scaled")[0]
    pos, _ = encode(coords(TRAIN), 1.0, 0.1, "continuous")
    for fun, args in [(ae, (p, x, weights(path))), (denoiser, (pos, z))]:
        for order in [(False, True), (True, False)]:
            results = {mode: fun(dev, *args, mode) for mode in order}
            t, expected = results[False]
            u, actual = results[True]
            for key in expected:
                np.testing.assert_array_equal(actual[key], expected[key])
            print(fun.__name__, order, "ms/step", t, u, "speedup", t / u, "identical")


if __name__ == "__main__":
    main(Device(*map(int, sys.argv[1:])))
