"""Where a unit of work goes: submits, dispatches, and what is left over.

Two prices were measured on this card (see `launch.py` and the survey's 2.1):

* an empty submit costs 58 us;
* the 2nd..Nth dispatch inside one submit costs **12.6 us each** when its
  uniform and bind group are cached -- and a trivial kernel run in a chain is
  **81 us**, because it has to wait for the previous kernel's writes.

The gap between those two numbers is the part fusion can remove: the launch,
and the write-then-read round trip between two kernels that could have been
one. So the question "is this port bound by compute or by overhead" has a
countable answer -- count dispatches per unit, price them at both ends, and
compare with the wall.

    python -m tools.microbench.count_passes
"""
import time

import numpy as np

from statools.kernels.stacame_step import JointStep
from statools.kernels.stagate_epoch import Epoch
from statools.kernels.stage import Stage
from statools.kernels.stascan_net import StascanNet

SUBMIT_US, DISPATCH_US, CHAIN_US = 58.0, 12.6, 81.0


def graph(n, k=2, seed=1):
    rng = np.random.RandomState(seed)
    pts = rng.rand(n, 3)
    d = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    nn = np.argsort(d, axis=1)[:, :k]
    src = np.concatenate([np.repeat(np.arange(n), k), nn.ravel(),
                          np.arange(n)]).astype(np.uint32)
    dst = np.concatenate([nn.ravel(), np.repeat(np.arange(n), k),
                          np.arange(n)]).astype(np.uint32)
    return src, dst


def counts(n, g, seed=3):
    rng = np.random.RandomState(seed)
    x = rng.negative_binomial(2, 0.3, size=(n, g)).astype(np.float32)
    return np.log1p(x / x.mean(1, keepdims=True)).astype(np.float32)


class Count:
    """Count dispatches and submits without timing them: timing the wrapper
    measures backpressure (the host blocking because the GPU is behind), not
    the host's own cost of encoding a command."""

    def __init__(self, dev):
        self.dispatch = self.submit = 0
        self.dev, self._d, self._s = dev, dev.dispatch, dev.queue.submit

        def dispatch(*a, **k):
            self.dispatch += 1
            return self._d(*a, **k)

        def submit(*a, **k):
            self.submit += 1
            return self._s(*a, **k)

        dev.dispatch, dev.queue.submit = dispatch, submit

    def restore(self):
        self.dev.dispatch, self.dev.queue.submit = self._d, self._s


def timeit(fn, dev, reps):
    """Best of three batches of `reps`, after three warm-ups -- and the unit
    count that comes with it, because the counter sees the warm-ups too. A
    first version divided by `reps` alone and read 165 dispatches per epoch
    for a tool that makes 50 (33 units ran, 10 were divided by)."""
    for _ in range(3):
        fn()
    dev.sync()
    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        dev.sync()
        best = min(best, (time.perf_counter() - t0) / reps * 1e3)
    return best, 3 + 3 * reps


def report(name, unit, count, n_units, wall_ms):
    disp, sub = count.dispatch / n_units, count.submit / n_units
    lo = (sub * SUBMIT_US + max(disp - sub, 0) * DISPATCH_US) / 1e3
    hi = (sub * SUBMIT_US + max(disp - sub, 0) * CHAIN_US) / 1e3
    print(f"{name:<9}{unit:<6}{disp:8.0f} {sub:6.1f} {wall_ms:9.2f} "
          f"{wall_ms / disp * 1e3:8.0f} {lo:7.2f} {hi:8.2f}"
          f"  {lo / wall_ms:4.0%} .. {hi / wall_ms:4.0%}")


def main():
    print(f"{'tool':<9}{'unit':<6}{'disp':>8}{'subm':>6}{'wall ms':>9}"
          f"{'us/disp':>8}{'floor lo':>7}{'floor hi':>8}  share")
    n = 3639
    src, dst = graph(n)
    ep = Epoch(counts(n, 3000), src, dst, H=512, L=30, lr=1e-3, wd=1e-4,
               max_norm=5.0)
    c = Count(ep.dev)
    wall, units = timeit(ep.epoch, ep.dev, reps=10)
    report("stagate", "epoch", c, units, wall)
    c.restore()

    B, G = 512, 3000
    rng = np.random.RandomState(1234)
    st = Stage(B, G, xd=2, seed=1234, lr=1e-3, n_proj=1000)
    st.set_batch(counts(B, G), rng.rand(B, 2).astype(np.float32))
    c2 = Count(st.dev)
    wall, units = timeit(lambda: st.step(update=True), st.dev, reps=10)
    report("stage", "step", c2, units, wall)
    c2.restore()

    net = StascanNet(4, batch=32, size=224)
    x = rng.uniform(0, 1, (32, 224, 224, 3)).astype(np.float32)
    y = rng.randint(0, 4, 32)
    c3 = Count(net.dev)
    wall, units = timeit(lambda: net.train_step(x, y), net.dev, reps=3)
    report("stascan", "step", c3, units, wall)
    c3.restore()

    # stacame's joint step at the recorded run's shape: counting, not timing,
    # so this row does not care what else the machine is doing
    ns, Gs, Gas, es = 21986, 200, 500, 45293
    rng2 = np.random.RandomState(0)
    js = JointStep(counts(ns, Gs), counts(ns, Gas),
                   rng2.randint(0, ns, es).astype(np.uint32),
                   rng2.randint(0, ns, es).astype(np.uint32),
                   np.array([0] * (ns // 2) + [1] * (ns - ns // 2), np.uint32),
                   (rng2.randint(0, ns // 2, 8000), rng2.randint(0, ns // 2, 8000),
                    rng2.randint(0, ns // 2, 8000)),
                   cross=(rng2.randint(0, ns // 2, 8000),
                          rng2.randint(ns // 2, ns, 8000),
                          rng2.randint(ns // 2, ns, 8000)),
                   H=256, Ha=64, L=30, seed=42)
    c4 = Count(js.dev)
    wall, units = timeit(js.step, js.dev, reps=3)
    report("stacame", "epoch", c4, units, wall)
    c4.restore()
    print(f"\nadapter: {js.dev.adapter.info.get('device')}")
    print("floor lo = dispatches at the 12.6 us batched price, floor hi = the "
          "same count at the 81 us chained-kernel price")


if __name__ == "__main__":
    main()
