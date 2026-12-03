"""One epoch (or step) per ported tool, against the golden run it replaces.

Each row's golden number is documented in `ROWS`: it is either a direct
same-shape measurement on the CUDA card, or the golden run's own training
timer divided by its unit count. The whole-run `wall_ms` sits next to it as an
upper bound -- it also carries h5ad load, graph build, clustering and I/O, and
for stagate it is three times the measured training (10.8 s vs 3.6 s of work).
Comparing against the wall instead would flatter the port by that factor.

Shapes follow the recorded run, not the tool's defaults: stax runs at 5000
genes (not 3000) on a 24,763-nnz graph, stage at 3000 genes and 512 per step
over 3639 spots (8 batches x 5000 epochs), stascan at 224x224 x 32.

The wgpu side is timed here at that shape: batches of `reps` steps closed by
one device sync, best of three batches. The sync is not decoration -- see
`timed()`.

    python -m tools.bench_tools
    python -m tools.bench_tools stage
"""
import sys
import time

import numpy as np

from statools.kernels.stacame_step import JointStep
from statools.kernels.stagate_epoch import Epoch
from statools.kernels.stage import Stage
from statools.kernels.stascan_net import StascanNet
from statools.kernels.stax import Stax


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


def timed(fn, dev, reps=5, batches=9):
    """(p10, median, p90) over `batches` batches of `reps`, each closed by a sync.

    The sync is the measurement: without it the host enqueues the whole batch
    and returns, and the number is the cost of encoding, not of running (a
    first attempt at this table read 1.25 ms/epoch for stagate that way, less
    than the two gemms the epoch contains).

    Three batches and a minimum is not enough on a shared machine: the same
    command read 4.05 ms and 6.16 ms/step for stage half an hour apart with no
    code change in between. Nine batches give a spread a reader can judge, and
    the median is what gets quoted -- the minimum is the one number that load
    can only lower.
    """
    for _ in range(3):
        fn()
    dev.sync()
    xs = []
    for _ in range(batches):
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        dev.sync()
        xs.append((time.perf_counter() - t0) / reps * 1e3)
    xs.sort()
    return (xs[int(0.1 * (len(xs) - 1))], xs[len(xs) // 2],
            xs[int(0.9 * (len(xs) - 1))])


def stagate():
    n, G = 3639, 3000
    src, dst = graph(n)
    ep = Epoch(counts(n, G), src, dst, H=512, L=30, lr=1e-3, wd=1e-4,
               max_norm=5.0)
    ep.dev.sync()
    return timed(ep.epoch, ep.dev), ep.dev


def stax():
    n, F = 3639, 5000            # the stax run's shape: 5000 HVGs, not 3000
    src, dst = graph(n, k=3)     # k=3 gives 25,470 directed edges; run has 24,763
    st = Stax(counts(n, F), src, dst, h=16, multiple=8, heads=2, seed=42)
    st.step()
    st.dev.sync()
    return timed(st.step, st.dev), st.dev


def stage(batch=512):
    """`batch` = 512 is the configured size; 455 is the golden run's own average
    (seven batches of 512 and one of 55 over 3639 spots), which is the fair
    like-for-like against its 6.06 ms/step."""
    B, G, K = batch, 3000, 1000
    np.random.seed(1234)
    rng = np.random.RandomState(1234)
    x = counts(B, G)
    co = rng.rand(B, 2).astype(np.float32)
    st = Stage(B, G, xd=2, seed=1234, lr=1e-3, n_proj=K)
    st.set_batch(x, co)
    st.dev.sync()
    return timed(lambda: st.step(update=True), st.dev, reps=10), st.dev


def stage_mixed():
    return stage(batch=455)


def stascan():
    net = StascanNet(4, batch=32, size=224)
    rng = np.random.RandomState(0)
    x = rng.uniform(0, 1, (32, 224, 224, 3)).astype(np.float32)
    y = rng.randint(0, 4, 32)
    net.train_step(x, y)
    net.dev.sync()
    return timed(lambda: net.train_step(x, y), net.dev, reps=5), net.dev


def stacame():
    """The joint epoch at the recorded run's shape: 21,986 spots over two
    species, merge_X's 200 PCA columns, the auxiliary PCA's 500, one graph of
    45k edges. Both models, the four MMD blocks and eight classifier passes
    are inside the timed call."""
    n, G, Ga, e = 21986, 200, 500, 45293
    rng = np.random.RandomState(0)
    src = rng.randint(0, n, e).astype(np.uint32)
    dst = rng.randint(0, n, e).astype(np.uint32)
    labels = np.array([0] * (n // 2) + [1] * (n - n // 2), np.uint32)
    T, half = 8000, n // 2
    a = rng.randint(0, half, T)
    mnn = (a, rng.randint(0, half, T), rng.randint(0, half, T))
    cross = (a, rng.randint(half, n, T), rng.randint(half, n, T))
    js = JointStep(counts(n, G), counts(n, Ga), src, dst, labels, mnn,
                   cross=cross, H=256, Ha=64, L=30, seed=42)
    js.step()
    js.dev.sync()
    return timed(js.step, js.dev, reps=2), js.dev


# name: (golden per unit, unit, wall per unit, where the golden number is from)
# `none` for the golden number means "no training-only figure recorded"; only
# the wall upper bound exists, and it is reported as such rather than as gold.
ROWS = {
    "stagate": (3.60, "epoch", 10.83,
                "measured on the card, same shape (survey 1.3)"),
    "stax": (20.19, "epoch", 33.78,
             "run train_s 6.058 / 300 epochs, full batch"),
    "stage": (6.06, "step", 6.06,
              "run 242.6 s / 40,000 steps (5000 ep x 8 batches of 512)"),
    "stage455": (6.06, "step", 6.06,
                 ("same run, but measured at its own average batch (455 rows: "
                  "7 x 512 + 1 x 55 over 3639 spots)")),
    "stacame": (343.0, "epoch", 343.0,
                ("measured on the card, same shape: both models, the four MMD "
                 "blocks, 3+3 classifier steps and the generator's read")),
    "stascan": (50.60, "step", 52.39,
                ("measured on the card in FP32, 224^2 x 32; the recorded run "
                 "ran bf16 (30.1 ms) and its pipeline was 51.7 ms/step")),
}


def main():
    only = sys.argv[1:]
    rows = [(n, f) for n, f in (("stagate", stagate), ("stax", stax),
                                ("stage", stage), ("stage455", stage_mixed),
                                ("stascan", stascan), ("stacame", stacame))
            if not only or n in only]
    if not rows:
        raise SystemExit(f"no such row; pick from {', '.join(ROWS)}")
    dev_seen = None
    print(f"{'tool':<9}{'unit':<7}{'wgpu med':>9}{'p10':>8}{'p90':>8}"
          f"{'golden':>8}{'ratio':>8}{'wall/unit':>11}   golden basis")
    for name, fn in rows:
        (p10, med, p90), dev = fn()
        dev_seen = dev_seen or dev.adapter.info.get("device")
        gold, unit, wall, how = ROWS[name]
        print(f"{name:<9}{unit:<7}{med:9.2f}{p10:8.2f}{p90:8.2f}"
              f"{gold:8.2f}{med / gold:7.2f}x{wall:10.2f}    {how}",
              flush=True)
    print(f"\nadapter: {dev_seen}; wgpu sides timed here, golden sides from "
          f"the runs (see module docstring)")


if __name__ == "__main__":
    main()
