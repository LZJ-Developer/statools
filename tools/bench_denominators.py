"""The tools that had no same-unit denominator: port time at the golden
shape, beside the golden run's own training timer.

`bench_tools.py` covers the five tools whose denominator could be measured on
the card (stagate, stax, stage, stascan, stacame). The rest had only a wall
clock, which sets a per-unit *upper bound* on the golden side and therefore a
*lower bound* on the ratio -- it can flatter the port by 3x (stagate's 10.8 s
wall against 3.6 s of training). This file closes six of them (stavelo,
stamarker, staligner, stamapper, stadiffuser, stamo); stalocator's denominator
is its run's `train_s`, and seareg is measured by its two drivers
(`run_l2_seareg.py` / `run_torch_seareg.py`), because both already report
ms/step.

* the port side is built at the **golden run's shape** (from
  `runs/<tool>/summary.json` + `job.json`), not the tool's defaults and not the
  port's L2 shape, and timed the way `bench_tools.timed` times: batches of
  `reps` units closed by one device sync, 9 batches, median (p10/p90 shown).
* the golden side is the run's **own training timer**, never wall/unit:
  `summary.timings.train_s`, or the upstream trainer's tqdm progress bar where
  the run did not record a timer, or its `runtime.csv` for stamarker.

Every row prints the source of its golden number. A row without one would
print `?` rather than a ratio.

**Run one row per process.** Two engines on one device in the same process
made the second row read ~20x slow in a stable, reproducible way (staligner's
triplet epoch read 362 ms beside the reconstruction row and 18 ms alone).
Whatever the cause, the rows here are only comparable when each is the first
and only engine of its process.

    python -m tools.bench_denominators stavelo
    python -m tools.bench_denominators stamapper
"""
import sys
import time

import numpy as np

from statools.kernels.stadiffuser import Train, init_weights
from statools.kernels.stagate_epoch import Epoch
from statools.kernels.staligner import Triplets
from statools.kernels.stamapper import CGGC
from statools.kernels.stavelo import Veloc


def rand_edges(n, e, seed=1):
    """A directed edge list of about `e` edges plus `n` self-loops, shaped like
    the radius graph the golden run built (the kernels are per-edge, so the
    degree distribution does not move their cost)."""
    rng = np.random.RandomState(seed)
    e = int(e)
    src = rng.randint(0, n, e).astype(np.uint32)
    dst = rng.randint(0, n, e).astype(np.uint32)
    keep = src != dst
    loop = np.arange(n, dtype=np.uint32)
    return (np.concatenate([src[keep], loop]),
            np.concatenate([dst[keep], loop]))


def timed(fn, dev, reps=5, batches=9, sync=True):
    """(p10, median, p90) over `batches` batches of `reps`, each closed by a
    sync, as `bench_tools.timed` -- see its docstring for why the sync is the
    measurement and why 9 batches rather than a minimum of 3."""
    for _ in range(3):
        fn()
    if sync:
        dev.sync()
    xs = []
    for _ in range(batches):
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        if sync:
            dev.sync()
        xs.append((time.perf_counter() - t0) / reps * 1e3)
    xs.sort()
    return (xs[int(0.1 * (len(xs) - 1))], xs[len(xs) // 2],
            xs[int(0.9 * (len(xs) - 1))])


# ---- the rows -------------------------------------------------------------
# Shapes: every number is read off runs/<tool>/summary.json (n_obs, n_vars,
# effective_n_hvg) and job.json (params).

def stavelo():
    """n=3,455 spots, 1,000 genes, 1,000 epochs. Upstream adds the graph's
    3,455 self-loops to its 20,040 Cell1/Cell2 rows (run job.json:
    rad_cutoff 206, epochs 1000)."""
    n, F = 3455, 1000
    src, dst = rand_edges(n, 20040)
    rng = np.random.RandomState(0)
    x = rng.randn(n, 2 * F).astype(np.float32)
    obs = {k: rng.randn(n, F).astype(np.float32)
           for k in ("s", "u", "ds", "du")}
    m = Veloc(x, src, dst, obs, dims=(F, 512, 30, 512), seed=1234)
    return timed(m.step, m.dev), m.dev


def stamarker():
    """One autoencoder epoch: 4,226 spots (DLPFC 151507), 3,000 HVGs,
    H=512/L=30, leaky attention. The golden run trains 5 members; the unit
    here is one member-epoch, which is what its `fit_time` covers."""
    n, G = 4226, 3000
    # 28,996 directed edges including the 4,226 self-loops: DLPFC 151507 at the
    # golden run's rad_cutoff 206 (measured with `_graph`)
    src, dst = rand_edges(n, 28996 - n)
    log = np.random.RandomState(0).negative_binomial(2, 0.3, size=(n, G))
    x = np.log1p(log / log.mean(1, keepdims=True)).astype(np.float32)
    ep = Epoch(x, src, dst, H=512, L=30, activation="leaky", lr=1e-3, wd=0.0,
               max_norm=5.0, seed=42)
    return timed(ep.epoch, ep.dev), ep.dev


def staligner_recon():
    """The pretrain phase: 14,364 spots over 4 slices, 411 aligned genes,
    reconstruction only (upstream `train_STAligner.py:165`, epochs 0-499)."""
    n, G = 14364, 411
    src, dst = rand_edges(n, 5.8 * n)
    matrix = np.random.RandomState(0).randn(n, G).astype(np.float32)
    ep = Epoch(matrix, src, dst, H=512, L=30, seed=42)
    return timed(ep.epoch, ep.dev), ep.dev


def staligner_triplet(triplets=42554):
    """The alignment phase: pretrain epoch + one triplet term
    (`train_STAligner.py:180`, epochs 500-999). 100k-200k triplets is the
    MNN set's size at this spot count; the term is linear in it, and the row
    prints the count so the number can be rescaled."""
    n, G = 14364, 411
    src, dst = rand_edges(n, 5.8 * n)
    matrix = np.random.RandomState(0).randn(n, G).astype(np.float32)
    ep = Epoch(matrix, src, dst, H=512, L=30, seed=42)
    rng = np.random.RandomState(0)
    z = rng.randn(n, 30).astype(np.float32)
    a = rng.randint(0, n, triplets).astype(np.uint32)
    p = rng.randint(0, n, triplets).astype(np.uint32)
    m = rng.randint(0, n, triplets).astype(np.uint32)
    trip = Triplets(ep.dev, z, a, p, m, margin=1.0, z_buffer=ep.b["z"])

    def epoch():
        ep.forward()
        trip.grad_resident(report=False)
        ep.backward(dz_extra="tri_dz")
        ep.update()
    return timed(epoch, ep.dev), ep.dev


def stamapper():
    """One whole-graph step at the golden run's own graph: 32,340 obs nodes
    (31,340 + 1,000 reference cells), 152 genes, 12 classes, express
    1,890,723 / similar_to 220,196 (the DGL-Heterograph summary in the run's
    runner.log), plus the two self-loop relations."""
    n_cell, n_gene, n_class = 32340, 152, 12
    rng = np.random.RandomState(0)
    X = rng.rand(n_cell, n_gene).astype(np.float32)
    n_obj = 1890723
    c = rng.randint(0, n_cell, n_obj).astype(np.int64)
    g = rng.randint(0, n_gene, n_obj).astype(np.int64)
    src, dst = rand_edges(n_cell, 220196)
    loop_c = np.arange(n_cell, dtype=np.int64)
    loop_g = np.arange(n_gene, dtype=np.int64)
    edges = {
        "express": ("cell", "gene", c, g),
        "self_loop_cell": ("cell", "cell", loop_c, loop_c),
        "expressed_by": ("gene", "cell", g, c),
        "similar_to": ("cell", "cell", src.astype(np.int64),
                       dst.astype(np.int64)),
        "self_loop_gene": ("gene", "gene", loop_g, loop_g),
    }
    y = rng.randint(0, n_class, n_cell).astype(np.uint32)
    w = np.full(n_class, 1.0 / n_class, np.float32)
    from statools.kernels.core import Device
    dev = Device()
    # upstream PARAMETERS.py: h_dim=512, out-GAT n_heads=12
    model = CGGC(dev, n_cell, n_gene, n_gene, 512, 12, n_class, edges,
                 seed=1234, eps=0.1, slope=0.05, lr=3e-4, wd=1e-2)
    model.set_inputs(X, y, w)
    return timed(model.run, dev), dev


def stadiffuser():
    """One denoiser step at the golden run's batch: 3,639 spots over 15
    loader batches = 243 spots, latent 32, 2d. The port's Train is full-batch
    on `n`, so `n` is the batch, not the section -- the golden step at this
    shape is what the ratio is against."""
    from statools.kernels.core import Device
    n, latent = 243, 32
    rng = np.random.RandomState(0)
    coords = rng.randint(0, 999, size=(n, 2)).astype(np.int64)
    tr = Train(Device(), n, init_weights(rng), coords, lr=1e-4, wd=1e-6,
               max_norm=5.0)
    z = rng.randn(n * latent).astype(np.float32)
    noise = rng.randn(n * latent).astype(np.float32)
    ts = rng.randint(0, 1000, n)
    # train_step reads the loss back itself, so it is the sync; the device
    # has no global buffer for `sync()` to read.
    return timed(lambda: tr.train_step(z, noise, ts), tr.dev, sync=False), tr.dev


def stamo():
    """One STAMO mini-batch step at the golden run's shape: 65 spots per
    fetch (9,370 rows / 144 steps), two modalities of 2,000 features, the
    2,661-row padded subgraph (1-hop neighbours), the rank-paired guidance
    graph (4,000 vertices / 8,000 edges, `stamo_meta.json`), latent 10.

    The adjacency is sparse at the real density (219,334 spatial edges over
    9,370 spots ~ 23 per node); a dense random one would multiply the
    attention work by 100.
    """
    from statools.kernels.core import Device
    from statools.kernels.stamo import Step
    _n_spot, m, F, L = 9370, 2661, 2000, 10
    batch = 65
    rng = np.random.RandomState(0)
    x = [rng.poisson(1.0, (batch, F)).astype(np.float32) for _ in range(2)]
    rep = [rng.poisson(1.0, (m, F)).astype(np.float32) for _ in range(2)]
    adj = []
    for _ in range(2):
        # a 2,661-node subgraph of the 23.4-edge/node spatial graph: ~12
        # directed edges per node keeps the gather's 2x under the 65,535 cap
        e = int(9.4 * m)
        src = rng.randint(0, m, e)
        dst = rng.randint(0, m, e)
        a = np.zeros((m, m), np.float32)
        a[src, dst] = 1.0
        a[np.arange(m), np.arange(m)] = 1.0
        adj.append(a)
    pmsk = np.ones((batch, 2), np.float32)
    V, E = 4000, 8000
    gsrc = rng.randint(0, V, E).astype(np.int64)
    gdst = rng.randint(0, V, E).astype(np.int64)
    guidance = (gsrc, gdst, np.ones(E, np.float32), np.ones(E, np.float32), None)
    idx = [np.arange(F, dtype=np.uint32), np.arange(F, dtype=np.uint32) + F]
    dev = Device()
    st = Step(x, rep, adj, pmsk, guidance, idx, H=256, L=L, hd=256, seed=666,
              dev=dev)
    return timed(st.step, dev), dev


# name: (golden ms per unit, unit, source of the golden number)
ROWS = {
    "stavelo": (3.66, "epoch",
                ("runner.log tqdm: 1,000 epochs in 3.66 s (273 it/s); loop is "
                 "Train_STAVelo.py:84, full batch")),
    "stamarker": (31.0, "epoch",
                  ("runtime.csv fit_time 0.15 min = 9.2 s per member / 300 "
                   "epochs (pipeline.py:222)")),
    "staligner": (8.0, "epoch",
                  "pretrain bar 4 s / 500 epochs (train_STAligner.py:165)"),
    "staligner_triplet": (48.0, "epoch",
                          ("alignment bar 24 s / 500 epochs "
                           "(train_STAligner.py:180); port triplet count is "
                           "42,554 (aligner_triplets, k=50)")),
    "stamapper": (92.8, "step",
                  ("trainer.log `Time:` average epoch duration 0.0928 s -- the "
                   "batch loop only. batch_size=None, so one epoch is one "
                   "whole-graph step. n_pass=20 is a *checkpoint* parameter "
                   "('epochs to skip before backing up'), not passes per epoch: "
                   "17.39 s train_s / 120 epochs = 144.9 ms also includes the "
                   "per-epoch eval, which the port does not have")),
    "stamo": (132.6, "step",
              ("summary timings.train_s 706.62 s minus the 133.7 s FGW pairing, "
               "over 30 epochs x 144 steps")),
    "stadiffuser": (39.3, "step",
                    ("denoiser bar 589 s / 1,000 epochs / 15 batches "
                     "(pipeline.py:464-483); 3,639/15 = 243 spots per step")),
}

FUNCS = {
    "stavelo": stavelo,
    "stamarker": stamarker,
    "staligner": staligner_recon,
    "staligner_triplet": staligner_triplet,
    "stamapper": stamapper,
    "stadiffuser": stadiffuser,
    "stamo": stamo,
}


def main():
    only = sys.argv[1:]
    if len(only) != 1:
        # two engines in one process make the second row read ~20x slow, so
        # every row gets its own process -- including the no-argument case,
        # which runs them all.
        import subprocess
        for name in only or list(ROWS):
            subprocess.run([sys.executable, "-m", "tools.bench_denominators",
                            name], check=False)
        return
    rows = [(n, FUNCS[n]) for n in ROWS if not only or n in only]
    if not rows:
        raise SystemExit(f"no such row; pick from {', '.join(ROWS)}")
    dev_seen = None
    print(f"{'tool':<19}{'unit':<7}{'wgpu med':>9}{'p10':>8}{'p90':>8}"
          f"{'golden':>8}{'ratio':>7}   golden basis")
    for name, fn in rows:
        (p10, med, p90), dev = fn()
        dev_seen = dev_seen or dev.adapter.info.get("device")
        gold, unit, how = ROWS[name]
        print(f"{name:<19}{unit:<7}{med:9.2f}{p10:8.2f}{p90:8.2f}"
              f"{gold:8.2f}{med / gold:6.2f}x   {how}", flush=True)
    print(f"\nadapter: {dev_seen}; port sides timed here at the golden shape, "
          f"golden sides from the runs' own training timers")


if __name__ == "__main__":
    main()
