"""The dW-shaped GEMM: C[G,H] = drec.T @ h3, the orientation every port's
backward spends most of its time in.

Upstream (``stagate_epoch.py`` backward, and every sibling) computes parameter
gradients as ``dW = X^T @ dH`` with X (n, G) and dH (n, H), i.e. as ``Device.gemm``
with ``A=(1, G)``, ``B=(H, 1)``, ``M=G``, ``N=H``, ``K=n``. A is read
*transposed* -- the contraction runs over the long axis n -- so the generic
``gemm`` kernel takes it, not ``gemm_nn``. Measured on this card at the real
shape (n=21986, G=500, H=256): 2.946 ms = 1.9 TFLOP/s, against 14.1 TFLOP/s for
the same FLOPs in the forward orientation.

Why that gap is a tile-count problem, not arithmetic. The output is G x H =
500 x 256, so with a 64x64 output tile there are only 8 x 4 = 32 workgroups,
and the card has ~170 SMs: three quarters of the machine is idle for the whole
contraction. The forward orientation at that shape is n x H = (21986, 256),
i.e. 344 tiles, which is why it fills the card. The fix a textbook GEMM makes
for a skinny output is to split the contraction: each of S workgroups owns a
K-chunk, writes a partial product, and a reduction adds them.

This file is the tracer bullet's *acceptance test*, not its implementation:
the kernel and the split now live in ``kernels/core.py`` as ``dw_gemm`` /
``dw_reduce`` behind ``Device.dw_gemm``, where STAMapper uses them. What stays
here is the two things worth keeping next to a fast kernel -- an independent
float64 reference that cannot share a mistake with it (``ref_dw`` by numpy,
``ref_loops`` by ``math.fsum`` with no BLAS, no transpose and no reduction),
and the S curve measured against the generic kernel in the same rounds.

Layout, from the vendored definition::

    dW[m, n] = sum_k drec[k, m] * h3[k, n]        m = G, n = H, k = n_spots

``drec`` is (K, M) row-major, so a tile of A is a *row block of the source* --
contiguous in m, 64 floats per k-row, one vec4 per thread when M % 4 == 0.
``h3`` is (K, N) row-major, the same shape of load. Neither operand is
strided: the transpose is in the roles of the axes, not the addressing, which
is what makes the coalesced load possible at all.

Result, on this card, core's gemm and this one timed back to back in the same
rounds (absolute times on this box move by 2x with what else is on the card, so
the ratio is the number that reproduces):

    S       1     2     4     8    16    32    64
    fast 1.84x 3.40x 6.03x 8.03x 8.43x 8.95x 9.25x   (core 4.20 ms)
    slow 1.31x 1.56x 3.10x 3.32x 3.37x 3.43x 3.48x   (core 8.25 ms)

S=1 -- the same 64x64x16 tile core's generic kernel has, only loading the
transposed operand coalesced instead of walking it at stride G -- is already
1.8x, and is bitwise the generic kernel's answer. The split is what the rest
comes from: the knee is S=16..64, where the grid reaches 512..2048 workgroups.
At 0.45 ms a launch reads ~356 MB (A and B are each re-read once per output
tile), i.e. ~790 GB/s of a ~1.8 TB/s card, so what is left is tile reuse
(128x128 would halve the traffic), not occupancy.

Where the *default* split comes from, and how it is checked, is in
``kernels/core.Device.dw_split`` and ``tests/check_dw_gemm.py``.

    python -m tools.microbench.dw_gemm
"""
import math
import sys
import time

import numpy as np

from statools.kernels.core import Device

SPLITS = (1, 2, 4, 8, 16, 32, 64)


# ---------------------------------------------------------------- reference
def ref_dw(drec, h3, acc_into=None):
    """The vendored definition, in float64: dW = drec.T @ h3 (+ acc_into).

    ``stagate_epoch.backward`` line "dw4 in w1's layout: (G,H) = drec.T @ h3".
    """
    r = drec.astype(np.float64).T @ h3.astype(np.float64)
    return r if acc_into is None else r + acc_into.astype(np.float64)


def ref_loops(drec, h3):
    """The same sum with nothing but loops and math.fsum, for the tiny shape.

    Two references that cannot share a mistake: this one has no BLAS, no
    transpose operator, and sums each entry exactly before rounding once.
    """
    K, M = drec.shape
    N = h3.shape[1]
    out = np.zeros((M, N))
    for m in range(M):
        for n in range(N):
            out[m, n] = math.fsum(float(drec[k, m]) * float(h3[k, n])
                                  for k in range(K))
    return out


def scaled(err, ref):
    """(error / scale, scale) with the scale the reference tensor's own max abs."""
    return float(err), float(np.abs(ref).max())


def compare(name, got, want, bar):
    d = np.abs(got.astype(np.float64) - want)
    err, scale = scaled(d.max(), want)
    n = err / scale / bar
    print(f"  {name:<22s} max|d| {err:.3e}  scale {scale:.3e}  "
          f"rel {err / scale:.3e}  bar {bar:.1e}  = {n:6.2f}x")
    return n


# ------------------------------------------------------------------- drivers
def dw(dev, drec, h3, M, N, K, split=0, acc=0, c0=None):
    """One ``Device.dw_gemm``; ``split=0`` lets the heuristic choose."""
    scope = {"a": dev.up(np.ascontiguousarray(drec, np.float32)),
             "b": dev.up(np.ascontiguousarray(h3, np.float32)),
             "c": dev.buf((M, N))}
    if c0 is not None:
        scope["c0"] = c0
        dev.queue.write_buffer(scope["c"], 0,
                               np.ascontiguousarray(c0, np.float32).tobytes())
    enc = dev.create_command_encoder()
    cp = dev.pass_(enc)
    dev.dw_gemm(cp, "a", "b", "c", M, N, K, acc=acc,
                split=None if split == 0 else split, scope=scope)
    cp.end()
    dev.submit(enc)
    return dev.read("c", (M, N), scope), scope


def gemm_dw(dev, drec, h3, M, N, K, scope=None):
    """The path ``dw_gemm`` replaces: the generic kernel with A transposed."""
    scope = scope or {"a": dev.up(np.ascontiguousarray(drec, np.float32)),
                      "b": dev.up(np.ascontiguousarray(h3, np.float32)),
                      "c": dev.buf((M, N))}
    enc = dev.create_command_encoder()
    cp = dev.pass_(enc)
    dev.gemm(cp, "a", "b", "c", M, N, K, A=(1, M), B=(N, 1), scope=scope)
    cp.end()
    dev.submit(enc)
    return dev.read("c", (M, N), scope)


def check(dev):
    """One forward of the kernel against both references."""
    worst = 0.0
    rng = np.random.RandomState(7)

    # tiny: catches the index convention (k over rows, m/n over the tile) and
    # exercises the k-block guard, since K < BK
    d, h = rng.randn(13, 8).astype(np.float32), rng.randn(13, 8).astype(np.float32)
    want = ref_loops(d, h)
    for S in (1, 2, 4):
        got, _ = dw(dev, d, h, 8, 8, 13, split=S)
        worst = max(worst, compare(f"tiny n=13 8x8 S={S}", got, want, 4e-6))

    # the bar shape
    n, G, H = 1000, 64, 32
    d, h = rng.randn(n, G).astype(np.float32), rng.randn(n, H).astype(np.float32)
    want = ref_dw(d, h)
    for S in (1, 4, 16):
        got, _ = dw(dev, d, h, G, H, n, split=S)
        worst = max(worst, compare(f"n=1000 64x32 S={S}", got, want, 1e-5))

    # the heuristic the tools actually get
    got, _ = dw(dev, d, h, G, H, n)
    worst = max(worst, compare(f"n=1000 heuristic S={dev.dw_split(G, H, n)}",
                got, want, 1e-5))

    # accumulate, as every caller in stagate_epoch uses it (acc=1)
    c0 = rng.randn(G, H).astype(np.float32)
    want = ref_dw(d, h, c0)
    for S in (1, 8):
        got, _ = dw(dev, d, h, G, H, n, split=S, acc=1, c0=c0)
        worst = max(worst, compare(f"n=1000 acc=1 S={S}", got, want, 1e-5))

    # S=1 is the generic kernel's bits, so a tool that lands on it is unchanged
    a, _ = dw(dev, d, h, G, H, n, split=1)
    b = gemm_dw(dev, d, h, G, H, n)
    same = np.array_equal(a, b)
    print(f"  {'S=1 vs generic gemm':<22s} "
          f"{'identical' if same else 'DIFFERS'} (the old path, same bits)")
    worst = max(worst, 0.0 if same else 99.0)

    verdict = "PASS" if worst < 1.0 else "FAIL"
    print(f"WORST OVERALL {worst:.2f}x its bar  {verdict}")
    return verdict == "PASS"


# ------------------------------------------------------------------- bench
def loadavg():
    with open("/proc/loadavg") as f:
        return f.read().split()[0:3]


def bench(dev):
    """dW at the shape stagate_epoch actually runs, both kernels, back to back.

    Interleaved rounds, because this machine is shared: a round times core's
    gemm, then each split, one launch each closed by a sync. The median of 5
    rounds is quoted, and the per-round ratio mine/core is reported next to it,
    which survives the load drifting under the run.
    """
    n, G, H = 21986, 500, 256
    flops = 2.0 * n * G * H
    rng = np.random.RandomState(11)
    print(f"\ndW bench: n={n} G={G} H={H}  ({flops / 1e9:.2f} GFLOP), "
          f"load {' '.join(loadavg())}")

    # one pair of operands for every kernel, so the timings and the
    # after-the-fact agreement check are all about the same product
    drec = rng.randn(n, G).astype(np.float32)
    h3 = rng.randn(n, H).astype(np.float32)
    scope = {"a": dev.up(drec), "b": dev.up(h3), "c": dev.buf((G, H))}

    def core_run():
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        dev.gemm(cp, "a", "b", "c", G, H, n, A=(1, G), B=(H, 1), scope=scope)
        cp.end()
        dev.submit(enc)

    def mine(S):
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        dev.dw_gemm(cp, "a", "b", "c", G, H, n, split=S, scope=scope)
        cp.end()
        dev.submit(enc)

    def sync():
        dev.dev.queue.read_buffer(scope["c"], 0, 4)

    for fn in [core_run] + [lambda S=S: mine(S) for S in SPLITS]:
        fn()
    sync()
    xs = {"core": [], **{str(S): [] for S in SPLITS}}
    for _ in range(5):
        t0 = time.perf_counter(); core_run(); sync()
        xs["core"].append((time.perf_counter() - t0) * 1e3)
        for S in SPLITS:
            t0 = time.perf_counter(); mine(S); sync()
            xs[str(S)].append((time.perf_counter() - t0) * 1e3)

    base = xs["core"]
    print(f"  {'kernel':<8s} {'min ms':>10s} {'median ms':>10s} "
          f"{'max ms':>10s} {'TFLOP/s(med)':>12s} {'vs core':>10s}")
    med = {}
    for k, v in xs.items():
        med[k] = float(np.median(v))
    for k, v in xs.items():
        print(f"  {k:<8s} {min(v):10.3f} {med[k]:10.3f} {max(v):10.3f} "
              f"{flops / med[k] / 1e9:12.2f} {med['core'] / med[k]:9.2f}x")
    ratios = {k: float(np.median([a / b for a, b in zip(base, v, strict=False)]))
              for k, v in xs.items() if k != "core"}
    print("  per-round median core/mine (load-drift safe): " + "  ".join(
        f"{k}={r:.2f}x" for k, r in sorted(ratios.items(), key=lambda t: -t[1])))
    print(f"  load after {' '.join(loadavg())}")

    # The same product the timings ran on, against float64. Cheap here and it
    # is the strongest single witness: at n=21986 a wrong accumulation order,
    # a dropped chunk or a bad guard would not show up at n=1000 alone.
    ref = drec.astype(np.float64).T @ h3.astype(np.float64)
    got = {"core": gemm_dw(dev, drec, h3, G, H, n, scope)}
    for S in SPLITS:
        got[f"S={S}"], _ = dw(dev, drec, h3, G, H, n, split=S)
    for k, v in got.items():
        compare(f"n=21986 {k}", v, ref, 1e-5)


if __name__ == "__main__":
    dev = Device()
    ok = check(dev)
    if ok:
        bench(dev)
    else:
        print("check failed; not benching")
        sys.exit(1)
