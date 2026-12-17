"""``Device.dw_gemm`` against float64: the split, the guards, and the claim
that one chunk is the generic kernel's answer bit for bit.

The kernel is the dW shape of every port's backward -- ``C = A^T @ B`` with the
contraction over the long axis -- and it is only correct in the two things that
make it fast: the operands read row-major as (K, M) and (K, N), and the answer
is the sum of S partial products over K-chunks. So the references here are

* ``math.fsum`` per output entry, product by product, for the tiny shape: no
  BLAS, no transpose, no reduction, so it cannot share a mistake with a numpy
  matmul and it is exact before the final rounding;
* ``float64`` ``A.T @ B`` for the shapes where the fsum loop would be the test;
* the generic ``gemm`` on the same operands -- the old path, kept as the A/B --
  which must agree *bitwise* at S=1 and to within the float64 bar at any S.

Bars are set from the measured float32 noise, not fitted. The interesting
number is not that a split agrees with float64 but that it does not get worse
as S grows: splitting a 4000-long sum into 250 short ones is the reason the
error *falls*, and a check that only compared S=1 would not see it.

Two shapes are chosen for the rules rather than for coverage: K=13 makes every
chunk of a 4-way split partly empty (K < BK), and K=4001 makes the last chunk
short and the span not a multiple of 16 rows of work.

    python -m tests.check_dw_gemm
"""
import math

import numpy as np

from statools.kernels.core import Device

BAR_TINY = 4e-6      # fsum reference, M=N=8: float32 rounding of ~13 products
BAR = 1e-5           # float64 reference at the bigger shapes


def run(dev, a, b, M, N, K, acc=0, split=None, c0=None):
    """One dw_gemm in its own pass, and both the result and the old path's."""
    s = {"a": dev.up(a), "b": dev.up(b), "c": dev.buf((M, N))}
    if c0 is not None:
        dev.queue.write_buffer(s["c"], 0,
                               np.ascontiguousarray(c0, np.float32).tobytes())
    enc = dev.create_command_encoder()
    cp = enc.begin_compute_pass()
    dev.dw_gemm(cp, "a", "b", "c", M, N, K, acc=acc, split=split, scope=s)
    cp.end()
    dev.queue.submit([enc.finish()])
    return dev.read("c", (M, N), s)


def run_gemm(dev, a, b, M, N, K, acc=0, c0=None):
    """The path dw_gemm replaces: the generic kernel with A transposed."""
    s = {"a": dev.up(a), "b": dev.up(b), "c": dev.buf((M, N))}
    if c0 is not None:
        dev.queue.write_buffer(s["c"], 0,
                               np.ascontiguousarray(c0, np.float32).tobytes())
    enc = dev.create_command_encoder()
    cp = enc.begin_compute_pass()
    dev.gemm(cp, "a", "b", "c", M, N, K, A=(1, M), B=(N, 1), acc=acc, scope=s)
    cp.end()
    dev.queue.submit([enc.finish()])
    return dev.read("c", (M, N), s)


def ref_fsum(a, b, c0=None):
    """``A^T @ B`` entry by entry, exactly, then rounded once."""
    K, M = a.shape
    N = b.shape[1]
    out = np.zeros((M, N))
    for m in range(M):
        for n in range(N):
            v = math.fsum(float(a[k, m]) * float(b[k, n]) for k in range(K))
            out[m, n] = v + (0.0 if c0 is None else float(c0[m, n]))
    return out


def ref64(a, b, c0=None):
    r = a.astype(np.float64).T @ b.astype(np.float64)
    return r if c0 is None else r + c0.astype(np.float64)


def report(name, got, want, bar):
    d = np.abs(got.astype(np.float64) - want)
    err, scale = float(d.max()), float(np.abs(want).max())
    n = err / scale / bar
    print(f"  {name:<34} max|d| {err:8.2e}  rel {err / scale:8.2e}  "
          f"{n:6.2f}x its bar  {'ok' if n < 1 else 'FAIL'}", flush=True)
    return n


def _report_route(name, same, worst):
    """One line for a route that must not change the answer at all."""
    print(f"  {name:<34} bitwise "
          f"{'identical' if same else 'DIFFERS'}   {'ok' if same else 'FAIL'}",
          flush=True)


def check_wide_products(dev):
    """Compare both dispatch paths, including tail packs and additive writes."""
    from unittest.mock import patch

    rng = np.random.default_rng(722)
    # Aligned NN uses gemm_nn as the reference. Ragged M and K exercise
    # partial rows and the zero-padded last K block. Odd N must fall back.
    cases = [(256, 256, 128, True), (257, 260, 131, True),
             (259, 259, 129, False), (512, 128, 127, False), (128, 128, 256, False)]
    for m, n, k, eligible in cases:
        x = rng.standard_normal((m, k), dtype=np.float32)
        y = rng.standard_normal((k, n), dtype=np.float32)
        z = rng.standard_normal((m, n), dtype=np.float32)
        ref = x.astype(np.float64) @ y.astype(np.float64)
        for a, sa in [(x, (k, 1)), (x.T.copy(), (1, m))]:
            for b, sb in [(y, (n, 1)), (y.T.copy(), (1, k))]:
                for acc in (0, 1):
                    results = []
                    for enabled in (False, True):
                        scope = {"a": dev.up(a), "b": dev.up(b), "c": dev.up(z)}
                        enc = dev.create_command_encoder()
                        cp = dev.pass_(enc)
                        with patch.object(dev, "_metal_wide", enabled), \
                                patch.object(dev, "dispatch", wraps=dev.dispatch) as dispatch:
                            dev.gemm(cp, "a", "b", "c", m, n, k, sa, sb, acc, scope)
                            wide = dispatch.call_args.args[1] == "gemm_metal"
                            assert wide == (enabled and eligible)
                        cp.end()
                        dev.submit(enc)
                        results.append(dev.read("c", (m, n), scope))
                    np.testing.assert_array_equal(results[0].view(np.uint32),
                                                  results[1].view(np.uint32))
                    want = ref + z if acc else ref
                    assert np.linalg.norm(results[1] - want) < BAR * np.linalg.norm(want)
    print("  wide GEMM: 40 layout, accumulation and routing checks passed")


def main():
    dev = Device()
    worst = 0.0
    rng = np.random.RandomState(3)
    check_wide_products(dev)
    print("dw_gemm vs float64")

    # --- the tiny shape: K under one block, chunks that are entirely empty
    K, M, N = 13, 8, 8
    a, b = rng.randn(K, M).astype(np.float32), rng.randn(K, N).astype(np.float32)
    want = ref_fsum(a, b)
    for S in (1, 4, 9):
        worst = max(worst, report(f"n=13 8x8 S={S}", run(dev, a, b, M, N, K,
                                                         split=S), want,
                                  BAR_TINY))

    # --- S=1 is the generic kernel's arithmetic exactly: same bits, not close
    K, M, N = 997, 64, 128
    a, b = rng.randn(K, M).astype(np.float32), rng.randn(K, N).astype(np.float32)
    new = run(dev, a, b, M, N, K, split=1)
    old = run_gemm(dev, a, b, M, N, K)
    same = np.array_equal(new, old)
    _report_route("S=1 vs the old gemm", same, worst)
    worst = max(worst, 0.0 if same else 99.0)

    # --- K not a multiple of 16, and every split up to past the block count
    want = ref64(a, b)
    for S in (1, 2, 3, 17, 63):
        worst = max(worst, report(f"n=997 64x128 S={S}",
                                  run(dev, a, b, M, N, K, split=S), want, BAR))

    # --- K=4001: the last chunk is short (4001 = 62*64 + 33) and span is odd
    K = 4001
    a, b = rng.randn(K, M).astype(np.float32), rng.randn(K, N).astype(np.float32)
    want = ref64(a, b)
    for S in (1, 7, 250, 251):
        worst = max(worst, report(f"n=4001 64x128 S={S}",
                                  run(dev, a, b, M, N, K, split=S), want, BAR))

    # --- the heuristic itself, at the size a tool would actually call it
    a, b = (rng.randn(4001, 64).astype(np.float32),
            rng.randn(4001, 128).astype(np.float32))
    S = dev.dw_split(64, 128, 4001)
    worst = max(worst, report(f"n=4001 heuristic S={S}",
                              run(dev, a, b, 64, 128, 4001), ref64(a, b), BAR))

    # --- accumulate into an existing C, which is how every caller uses it
    K, M, N = 1500, 32, 64
    a, b = rng.randn(K, M).astype(np.float32), rng.randn(K, N).astype(np.float32)
    c0 = rng.randn(M, N).astype(np.float32)
    want = ref64(a, b, c0)
    for S in (1, 5, 40):
        worst = max(worst, report(f"n=1500 acc=1 S={S}",
                                  run(dev, a, b, M, N, K, acc=1, split=S,
                                      c0=c0), want, BAR))

    # --- an M that is not a multiple of 4: the vec4 loads cannot take it, so
    # the call must land on the generic kernel and give the same bits. The
    # model checks run at n_feat=18, which is exactly this case.
    print("\nthe routes")
    K, M, N = 1300, 18, 32
    a, b = rng.randn(K, M).astype(np.float32), rng.randn(K, N).astype(np.float32)
    new = run(dev, a, b, M, N, K)
    old = run_gemm(dev, a, b, M, N, K)
    same = np.array_equal(new, old)
    _report_route("M=18 falls back to gemm", same, worst)
    worst = max(worst, 0.0 if same else 99.0)
    worst = max(worst, report("M=18 answer", new, ref64(a, b), BAR))

    # Small TN gradients, including the partial eight-row tile, nonzero
    # accumulators, odd K, and the generic fallback on both boundaries.
    for K, M, N in [(2047, 17, 1), (2048, 17, 1), (3639, 512, 30),
                    (3639, 30, 512), (2049, 32, 512), (2049, 33, 512)]:
        a = rng.randn(K, M).astype(np.float32)
        b = rng.randn(K, N).astype(np.float32)
        c0 = rng.randn(M, N).astype(np.float32)
        for ordered in (False, True):
            scope = {"a": dev.up(a), "b": dev.up(b), "c": dev.up(c0)}
            enc = dev.create_command_encoder()
            cp = dev.pass_(enc)
            dev.tn_grad(cp, "a", "b", "c", M, N, K, scope=scope, ordered=ordered)
            cp.end()
            dev.submit(enc)
            got = dev.read("c", (M, N), scope)
            worst = max(worst, report(f"tn_grad {K}x{M}x{N} ordered={ordered}",
                                      got, ref64(a, b, c0), BAR))
            if ordered:
                old = run_gemm(dev, a, b, M, N, K, acc=1, c0=c0)
                np.testing.assert_array_equal(got, old)

    # --- an undersized operand is a layout that would compute quietly
    s = {"a": dev.up(a), "b": dev.up(b), "c": dev.buf((64, 64))}
    try:
        dev.dw_gemm(None, "a", "b", "c", 64, 64, K + 1, scope=s)
    except ValueError as e:
        print(f"  {'an undersized operand refuses':<34} refused: "
              f"{str(e)[:60]}")
    else:
        print(f"  {'an undersized operand refuses':<34} NOT REFUSED   FAIL")
        worst = max(worst, 99.0)

    print(f"\nWORST OVERALL {worst:.2f}x its bar  "
          f"{'PASS' if worst < 1 else 'FAIL'}")
    return worst


if __name__ == "__main__":
    raise SystemExit(0 if main() < 1.0 else 1)
