"""Arithmetic or launch: how much of an epoch is FLOPs and how much is the
cost of submitting a dispatch at these shapes?"""
import time

import numpy as np

from statools.kernels.stagate_epoch import Epoch
from tools.run_stagate import graph

n, G, H, L = 3639, 3000, 512, 30
src, dst = graph(n)
rng = np.random.RandomState(3)
x = rng.negative_binomial(2, 0.3, size=(n, G)).astype(np.float32)
x = np.log1p(x / x.mean(1, keepdims=True)).astype(np.float32)
ep = Epoch(x, src, dst, H=H, L=L)
dev = ep.dev


def bench(label, fn, reps=20):
    for _ in range(3):
        fn()
    dev.queue.read_buffer(ep.b["stat"], 0, 4)
    best = float("inf")
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        dev.queue.read_buffer(ep.b["stat"], 0, 4)
        best = min(best, (time.perf_counter() - t0) / reps * 1e3)
    print(f"  {label:<42} {best:7.3f} ms")
    return best


def one_gemm(a, b, c, M, N, K, A, B, acc=0):
    enc = dev.create_command_encoder()
    cp = enc.begin_compute_pass()
    ep._gemm(cp, a, b, c, M, N, K, A=A, B=B, acc=acc)
    cp.end()
    dev.queue.submit([enc.finish()])


def empty_dispatch():
    enc = dev.create_command_encoder()
    cp = enc.begin_compute_pass()
    ng, stride = ep.dev.grid(n * H)
    ep._dispatch(cp, "elu", ["out1", "h1"],
                 __import__("stagate_epoch").U(n * H, 0, stride), ng)
    cp.end()
    dev.queue.submit([enc.finish()])


print("single GEMMs at stagate's shapes:")
g1 = bench("xp1 = x @ w1   (3639x3000 @ 3000x512)",
           lambda: one_gemm("x", "w1", "xp1", n, H, G, (G, 1), (H, 1)))
bench("rec = h3 @ w4  (3639x512 @ 512x3000)",
      lambda: one_gemm("h3", "w1", "rec", n, G, H, (H, 1), (1, H)))
z = bench("z = h1 @ w2    (3639x512 @ 512x30)",
          lambda: one_gemm("h1", "w2", "z", n, L, H, (H, 1), (L, 1)))
flop = 2 * n * G * H
print(f"  -> {flop / g1 / 1e9:.1f} TFLOP/s on the {flop / 1e9:.1f} GFLOP product")

print("\nlaunch cost (one elu over 1.86M elements, alone):")
e = bench("1 dispatch + 1 submit", empty_dispatch)
print(f"\n  {e:.3f} ms per dispatch x ~30 dispatches/epoch = {e*30:.1f} ms")
print(f"  the epoch is {11.82:.2f} ms; GEMMs are {g1*2:.2f} ms of it")
