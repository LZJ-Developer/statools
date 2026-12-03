"""GPU time per kernel, measured by running each 20 times in one submit."""
import time

import numpy as np

from statools.kernels.stagate_epoch import Epoch, U
from tools.run_stagate import graph

n, G, H, L = 3639, 3000, 512, 30
src, dst = graph(n)
x = np.random.RandomState(3).negative_binomial(2, 0.3, size=(n, G)).astype(np.float32)
x = np.log1p(x / x.mean(1, keepdims=True)).astype(np.float32)
ep = Epoch(x, src, dst, H=H, L=L)
dev, e = ep.dev, ep.e
ep.epoch()   # fill every buffer with something real
dev.queue.read_buffer(ep.b["stat"], 0, 4)

R = 20
K = [
    ("score", ["du_s", "du_d", "src", "dst", "s"], U(e), (e + 63) // 64),
    ("mx", ["s", "sd", "ed", "mx"], U(n), n),
    ("exp", ["s", "mx", "dst", "ex"], U(e), (e + 63) // 64),
    ("gsum", ["ex", "sd", "ed", "idx", "den"], U(n, 0, 0), n),
    ("att", ["ex", "den", "dst", "att"], U(e), (e + 63) // 64),
    ("msg", ["att", "xp1", "src", "sd", "ed", "out1"], U(n, H), n),
    ("elu", ["out1", "h1"], U(n * H, 0, (min(65535, (n * H + 63) // 64)) * 64),
     min(65535, (n * H + 63) // 64)),
    ("elug", ["out3", "h3", "dh3"], U(n * H, 0, (min(65535, (n * H + 63) // 64)) * 64),
     min(65535, (n * H + 63) // 64)),
    ("datt", ["dh1", "xp1", "src", "dst", "datt"], U(e, H), (e + 63) // 64),
    ("dxs", ["att", "dh1", "ss", "es", "idx", "dst_s", "dxp"], U(n, H), n),
    ("dden", ["datt", "att", "den", "dst", "sd", "ed", "dden"], U(n), n),
    ("dukv", ["datt", "den", "dden", "ex", "s", "dst", "du"], U(e), (e + 63) // 64),
    ("rank1", ["dus", "a1s", "dxp"], U(n, H), n),
    ("mse", ["rec", "x", "drec", "ploss"], U(n * G, 0, ep.W * 64), ep.W),
    ("sq", ["g_w1", "part_g_w1"], U(G * H, 0, ep.W * 64), ep.W),
]


def run(k, reps):
    name, bufs, uni, groups = k
    enc = dev.create_command_encoder()
    cp = enc.begin_compute_pass()
    for _ in range(reps):
        ep.dev.dispatch(cp, name, bufs, uni, groups)
    cp.end()
    dev.queue.submit([enc.finish()])


def bench(k, reps=R):
    run(k, 3)
    dev.queue.read_buffer(ep.b["stat"], 0, 4)
    best = float("inf")
    for _ in range(4):
        t0 = time.perf_counter()
        run(k, reps)
        dev.queue.read_buffer(ep.b["stat"], 0, 4)
        best = min(best, (time.perf_counter() - t0) / reps * 1e3)
    return best


base = bench(("elu", ["out1", "h1"], U(n * H, 0, (min(65535, (n * H + 63) // 64)) * 64),
     min(65535, (n * H + 63) // 64)), 1)
tot = 0.0
print(f"{'kernel':<8} {'ms':>7}  note")
for k in K:
    ms = bench(k)
    tot += ms
    print(f"{k[0]:<8} {ms:7.3f}  {k[3] if not isinstance(k[3], tuple) else k[3][0]} wg")
print(f"\nsum of graph kernels {tot:.2f} ms")
print("(the two big GEMMs are timed by run_stagate.py, not here)")
