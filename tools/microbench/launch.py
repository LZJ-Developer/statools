"""What does one dispatch actually cost: the GPU launch, the bind group, the
uniform buffer, or the submit?"""
import time

import numpy as np

from statools.kernels.stagate_epoch import Epoch, U
from tools.run_stagate import graph

n, G, H, L = 3639, 3000, 512, 30
src, dst = graph(n)
x = np.random.RandomState(3).negative_binomial(2, 0.3, size=(n, G)).astype(np.float32)
x = np.log1p(x / x.mean(1, keepdims=True)).astype(np.float32)
ep = Epoch(x, src, dst, H=H, L=L)
dev = ep.dev
ng, stride = ep.dev.grid(n * H)
groups = (ng,)
uni = ep.dev.uniform(U(n * H, 0, stride))
bg = dev.dev.create_bind_group(
    layout=ep.dev.pipe["elu"].get_bind_group_layout(0),
    entries=[{"binding": 0, "resource": {"buffer": uni}},
             {"binding": 1, "resource": {"buffer": ep.b["out1"]}},
             {"binding": 2, "resource": {"buffer": ep.b["h1"]}}])


def bench(label, fn, reps=50):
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
    print(f"  {label:<44} {best:7.3f} ms")
    return best


def submit_only():
    dev.queue.submit([dev.create_command_encoder().finish()])


def dispatch_cached():
    enc = dev.create_command_encoder()
    cp = enc.begin_compute_pass()
    cp.set_pipeline(ep.dev.pipe["elu"])
    cp.set_bind_group(0, bg)
    cp.dispatch_workgroups(*groups)
    cp.end()
    dev.queue.submit([enc.finish()])


def dispatch_fresh():
    enc = dev.create_command_encoder()
    cp = enc.begin_compute_pass()
    ep.dev.dispatch(cp, "elu", ["out1", "h1"], U(n * H, 0, stride), groups[0])
    cp.end()
    dev.queue.submit([enc.finish()])


def ten_cached():
    enc = dev.create_command_encoder()
    cp = enc.begin_compute_pass()
    for _ in range(10):
        cp.set_pipeline(ep.dev.pipe["elu"])
        cp.set_bind_group(0, bg)
        cp.dispatch_workgroups(*groups)
    cp.end()
    dev.queue.submit([enc.finish()])


s = bench("submit of an empty encoder", submit_only)
c = bench("1 dispatch, cached uniform + bind group", dispatch_cached)
f = bench("1 dispatch through Device.dispatch", dispatch_fresh)
t = bench("10 dispatches in one submit, cached", ten_cached)
print(f"\n  per-dispatch when batched: {(t - s) / 10 * 1e3:7.1f} us")
print(f"  per-dispatch alone:        {(c - s) * 1e3:7.1f} us")
print(f"  Device.dispatch over a raw pass: {(f - c) * 1e3:7.1f} us")
