"""GPU dispatch profile at an existing benchmark shape, one tool per process.

    python -m tools.profile_kernels stascan
    python -m tools.profile_kernels staligner --compare-ordered

Requires wgpu-native timestamp queries inside passes. Shares are fractions
of the first-to-last GPU timestamp span, including gaps between submits.
Instrumentation can serialize GPU work. Compare to the interleaved wall
times and validate any projected gain on an uninstrumented training step.
"""

import argparse
import time
from collections import defaultdict
from unittest.mock import patch

import numpy as np
import wgpu
from wgpu.backends import wgpu_native

from tools import bench_denominators, bench_tools


def profile(fn, dev, *, sync=True, **_):
    capacity = 4096
    queries = dev.dev.create_query_set(type="timestamp", count=capacity)
    buf = dev.dev.create_buffer(size=8 * capacity, usage=(
        wgpu.BufferUsage.QUERY_RESOLVE | wgpu.BufferUsage.COPY_SRC))
    dispatch = dev.dispatch
    labels = []

    def measured(cp, name, *args, **kwargs):
        start = 2 * len(labels)
        if start >= capacity:
            raise RuntimeError("Too many dispatches for one timestamp query set")
        # Long Conv1D bias reductions use the shared colsum pipeline.
        if name == "colsum" and args[0][-1].endswith((".conv_1.bias", ".conv_2.bias")):
            labels.append("sd_convdb_colsum")
        else:
            labels.append(name)
        cp._write_timestamp(queries, start)
        dispatch(cp, name, *args, **kwargs)
        cp._write_timestamp(queries, start + 1)

    def step():
        fn()
        if sync:
            dev.sync()

    for _ in range(3):
        step()
    wall = [[], []]
    samples = defaultdict(list)
    for r in range(11):
        for trace in ([0, 1] if r % 2 == 0 else [1, 0]):
            labels.clear()
            with patch.object(dev, "dispatch", measured if trace else dispatch):
                start = time.perf_counter()
                step()
                wall[trace].append(1000 * (time.perf_counter() - start))
            if not trace:
                continue
            count = 2 * len(labels)
            if not count:
                raise RuntimeError("No Device.dispatch calls captured")
            enc = dev.create_command_encoder()
            enc.resolve_query_set(queries, 0, count, buf, 0)
            dev.dev.queue.submit([enc.finish()])
            raw = dev.dev.queue.read_buffer(buf, 0, count * 8)
            ticks = np.frombuffer(raw, np.uint64).astype(np.int64)
            if ticks[-1] <= ticks[0] or np.any(np.diff(ticks) < 0):
                raise RuntimeError("GPU timestamps overlap or have no resolution")
            shares = np.diff(ticks)[::2] / (ticks[-1] - ticks[0])
            totals = defaultdict(float)
            for name, share in zip(labels, shares):
                totals[name] += share
                if name.startswith("conv2d"):
                    totals["[all Conv2D]"] += share
                if name in ("sd_convdw", "sd_convdb", "sd_convdb_colsum"):
                    totals["[Conv1D dW + db]"] += share
                if name in ("gemm", "gemm_nn", "gemm_metal", "tn_reduce", "tn_ordered"):
                    totals["[GEMM + TN]"] += share
            for name, share in totals.items():
                samples[name].append(share)

    print(dev.adapter.info["device"], "wall ms (plain, traced)", np.median(wall, axis=1))
    print("Bracketed groups overlap individual kernels. Last column assumes 2x local speed.")
    print(f"{'kernel':28}    p25     p50     p75   Amdahl")
    for name in sorted(samples, key=lambda k: -np.median(samples[k])):
        lo, mid, hi = np.percentile(samples[name], [25, 50, 75])
        print(f"{name:28} {lo:7.1%} {mid:7.1%} {hi:7.1%} {1/(1-mid/2):7.2f}x")


def compare_ordered(fn, dev, **_):
    """A/B whole epochs on the same trajectory without GPU instrumentation."""
    current = dev.tn_grad

    def generic(cp, a, b, c, M, N, K, scope=None, *, ordered=False):
        if not ordered:
            return current(cp, a, b, c, M, N, K, scope=scope)
        dev.gemm(cp, a, b, c, M, N, K, A=(1, M), B=(N, 1), acc=1, scope=scope)

    times = [[], []]
    for r in range(18):
        for i in ([0, 1] if r % 2 == 0 else [1, 0]):
            with patch.object(dev, "tn_grad", (generic, current)[i]):
                start = time.perf_counter()
                for _ in range(10):
                    fn()
                dev.sync()
                if r >= 2:
                    times[i].append((time.perf_counter() - start) * 100)
    before, after = np.array(times)
    print("generic / ordered ms per epoch", np.median(times, axis=1))
    print("median paired speedup", np.median(before / after),
          "wins", int((before > after).sum()), "/", before.size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", choices=sorted(set(bench_tools.ROWS) | set(bench_denominators.FUNCS)))
    parser.add_argument("--compare-ordered", action="store_true")
    args = parser.parse_args()
    name = args.tool
    request = wgpu_native.GPUAdapter.request_device_sync

    def with_timestamps(adapter, **kwargs):
        features = {"timestamp-query", "timestamp-query-inside-passes",
                    "timestamp-query-inside-encoders"}
        missing = features - adapter.features
        if missing:
            raise RuntimeError(f"Adapter lacks {sorted(missing)}")
        kwargs["required_features"] = sorted(features.union(kwargs.get("required_features", ())))
        return request(adapter, **kwargs)

    if name in bench_denominators.FUNCS:
        module, build = bench_denominators, bench_denominators.FUNCS[name]
    else:
        module = bench_tools
        build = getattr(module, "stage_mixed" if name == "stage455" else name)
    if args.compare_ordered:
        if name not in {"stagate", "staligner", "staligner_triplet", "stamarker", "stacame"}:
            parser.error("select a benchmark using the shared graph encoder")
        with patch.object(module, "timed", compare_ordered):
            build()
        return
    with patch.object(wgpu_native.GPUAdapter, "request_device_sync", with_timestamps), \
            patch.object(module, "timed", profile):
        build()


if __name__ == "__main__":
    main()
