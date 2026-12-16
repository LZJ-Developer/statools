"""What the counters say while the spmm runs: SM busy vs memory busy.

A Vulkan compute kernel is not visible to Nsight Compute here, so the
achieved utilisation comes from nvidia-smi sampled while the kernel loops.
utilization.gpu is the fraction of the sampling window at least one kernel was
resident; utilization.memory is the fraction of memory-controller bandwidth.

    PYTHONPATH=. .venv/bin/python -m tools.microbench.spmm_util
"""
import subprocess
import time

import numpy as np

from statools.kernels.core import U
from tools.microbench.spmm_bench import FEAT, SPMM, N, build, device, row_sorted


def sample(seconds, period=0.2):
    rows = []
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,utilization.memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=False).stdout.strip().splitlines()
        for line in out:
            i, g, m = (int(x) for x in line.split(","))
            rows.append((i, g, m))
        time.sleep(period)
    return rows


def main():
    dev = device()
    mod = dev.dev.create_shader_module(code=SPMM)
    dev.pipe["spmm"] = dev.dev.create_compute_pipeline(
        layout="auto", compute={"module": mod, "entry_point": "main"})
    src, dst, att = build(36_000_000)
    row_sorted(dev, src, dst, att)
    xp = np.random.default_rng(1).standard_normal((N, FEAT)).astype(np.float32)
    dev.register({"xp": dev.up(xp), "out": dev.buf((N, FEAT))})

    def sweep():
        base = 0
        while base < N:
            rows = min(65535, N - base)
            enc = dev.create_command_encoder()
            cp = dev.pass_(enc)
            dev.dispatch(cp, "spmm", ["att", "xp", "src", "sd", "ed", "out"],
                         U(FEAT, base, N), rows)
            cp.end()
            dev.submit(enc)
            base += rows
        dev.sync("out")

    sweep()
    import threading
    rows = []
    stop = threading.Event()

    def tick():
        while not stop.is_set():
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,utilization.gpu,utilization.memory",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, check=False).stdout.strip().splitlines()
            for line in out:
                i, g, m = (int(x) for x in line.split(","))
                rows.append((i, g, m))
            time.sleep(0.15)

    t = threading.Thread(target=tick)
    t.start()
    t0 = time.perf_counter()
    n = 0
    while time.perf_counter() - t0 < 6.0:
        sweep()
        n += 1
    busy = (time.perf_counter() - t0) / n
    stop.set()
    t.join()
    print(f"spmm wall {busy*1e3:.2f} ms over {n} sweeps")
    per = {}
    for i, g, m in rows:
        per.setdefault(i, []).append((g, m))
    for i in sorted(per):
        g = max(x for x, _ in per[i])
        m = max(y for _, y in per[i])
        if g or m:
            print(f"  gpu{i}: sm {g}%  mem {m}%  (samples {len(per[i])})")


if __name__ == "__main__":
    main()
