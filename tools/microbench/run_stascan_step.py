"""One training step of STASCAN at the golden run's shape, timed.

The golden run (`runs/run-stascan-1792944555093`) is 346 spots, 4 classes, 200
epochs of eleven batches of 32 at 224x224: 2200 steps in 115.3 s of tool time,
i.e. **52.4 ms/step** on a CUDA card in float32 (its own comment measures 30.1
ms under bf16 autocast).

This times the same step on the wgpu path: batch 32, 224x224 RGB in [0,1],
four classes, one batch reused (the timing does not depend on which images).
The data pipeline is not included -- the batches arrive already at 224x224 --
so the number is the model step, which is what the port replaces. Note that in
the golden run the loader ran with four workers, so its forward/backward and
its data pipeline overlapped.

    python -m tools.microbench.run_stascan_step
"""
import sys
import time

import numpy as np

from statools.kernels.stascan_net import StascanNet

BATCH, SIZE, NCLASS, REPEAT = 32, 224, 4, 10


def main():
    net = StascanNet(NCLASS, batch=BATCH, size=SIZE)
    print("adapter:", net.dev.adapter.info.get("device"))
    rng = np.random.RandomState(0)
    x = rng.uniform(0, 1, (BATCH, SIZE, SIZE, 3)).astype(np.float32)
    y = rng.randint(0, NCLASS, BATCH)

    for _ in range(3):                       # warm up the pipelines
        net.train_step(x, y)
    net.dev.sync()

    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(REPEAT):
            loss, _ = net.train_step(x, y)
        net.dev.sync()
        best = min(best, (time.perf_counter() - t0) / REPEAT * 1e3)
    print(f"wgpu step (fwd+loss+bwd+sgd)  {best:7.2f} ms   loss {loss:.4f}")
    print("golden CUDA run, float32:      52.40 ms   (115.3 s / 2200 steps)")
    print("same port on CUDA w/ bf16:     30.10 ms   (model.py's own note)")
    return best


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
