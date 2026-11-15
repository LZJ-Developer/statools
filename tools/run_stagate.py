"""Real stagate shape, end to end: does it train, and what does an epoch cost?

3639 spots x 3000 genes, hidden 512, latent 30, ~21k directed edges -- the
configuration table A of docs/gpu-port-survey.md measures against torch on the
same card. The loss is read every 25 epochs so the training check is visible
without putting a sync in the timed loop.
"""
import time

import numpy as np

from statools.kernels.stagate_epoch import Epoch  # noqa: E402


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


def main(n=3639, G=3000, H=512, L=30, epochs=200):
    src, dst = graph(n)
    rng = np.random.RandomState(3)
    # log-normal-ish counts, then scaled: the shape stagate sees
    x = (rng.negative_binomial(2, 0.3, size=(n, G)).astype(np.float32))
    x = np.log1p(x / x.mean(1, keepdims=True)).astype(np.float32)
    print(f"{n} spots x {G} genes, H={H}, L={L}, {src.size} directed edges")
    ep = Epoch(x, src, dst, H=H, L=L, lr=1e-3, wd=1e-4, max_norm=5.0)
    print("adapter:", ep.dev.adapter.info.get("device"))

    t0 = time.perf_counter()
    first = None
    for i in range(epochs):
        ep.epoch()
        if i % 25 == 0 or i == epochs - 1:
            st = np.frombuffer(ep.dev.queue.read_buffer(ep.b["stat"], 0, 16), np.float32)
            if first is None:
                first = float(st[0])
            print(f"  epoch {i:3d}  loss {st[0]:.6f}  |g| {st[1]:8.3f}  "
                  f"clip {st[2]:.3f}")
    ep.dev.dev.queue.read_buffer(ep.dev.get("stat"), 0, 4)
    wall = time.perf_counter() - t0
    print(f"\n{epochs} epochs in {wall:.2f} s  -> {wall / epochs * 1e3:.2f} ms/epoch")
    last = np.frombuffer(ep.dev.queue.read_buffer(ep.b["stat"], 0, 16), np.float32)
    print(f"loss {first:.6f} -> {last[0]:.6f}")

    # timed loop: no read inside, so this is the resident cost
    for _ in range(3):
        ep.epoch()
    ep.dev.dev.queue.read_buffer(ep.dev.get("stat"), 0, 4)
    best = float("inf")
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(10):
            ep.epoch()
        ep.dev.dev.queue.read_buffer(ep.dev.get("stat"), 0, 4)
        best = min(best, (time.perf_counter() - t0) / 10 * 1e3)
    print(f"resident epoch (best of 5x10, no sync inside): {best:.2f} ms")
    print("torch on the 5090, same shape:                3.60 ms")
    return best


def phases(n=3639, G=3000, H=512, L=30, reps=20):
    src, dst = graph(n)
    rng = np.random.RandomState(3)
    x = rng.negative_binomial(2, 0.3, size=(n, G)).astype(np.float32)
    x = np.log1p(x / x.mean(1, keepdims=True)).astype(np.float32)
    ep = Epoch(x, src, dst, H=H, L=L)
    def timeit(stop):
        for _ in range(3):
            ep.epoch(stop=stop)
        ep.dev.dev.queue.read_buffer(ep.dev.get("stat"), 0, 4)
        best = float("inf")
        for _ in range(4):
            t0 = time.perf_counter()
            for _ in range(10):
                ep.epoch(stop=stop)
            ep.dev.dev.queue.read_buffer(ep.dev.get("stat"), 0, 4)
            best = min(best, (time.perf_counter() - t0) / 10 * 1e3)
        return best

    f = timeit("forward")
    b = timeit("backward")
    a = timeit("all")
    print(f"\nper-epoch attribution (ablation, {reps} epochs per point):")
    print(f"  forward            {f:6.2f} ms")
    print(f"  + backward         {b:6.2f} ms   (backward {b-f:.2f})")
    print(f"  + clip + adam      {a:6.2f} ms   (update {a-b:.2f})")
    print(f"  torch on the 5090  {3.60:6.2f} ms")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "phases":
        phases()
    else:
        main()


