"""stage at the golden run's shape: does it train, and what does a step cost?

The golden run is ``runs/run-stage-1793775201915``: DLPFC 151673, 3000 HVGs,
batch 512, lr 1e-3, seed 1234, 5000 epochs, 11,109 spots in the generation
experiment -- 242.6 s of tool time on a CUDA card. That is 22 batches an epoch
and ~2.2 ms per batch step, which is why the survey calls stage a small-steps
tool rather than a FLOP one.

This driver reproduces the *shape* of that loop on the wgpu path: the same
batch, gene count and projection count, the same lr, and fresh random
projections per step exactly as ``rand_projections`` draws them. It reports the
latent/reconstruction split of the loss every 200 steps so training is visible
without putting a sync in the timed loop, then times a step with no readback
inside.

Not reproduced here: the h5ad load and HVG selection (host-side, once, and not
what the port changes), and the 5000-epoch budget (the trajectory matters, the
last 4700 epochs do not).

Usage: python run_stage.py [steps] [--phases]
"""
import sys
import time

import numpy as np

from statools.kernels.stage import Stage

B, G, XD, K = 512, 3000, 2, 1000


def batch(rng, n=B, g=G):
    """Counts shaped like a 10x slice: negative binomial, library-size scaled."""
    x = rng.negative_binomial(2, 0.3, size=(n, g)).astype(np.float32)
    x = np.log1p(x / x.mean(1, keepdims=True)).astype(np.float32)
    co = rng.rand(n, XD).astype(np.float32)   # the 2-D coordinates, scaled to 1
    return x, co


def main(steps=3000):
    np.random.seed(1234)                      # the vendored run's seed
    rng = np.random.RandomState(1234)
    x, co = batch(rng)
    st = Stage(B, G, xd=XD, seed=1234, lr=1e-3, n_proj=K)
    print(f"{B} spots x {G} genes, latent {XD}, {K} projections, lr 1e-3")
    print("adapter:", st.dev.adapter.info.get("device"))
    st.set_batch(x, co)

    t0 = time.perf_counter()
    first = last = None
    for i in range(steps):
        st.step(update=True)
        if i % 200 == 0 or i == steps - 1:
            loss = st.loss()                  # this syncs; not in the timed loop
            if first is None:
                first = tuple(loss)
            last = tuple(loss)
            print(f"  step {i:4d}  total {loss[0]:.6f}  latent {loss[1]:.6f}"
                  f"  recon {loss[2]:.6f}")
    st.dev.sync()
    wall = time.perf_counter() - t0
    print(f"\n{steps} steps in {wall:.2f} s  -> {wall / steps * 1e3:.3f} ms/step")
    print(f"total {first[0]:.6f} -> {last[0]:.6f}   "
          f"recon {first[2]:.6f} -> {last[2]:.6f}")

    for _ in range(5):
        st.step(update=True)
    st.dev.sync()
    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(10):
            st.step(update=True)
        st.dev.sync()
        best = min(best, (time.perf_counter() - t0) / 10 * 1e3)
    print(f"resident step (best of 3x10, no read inside): {best:.3f} ms")
    return best


def phases(reps=10):
    """Forward / backward / update split by ablation, as run_stagate.py does."""
    np.random.seed(1234)
    x, co = batch(np.random.RandomState(1234))
    st = Stage(B, G, xd=XD, seed=1234, lr=1e-3, n_proj=K)
    st.set_batch(x, co)

    def timeit(stop):
        for _ in range(3):
            st.step(update=(stop == "all"), stop=stop)
        st.dev.sync()
        best = float("inf")
        for _ in range(3):
            t0 = time.perf_counter()
            for _ in range(reps):
                st.step(update=(stop == "all"), stop=stop)
            st.dev.sync()
            best = min(best, (time.perf_counter() - t0) / reps * 1e3)
        return best

    f = timeit("forward")
    b = timeit("backward")
    a = timeit("all")
    print(f"\nper-step attribution (ablation, {reps} steps per point):")
    print(f"  forward      {f:7.3f} ms")
    print(f"  + backward   {b:7.3f} ms   (backward {b - f:.3f})")
    print(f"  + update     {a:7.3f} ms   (update {a - b:.3f})")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--phases" in sys.argv:
        phases()
    else:
        main(int(args[0]) if args else 3000)
