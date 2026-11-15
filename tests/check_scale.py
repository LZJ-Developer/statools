"""Real-scale forward: every ported tool at the tutorial's own n and F.

The numeric checks all run at n <= a few hundred and F <= a few dozen. Two
defect classes live only above that: a dispatch whose workgroup count is the
element count over 64 breaks past 4,194,240 elements (WebGPU caps a dispatch
at 65,535 workgroups), and a grid stride left at zero hangs the queue. The
2026-11-14 sweep of the 13 tutorials hit the first one in stavelo and
stadiffuser and never in `check_*`; the second is what `check_dispatch.py`
pins at the mechanism level.

This is the other half: build each kernel at the tutorial's shapes and run one
**forward**. Nothing is compared -- a forward that raises, hangs or returns
non-finite numbers is the failure. The shapes are the ones in
`docs/l2-tutorials.md`; the graph is synthetic but at the tutorial's density
(~13 directed edges per spot, self-loops included).

Not covered here, and covered by their L2 drivers instead: the tools whose
assembly is data-shaped (stamarker, stamapper, stascan, stalocator, stamo) and
stage's batch cap (its buffers are sized for `batch_size=512`, so it runs at
512 spots x 3,000 genes rather than 3,460 spots).
"""
import time

import numpy as np

from statools.kernels.stadiffuser import Autoencoder, init_ae_weights
from statools.kernels.stagate_epoch import Epoch
from statools.kernels.stage import Stage
from statools.kernels.stavelo import Veloc
from statools.kernels.stax import Stax
from tools.run_stagate import graph

# (name, spots, genes) at the tutorial's own size -- see docs/l2-tutorials.md
SHAPES = [("stagate", 3460, 3000), ("stax", 4226, 3000), ("stage", 512, 3000),
          ("stavelo", 3455, 1000), ("stadiffuser", 3431, 3000)]
K = 6


def run_one(name, n, f, seed=0):
    from statools.kernels.core import Device

    rng = np.random.RandomState(seed)
    src, dst = graph(n, k=K)
    x = rng.rand(n, f).astype(np.float32)
    t0 = time.perf_counter()
    if name == "stagate":
        ep = Epoch(x, src, dst, H=512, L=30, seed=seed)
        ep.bind()
        ep.forward()
        raw = ep.dev.queue.read_buffer(ep.b["rec"], 0, n * f * 4)
        out = np.frombuffer(raw, np.float32)
    elif name == "stax":
        st = Stax(x, src, dst)
        st.forward()
        out = st.dev.read("rec", (n, f))
    elif name == "stage":
        st = Stage(batch=n, genes=f, xd=2, seed=seed)
        st.set_batch(x, rng.rand(n, 2).astype(np.float32))
        st.step(update=False, stop="forward")
        out = st.dev.read("rec", (n, f))
    elif name == "stavelo":
        obs = {"s": x, "u": x, "ds": x, "du": x}
        v = Veloc(np.concatenate([x, x], 1), src, dst, obs,
                  dims=(f, 512, 30, 512), seed=seed)
        v.forward()
        out = np.asarray(v.dev.read("out", (n, 3 * f)))
    elif name == "stadiffuser":
        dev = Device()
        w = init_ae_weights(np.random.RandomState(seed), f)
        ae = Autoencoder(dev, n, w, src, dst)
        ae.forward(x)
        out = np.asarray(ae.recon())
    seconds = time.perf_counter() - t0
    finite = bool(np.isfinite(np.asarray(out)).all())
    return seconds, finite, int(np.asarray(src).size)


def main():
    worst = 0.0
    print(f"{'tool':<12}{'spots':>7}{'genes':>7}{'edges':>9}{'sec':>8}  verdict")
    for name, n, f in SHAPES:
        try:
            seconds, finite, edges = run_one(name, n, f)
        except Exception as exc:                      # noqa: BLE001 - the point
            print(f"{name:<12}{n:>7}{f:>7}{'':>9}{'':>8}  FAIL  "
                  f"{type(exc).__name__}: {exc}")
            worst = 1.0
            continue
        ok = finite
        worst = max(worst, 0.0 if ok else 1.0)
        print(f"{name:<12}{n:>7}{f:>7}{edges:>9}{seconds:>8.1f}  "
              f"{'PASS' if ok else 'FAIL  non-finite output'}")
    print(f"\nWORST OVERALL {worst:.2e}  {'PASS' if worst == 0.0 else 'FAIL'}")
    return worst


if __name__ == "__main__":
    raise SystemExit(0 if main() == 0.0 else 1)
