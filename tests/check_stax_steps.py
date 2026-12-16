"""stax across steps: the backward must not see its own last output.

``check_stax.py`` compares one step to a float64 reference and passed while
the port's KL ran to 1e39 over a few hundred steps. The defect was a buffer
two heads both accumulate into (``dz``, ``dh2``) or one that a kernel
multiplies in place (``dt``) and no step ever zeroed, so the second step's
gradient was the first's plus its own. A one-step check starts on zeros and
cannot see that.

The invariant that catches it needs no reference: with the parameters held
still and one draw of the sampling noise pinned (``step(eps=...)``), every
step computes the same gradient. This runs four backwards without updating
and compares the first one's gradient vector to each of the others, and the
clipped loss as well -- the loss is forward-only, so it must agree to the
last bit.
"""
import numpy as np

from statools.kernels.stax import Stax
from tools.run_stagate import graph

N, F, H, MULT, HEADS, SEED = 120, 60, 8, 3, 2, 7
STEPS = 4
BAR = 1e-6


def main():
    src, dst = graph(N)
    x = np.random.RandomState(SEED).rand(N, F).astype(np.float32)
    st = Stax(x, src, dst, h=H, multiple=MULT, heads=HEADS, seed=SEED,
              n_epoch=1000)

    runs, losses = [], []
    # the noise is pinned: with a fresh draw per step the step is a different
    # function each time, and the invariant is about the buffers, not the RNG
    eps = st.eps_np
    for _ in range(STEPS):
        # no update: the parameters, and so the whole step, are identical
        st.step(update=False, eps=eps)
        runs.append({k: np.asarray(v, np.float64).copy()
                     for k, v in st.grads_np().items()})
        losses.append(sum(st.loss()))

    scale = max(np.abs(v).max() for v in runs[0].values())
    worst, worst_name = 0.0, ""
    print(f"gradient vector at step 0: {len(runs[0])} blocks, max |g| {scale:.6f}")
    for i in range(1, STEPS):
        for k in runs[0]:
            d = np.abs(runs[i][k] - runs[0][k]).max() / scale
            if d > worst:
                worst, worst_name = d, f"step {i} {k}"
        dloss = abs(losses[i] - losses[0]) / max(1.0, abs(losses[0]))
        if dloss > worst:
            worst, worst_name = dloss, f"step {i} loss"
        print(f"  step {i}: gradient max deviation from step 0 "
              f"{max(np.abs(runs[i][k] - runs[0][k]).max() for k in runs[0]) / scale:.2e}"
              f"   loss {losses[i]:.6f}")
    print(f"\nlosses {', '.join(f'{v:.6f}' for v in losses)}")
    print(f"\nWORST OVERALL {worst:.2e} ({worst_name})  "
          f"{'PASS' if worst < BAR else 'FAIL'}")
    # A forward-only check misses a wrong clip factor. Poison unused
    # partials so a reduction that reads beyond its live prefix fails.
    poison = np.full(st.W, np.nan, np.float32)
    for _, part, _, _ in st.norm_plan:
        st.dev.queue.write_buffer(st.named[part], 0, poison)
    st.update()
    stat = st.dev.read("stat", (3,))
    expected = np.sqrt(sum((v ** 2).sum() for v in runs[-1].values()))
    np.testing.assert_allclose(stat[1], expected, rtol=2e-6)
    np.testing.assert_allclose(stat[2], min(1., st.max_norm / (expected + 1e-6)),
                               rtol=2e-6)
    from statools.stax._train import _train
    _, _, trace, _ = _train(x, src, dst, 1, SEED)
    assert trace["recon_first"] == trace["recon_last"]
    assert trace["kl_first"] == trace["kl_last"]
    return worst


if __name__ == "__main__":
    raise SystemExit(0 if main() < BAR else 1)
