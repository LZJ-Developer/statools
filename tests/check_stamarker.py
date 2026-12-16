"""stamarker's acceptance test: the classifier's step and the saliency map.

Both losses are compared against float64 references written from the vendored
definitions, and both are kept literal:

* ``loss="batch"`` -- ``cross_entropy(softmax(mlp, dim=0), y)``, the authors'
  composition: a softmax down the batch axis, then a cross-entropy that
  normalises again over classes;
* ``loss="class"`` -- ``cross_entropy(mlp, y)``, the standard class-axis loss
  the deviation substitutes.

The encoder side is checked by ``check_epoch.py`` (the same passes with
``leaky_relu``), so here it is only exercised through the saliency map, whose
correctness depends on the whole chain: logits -> MLP VJP -> encoder VJP -> x.
The saliency path is the same in both modes; it is compared once per loss,
after each mode's own step has moved its weights to different values.
"""
import numpy as np

from statools.kernels.stagate_epoch import Epoch
from statools.kernels.stamarker import Classifier, saliency
from tools.run_stagate import graph

# the bar for every absolute deviation in this check
BAR = 2e-4


def reference_classifier(z, y, ws, bs, loss="batch"):
    """float64, straight from the vendored definitions.

    ``batch`` is ``StackMLPModule.forward`` + ``F.cross_entropy``: the score is
    a softmax down the batch axis, and ``cross_entropy`` treats that matrix as
    logits, normalising again over classes. ``class`` is ``F.cross_entropy`` on
    the logits directly.
    """
    a = [z]
    for w, b in zip(ws, bs, strict=True):
        a.append(a[-1] @ w + b)
    logits = a[-1]
    n = logits.shape[0]
    if loss == "class":
        m = logits.max(1, keepdims=True)
        ex = np.exp(logits - m)
        loss_v = float((m[:, 0] + np.log(ex.sum(1))
                        - logits[np.arange(n), y]).mean())
        dlogits = ex / ex.sum(1, keepdims=True)
        dlogits[np.arange(n), y] -= 1.0
        dlogits /= n
    else:
        e = np.exp(logits - logits.max(0, keepdims=True))     # softmax along batch
        score = e / e.sum(0, keepdims=True)
        m = score.max(1, keepdims=True)
        ex = np.exp(score - m)
        loss_v = float((m[:, 0] + np.log(ex.sum(1))
                        - score[np.arange(n), y]).mean())
        dscore = ex / ex.sum(1, keepdims=True)
        dscore[np.arange(n), y] -= 1.0
        dscore /= n
        # VJP of the batch-axis softmax
        dlogits = score * (dscore - (score * dscore).sum(0, keepdims=True))
    grads = []
    d = dlogits
    for i in reversed(range(len(ws))):
        grads.append((a[i].T @ d, d.sum(0)))
        d = d @ ws[i].T
    grads = grads[::-1]
    return loss_v, logits, grads, d


def read_mlp(dev, clf):
    """The MLP weights and biases as float64, at their current values."""
    ws = [np.frombuffer(dev.dev.queue.read_buffer(
                clf.b[f"w{i}"], 0, clf.dims[i] * clf.dims[i + 1] * 4),
            np.float32).reshape(clf.dims[i], clf.dims[i + 1]).astype(np.float64)
          for i in range(clf.k)]
    bs = [np.frombuffer(dev.dev.queue.read_buffer(
                clf.b[f"b{i}"], 0, clf.dims[i + 1] * 4),
            np.float32).astype(np.float64) for i in range(clf.k)]
    return ws, bs


def read_grads(dev, clf):
    """The gradients the last step produced (Adam read them, it does not clear them)."""
    gw = [np.frombuffer(dev.dev.queue.read_buffer(
                clf.b[f"gw{i}"], 0, clf.dims[i] * clf.dims[i + 1] * 4),
            np.float32).reshape(clf.dims[i], clf.dims[i + 1]).astype(np.float64)
          for i in range(clf.k)]
    gb = [np.frombuffer(dev.dev.queue.read_buffer(
                clf.b[f"gb{i}"], 0, clf.dims[i + 1] * 4),
            np.float32).astype(np.float64) for i in range(clf.k)]
    return gw, gb


def reference_saliency(x, src, dst, params, ws, bs, target="argmax"):
    """The vendored get_saliency_map: sum of gathered logits back to x."""
    w1, a1s, a1d, w2 = params
    def forward(xx):
        xp1 = xx @ w1
        u = (xp1 @ a1s)[src] + (xp1 @ a1d)[dst]
        sg = np.where(u > 0, u, 0.2 * u)              # leaky_relu(0.2)
        mx = np.full(len(np.unique(dst)), -np.inf)
        np.maximum.at(mx, dst, sg)
        ex = np.exp(sg - mx[dst])
        den = np.zeros(mx.size)
        np.add.at(den, dst, ex)
        att = ex / den[dst]
        out1 = np.zeros_like(xp1)
        np.add.at(out1, dst, att[:, None] * xp1[src])
        h1 = np.where(out1 > 0, out1, np.expm1(np.minimum(out1, 0.0)))
        z = h1 @ w2
        a = z
        for w, b in zip(ws, bs, strict=True):
            a = a @ w + b
        return z, a, (xp1, u, sg, ex, den, att, out1, h1)

    _z, logits, fw = forward(x)
    idx = logits.argmax(1) if target == "argmax" else np.full(x.shape[0], target)
    d = np.zeros_like(logits)
    d[np.arange(x.shape[0]), idx] = 1.0
    for w in reversed(ws):
        d = d @ w.T
    dz = d
    xp1, u, _sg, ex, den, att, out1, h1 = fw
    dh1 = dz @ w2.T
    dh1 = np.where(out1 <= 0, dh1 * (h1 + 1.0), dh1)
    # per edge, not per destination: the gradient of a per-edge weight is the
    # dot product on that edge, and it is divided by its own dst's normaliser
    datt = np.einsum("ec,ec->e", dh1[dst], xp1[src])
    dxp = np.zeros_like(xp1)
    np.add.at(dxp, src, att[:, None] * dh1[dst])
    dex = datt / den[dst]
    dden = np.zeros(den.size)
    np.add.at(dden, dst, -(datt * att) / den[dst])
    dact = np.where(u > 0, 1.0, 0.2)
    du = (dex + dden[dst]) * ex * dact
    dus = np.zeros(den.size)
    dud = np.zeros(den.size)
    np.add.at(dus, src, du)
    np.add.at(dud, dst, du)
    dxp = dxp + np.outer(dus, a1s) + np.outer(dud, a1d)
    return dxp @ w1.T, logits


def main(n=200, G=120, H=24, L=8, hidden=(30, 40, 30), n_class=5):
    src, dst = graph(n)
    rng = np.random.RandomState(11)
    x = rng.rand(n, G).astype(np.float32)
    y = rng.randint(0, n_class, n)
    print(f"{n} spots, {G} genes, H={H}, L={L}, {src.size} edges, "
          f"MLP {list(hidden)} -> {n_class}")

    ep = Epoch(x, src, dst, H=H, L=L, seed=5, activation="leaky")
    print("adapter:", ep.dev.adapter.info.get("device"))
    ep.epoch()                                    # train the encoder once
    ep.epoch(stop='forward')                      # activations for the weights read below
    ep.dev.sync()
    z = ep.dev.read("z", (n, L))
    ep.dev.queue.write_buffer(ep.b["z"], 0, np.zeros_like(z).tobytes())
    ep.forward(encoder_only=True)
    np.testing.assert_array_equal(ep.dev.read("z", (n, L)), z)
    w1 = ep.dev.read("w1", (G, H)).astype(np.float64)
    a1s = ep.dev.read("a1s", (H,)).astype(np.float64)
    a1d = ep.dev.read("a1d", (H,)).astype(np.float64)
    w2 = ep.dev.read("w2", (H, L)).astype(np.float64)

    worst = 0.0
    for loss in ("batch", "class"):
        print(f"\nloss={loss}")
        clf = Classifier(ep.dev, z, y, hidden=hidden, n_class=n_class, seed=3,
                         lr=1e-2, loss=loss)
        ws, bs = read_mlp(ep.dev, clf)

        loss_got = clf.step(z)
        # gradients the step produced, before the optimiser moved the weights
        gw, gb = read_grads(ep.dev, clf)

        loss_ref, _logits_ref, grads_ref, _ = reference_classifier(
            z.astype(np.float64), y, ws, bs, loss)
        dloss = abs(loss_got - loss_ref) / max(abs(loss_ref), 1e-6)
        worst = max(worst, dloss)
        print(f"  classifier loss  wgpu {loss_got:.6f}   reference {loss_ref:.6f}"
              f"   rel {dloss:9.2e}   {'ok' if dloss < BAR else 'FAIL'}")
        scale = max(np.abs(g).max() for g in
                    [*gw, *gb, *[g[0] for g in grads_ref],
                     *[g[1] for g in grads_ref]])
        for i in range(clf.k):
            for label, got, (want_w, want_b) in (
                    (f"gw{i}", gw[i], grads_ref[i]),
                    (f"gb{i}", gb[i], grads_ref[i])):
                want = want_w if label.startswith("gw") else want_b
                d = np.abs(got - want).max() / scale
                worst = max(worst, d)
                print(f"  {label:<5} {d:9.2e}   {'ok' if d < BAR else 'FAIL'}")

        # the saliency map runs on the weights the step just produced, so the
        # reference has to as well
        ws, bs = read_mlp(ep.dev, clf)
        clf.forward_only(z)
        dx_ref, logits_ref2 = reference_saliency(x.astype(np.float64), src, dst,
                                                 (w1, a1s, a1d, w2), ws, bs)
        # split the chain: is it the MLP VJP or the encoder VJP?
        idx = logits_ref2.argmax(1)
        dl = np.zeros_like(logits_ref2)
        dl[np.arange(n), idx] = 1.0
        dz_ref = dl.copy()
        for w in reversed(ws):
            dz_ref = dz_ref @ w.T
        dz_got = clf.grad_input(dl)
        sdz = max(np.abs(dz_ref).max(), 1e-30)
        print(f"  dz (MLP VJP) {np.abs(dz_got - dz_ref).max() / sdz:9.2e}")
        # inline reference for the same dz, straight from the vendored definition
        xp1 = x.astype(np.float64) @ w1
        u = (xp1 @ a1s)[src] + (xp1 @ a1d)[dst]
        sg = np.where(u > 0, u, 0.2 * u)
        mx = np.full(n, -np.inf); np.maximum.at(mx, dst, sg)
        ex = np.exp(sg - mx[dst])
        den = np.zeros(n); np.add.at(den, dst, ex)
        att_r = ex / den[dst]
        out1 = np.zeros_like(xp1); np.add.at(out1, dst, att_r[:, None] * xp1[src])
        h1r = np.where(out1 > 0, out1, np.expm1(np.minimum(out1, 0.0)))
        dh1 = dz_ref @ w2.T
        dh1 = np.where(out1 <= 0, dh1 * (h1r + 1.0), dh1)
        datt = (dh1[dst] * xp1[src]).sum(1)
        dxp = np.zeros_like(xp1); np.add.at(dxp, src, att_r[:, None] * dh1[dst])
        dden = np.zeros(n); np.add.at(dden, dst, -(datt * att_r) / den[dst])
        du = (datt / den[dst] + dden[dst]) * ex * np.where(u > 0, 1.0, 0.2)
        dus = np.zeros(n); dud = np.zeros(n)
        np.add.at(dus, src, du); np.add.at(dud, dst, du)
        dx_inline = (dxp + np.outer(dus, a1s) + np.outer(dud, a1d)) @ w1.T
        print(f"  ref_saliency vs inline "
              f"{np.abs(dx_ref - dx_inline).max() / max(np.abs(dx_inline).max(), 1e-30):9.2e}")
        dx_from_ref = ep.input_grad(dz_ref)
        sdx = max(np.abs(dx_ref).max(), 1e-30)
        print(f"  dx from ref dz {np.abs(dx_from_ref - dx_ref).max() / sdx:9.2e}")
        dx, _ = saliency(ep, clf)
        s = max(np.abs(dx_ref).max(), 1e-30)
        d = np.abs(dx.astype(np.float64) - dx_ref).max() / s
        worst = max(worst, d)
        print(f"  saliency dx {d:9.2e}   {'ok' if d < BAR else 'FAIL'}")
        del clf
    print(f"\nWORST OVERALL {worst:.2e}  {'PASS' if worst < BAR else 'FAIL'}")
    return worst


if __name__ == "__main__":
    raise SystemExit(0 if main() < BAR else 1)
