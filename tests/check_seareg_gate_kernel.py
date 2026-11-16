"""The device depth gate against a float64 transcription of upstream's gate.

``seareg/multislice/model.py:correct_peak_message`` replaces the spot half of
the first layer with a row-wise blend of itself and a gate-trusted
neighbourhood mean::

    clean = S (u1 * (1-g)) / max(S (1-g), EPS)
    u1   <- u1 + c * (clean - u1)

where ``c`` collects the receiver weight, the coherence delta and the
microgain displacement (upstream applies them in three steps, but all three
multiply the same ``clean - u1``). ``EPS`` is ``geometry.EPS``, 1e-8.

Three things are checked, in this order:

* the transcription's *own* analytic gradient against central differences, so
  that a wrong chain rule cannot pass by being reproduced on the device;
* the device's forward against the transcription;
* the device's backward (after the global clip) against the analytic gradient.

The graph here is the T6 shape: a spot graph and a block adjacency, no DNA
table, since the multislice gate model has no ``dna`` term -- ``propagate``
in ``gate.py`` takes one and never reads it.
"""
import numpy as np
import scipy.sparse as sp

from statools.kernels.core import Device
from statools.kernels.seareg import LightGCN

REL = 2e-5
EPS = 1e-8


def _normalise(src, dst, vals, n):
    """``D^-1/2 A D^-1/2`` from an already two-directional edge list."""
    deg = np.bincount(dst, weights=vals, minlength=n)
    den = np.sqrt(np.maximum(deg, 1e-12))
    return vals / den[dst] / den[src]


def _gate_clean(Sraw, u1, w):
    den = Sraw @ w
    return (Sraw @ (u1 * w[:, None])) / np.maximum(den, EPS)[:, None], den


def _forward(E0, A, Sraw, Sg, g, c, ns):
    u0 = E0[:ns]
    w = 1.0 - g
    x1 = A @ E0
    u1, p1 = x1[:ns].copy(), x1[ns:]
    clean, _ = _gate_clean(Sraw, u1, w)
    u1s = u1 + c[:, None] * (clean - u1) + Sg @ u0
    x2 = A @ np.vstack([u1s, p1])
    u2s = x2[:ns] + Sg @ u1s
    return u1s + u2s, p1 + x2[ns:]


def _objective(E0, A, Sraw, Sg, g, c, usr, pos, neg, w, cu, cp, ns, G, R):
    u, p = _forward(E0, A, Sraw, Sg, g, c, ns)
    ug, q = u[usr], p[pos]
    n4 = p[neg].reshape(G, R, -1)
    s = (ug * q).sum(1, keepdims=True) - (ug[:, None, :] * n4).sum(2)
    bpr = (np.logaddexp(0.0, -s) * w.reshape(G, R)).sum()
    reg = 0.5 * ((cu * (E0[:ns] ** 2).sum(1)).sum()
                 + (cp * (E0[ns:] ** 2).sum(1)).sum())
    return bpr + reg


def _grads(E0, A, Sraw, Sg, g, c, usr, pos, neg, w, cu, cp, ns, G, R):
    """The chain rule the device implements, written out."""
    u, p = _forward(E0, A, Sraw, Sg, g, c, ns)
    ug, q = u[usr], p[pos]
    n4 = p[neg].reshape(G, R, -1)
    s = (ug * q).sum(1, keepdims=True) - (ug[:, None, :] * n4).sum(2)
    ds = (1.0 / (1.0 + np.exp(-s)) - 1.0) * w.reshape(G, R)
    dout = np.zeros_like(E0)
    np.add.at(dout, usr, ds.sum(1)[:, None] * q - (ds[:, :, None] * n4).sum(1))
    np.add.at(dout, ns + pos, ds.sum(1)[:, None] * ug)
    for r in range(R):
        np.add.at(dout, ns + neg.reshape(G, R)[:, r], -(ds[:, r][:, None] * ug))
    # d u1s: the output's share, the radius term of the second layer, and the
    # spot rows of the first layer's message
    Y = dout[:ns] + Sg @ dout[:ns] + (A @ dout)[:ns]
    V = dout[ns:] + (A @ dout)[ns:]
    wgt = 1.0 - g
    _, den = _gate_clean(Sraw, (A @ E0)[:ns], wgt)
    # d u1 = (1-c) Y + w * S'((c/den) * Y): c/den is a receiver-row weight and
    # so sits inside the transposed mean, w a source-row weight and so outside
    Z = (1.0 - c)[:, None] * Y + wgt[:, None] * (
        Sraw @ ((c / np.maximum(den, EPS))[:, None] * Y))
    dE = A @ np.vstack([Z, V])
    dE[:ns] += Sg @ Y
    dE[:ns] += cu[:, None] * E0[:ns]
    dE[ns:] += cp[:, None] * E0[ns:]
    return dE


def check():
    rng = np.random.default_rng(23)
    # D is 64 because the BPR scoring shader spans a row with 16 vec4 lanes;
    # anything narrower reads across rows and the loss is not comparable
    ns, npx, D, G, R = 14, 9, 64, 6, 3
    N = G * R
    n = ns + npx
    rs = 0.4

    # block adjacency: a random bipartite positive set, both directions
    pairs = [(i, j) for i in range(ns) for j in range(npx)]
    pick = rng.choice(len(pairs), size=40, replace=False)
    rows = np.array([pairs[k][0] for k in pick])
    cols = np.array([pairs[k][1] for k in pick])
    src = np.concatenate([rows, cols + ns])
    dst = np.concatenate([cols + ns, rows])
    att = _normalise(src, dst, np.ones(src.size), n)
    A = sp.coo_matrix((att, (dst, src)), (n, n)).tocsr()

    # spot graph: a ring plus the next neighbour, normalised, then scaled
    ring = np.arange(ns)
    s1 = ring
    s2 = (ring + 1) % ns
    s3 = (ring + 2) % ns
    src_s = np.concatenate([s1, s2, s3, s2, s3, s1])
    dst_s = np.concatenate([s2, s3, s1, s1, s2, s3])
    raw = _normalise(src_s, dst_s, np.ones(src_s.size), ns)
    Sraw = sp.coo_matrix((raw, (dst_s, src_s)), (ns, ns)).tocsr()
    Sg = Sraw * rs

    # the gate: a receiver weight per spot, and g the untrusted share
    g = (rng.random(ns) * 0.6).astype(np.float32)
    c = ((1.0 - g) * rng.random(ns) * 0.9).astype(np.float32)

    # sampler-style grouped triplets
    usr = np.sort(rng.integers(0, ns, G))
    pos = rng.integers(0, npx, G)
    seen = set(zip(rows.tolist(), cols.tolist()))
    neg = np.zeros(N, np.int64)
    for t in range(N):
        u = int(usr[t // R])
        while True:
            cand = int(rng.integers(0, npx))
            if (u, cand) not in seen:
                neg[t] = cand
                break
    tw = np.full(N, 1.0 / N, np.float32)
    cu = (np.bincount(usr, minlength=ns) / N).astype(np.float64) * 0.3
    cp = ((np.bincount(pos, minlength=npx) + np.bincount(neg, minlength=npx))
          / N).astype(np.float64) * 0.3

    dev = Device()
    model = LightGCN(dev, ns, npx, dim=D, seed=7)
    model.set_graph(src, dst, att.astype(np.float32))
    model.set_spatial(src_s, dst_s, (raw * rs).astype(np.float32),
                      att_unscaled=raw.astype(np.float32))
    model.set_gate(g, c)
    model.set_bpr(usr.astype(np.uint32), pos.astype(np.uint32),
                  neg.astype(np.uint32), tw)
    model.set_ego(cu.astype(np.float32), cp.astype(np.float32))
    E0 = model.emb.astype(np.float64)
    side = (A, Sraw, Sg, g.astype(np.float64), c.astype(np.float64))
    fwd = (*side, ns)
    args = (*side, usr, pos, neg, tw, cu, cp, ns, G, R)

    def rel(a, b):
        return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))

    # 1. the transcription's analytic gradient, against central differences on
    #    its own objective -- the derivation is what is on trial here
    dE_a = _grads(E0, *args)
    h = 1e-5
    worst = 0.0
    for (i, j) in ((0, 0), (ns - 1, D - 1), (3, 5), (ns + npx - 1, 2),
                   (ns, 7), (2, 9)):
        Ep, Em = E0.copy(), E0.copy()
        Ep[i, j] += h
        Em[i, j] -= h
        num = (_objective(Ep, *args) - _objective(Em, *args)) / (2 * h)
        worst = max(worst, abs(num - dE_a[i, j]) / max(abs(num), 1e-12))
    print(f"gated chain rule vs finite differences: worst rel {worst:.2e}")
    assert worst < 1e-5, worst

    # 2. the device forward
    model.propagate()
    u_ref, p_ref = _forward(E0, *fwd)
    u_out = dev.read("sr_uout", (ns, D)).astype(np.float64)
    p_out = dev.read("sr_pout", (npx, D)).astype(np.float64)
    print(f"gated propagate: u rel {rel(u_out, u_ref):.2e} "
          f"p rel {rel(p_out, p_ref):.2e}")
    assert rel(u_out, u_ref) < REL and rel(p_out, p_ref) < REL

    # 3. the device loss and gradient. A clip below the gradient norm, so the
    #    two-pass reduction is exercised rather than skipped.
    loss = model.bpr_forward()
    diff = ((u_ref[usr] * p_ref[pos]).sum(1, keepdims=True)
            - (u_ref[usr][:, None, :] * p_ref[neg].reshape(G, R, -1)).sum(2))
    loss_ref = float((np.logaddexp(0.0, -diff) * tw.reshape(G, R)).sum())
    print(f"gated bpr loss port {loss:.6f} ref {loss_ref:.6f} "
          f"rel {abs(loss - loss_ref) / abs(loss_ref):.2e}")
    assert abs(loss - loss_ref) / abs(loss_ref) < REL

    gnorm = float(np.sqrt((dE_a ** 2).sum()))
    clip = 0.3 * gnorm
    model.bpr_grads()
    model.backward()
    model._ego()
    model.clip_grads(clip)
    scale = min(1.0, clip / gnorm)
    dE_dev = dev.read("sr_grad", (n, D)).astype(np.float64)
    print(f"gated gradient (scale {scale:.3f}): rel "
          f"{rel(dE_dev, dE_a * scale):.2e}")
    assert rel(dE_dev, dE_a * scale) < REL

    # 4. clearing the gate returns the ungated path -- the same code, no
    #    correction: compare against the plain two-layer sum
    model.clear_gate()
    model.propagate()
    x1 = A @ E0
    u1 = x1[:ns] + Sg @ E0[:ns]
    x2 = A @ np.vstack([u1, x1[ns:]])
    u_plain = u1 + x2[:ns] + Sg @ u1
    u_dev = dev.read("sr_uout", (ns, D)).astype(np.float64)
    print(f"clear_gate: u rel {rel(u_dev, u_plain):.2e}")
    assert rel(u_dev, u_plain) < REL

    # 5. ``accumulate`` adds this batch's share instead of replacing it: one
    #    batch alone, then the same batch accumulated on top, is twice it.
    #    That is how four slices feed one optimizer step.
    #    Each call gets its own command buffer: inside one, two dispatches of the
    #    same (pipeline, buffers) pair would both read the later uniform.
    model.set_gate(g, c)
    model.backward()
    dev.sync()
    once = dev.read("sr_grad", (n, D)).astype(np.float64)
    model.backward()
    model.backward(accumulate=True)
    dev.sync()
    twice = dev.read("sr_grad", (n, D)).astype(np.float64)
    print(f"accumulate: twice-vs-once rel {rel(twice, 2 * once):.2e}")
    assert rel(twice, 2 * once) < REL

    # 6. a gate of g=0 (the whole neighbourhood trusted) with c=0 changes
    #    nothing: the correction is a no-op at the identity point
    model.set_gate(np.zeros(ns, np.float32), np.zeros(ns, np.float32))
    model.propagate()
    u_dev = dev.read("sr_uout", (ns, D)).astype(np.float64)
    print(f"identity gate (g=c=0): u rel {rel(u_dev, u_plain):.2e}")
    assert rel(u_dev, u_plain) < REL
    print("check_seareg_gate_kernel: ok")


if __name__ == "__main__":
    check()
