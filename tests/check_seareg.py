"""SEAREG's LightGCN step, against a float64 transcription of upstream's math.

What is compared, and against what. The reference here is written from
``seareg/model.py:LightGCN.propagate``, ``seareg/loss.py:_edge_sums`` and
``seareg/loss.py:_weighted_ego_regularization`` rather than from the device
code, in float64, on the motif-free single-section path -- the path the
tutorial's default run takes. Torch is not imported: the CUDA fused scoring
kernel is what the port is measured against in ``tools/microbench/bpr_bench.py``; this
file is about arithmetic.

* propagation -- ``out = (I + A) A E0`` over the symmetric-normalised block
  adjacency, spot half and peak half separately;
* the sampled BPR -- loss, ``ds``, ``du`` and ``dp`` from the sampler's
  group-major triplets, so the ``pn_r`` negatives of a group share one user
  row (the layout the scoring kernel depends on);
* the backward through the two layers -- ``dE0 = A (dE + A dE)``, which is the
  transpose chain of the linear propagation and uses the same two matmuls;
* the weighted ego L2 -- applied to the *initial* tables, as upstream does,
  not to the propagated embeddings;
* one optimizer step -- the tables after Adam, against a float64 Adam.

The section after these covers the spatial and DNA terms of ``propagate``,
including ``kout = k1 + k2`` and the motif table's gradient, as a separate pass
against the same float64 transcription. What is not covered: the multislice
motifs and the streamed loss backends.

The bar is 2e-5 relative: everything is float32 on the device and float64 in
the reference, and the loss is a sum over a few hundred triplets.
"""
import numpy as np
import scipy.sparse as sp

from statools.kernels.core import Device
from statools.kernels.seareg import LightGCN

REL = 2e-5


def normalise(src, dst, att, n):
    """``graph.normalized_adjacency``: symmetric, both directions, D^-1/2 A D^-1/2.

    Returns the matrix and the normalised per-edge values, which is what the
    device side is handed: the port does not normalise, the caller does.
    """
    # the block edge list already carries both directions; symmetrising here
    # would double every weight
    row, col, vals = np.asarray(src), np.asarray(dst), np.asarray(att)
    deg = np.bincount(row, weights=vals, minlength=n)
    den = np.sqrt(np.maximum(deg, 1e-12))
    normed = vals / den[row] / den[col]
    return sp.coo_matrix((normed, (row, col)), (n, n)).tocsr(), normed


def reference_step(E0, A, S, usr, pos, neg, w, R, lr, t, cu, cp):
    """One step of upstream's arithmetic in float64."""
    n_spot = S
    G = usr.size
    x1 = A @ E0
    x2 = A @ x1
    out = x1 + x2
    u_all, p_all = out[:n_spot], out[n_spot:]
    u = u_all[usr]
    q = p_all[pos]
    n4 = p_all[neg].reshape(G, R, -1)
    s = (u * q).sum(1, keepdims=True) - (u[:, None, :] * n4).sum(2)
    tw = w.reshape(G, R)
    loss = (np.logaddexp(0.0, -s) * tw).sum()
    ds = (1.0 / (1.0 + np.exp(-s)) - 1.0) * tw
    du_g = ds.sum(1)[:, None] * q - (ds[:, :, None] * n4).sum(1)

    dE = np.zeros_like(E0)
    np.add.at(dE, usr, du_g)
    np.add.at(dE, n_spot + pos, ds.sum(1)[:, None] * u)
    for r in range(R):
        np.add.at(dE, n_spot + neg.reshape(G, R)[:, r],
                  -(ds[:, r][:, None] * u))

    dE0 = A @ (dE + A @ dE)
    dE0[:n_spot] += cu[:, None] * E0[:n_spot]
    dE0[n_spot:] += cp[:, None] * E0[n_spot:]

    t = t + 1
    m = 0.9 * np.zeros_like(E0)          # first step: moments start at zero
    v = 0.999 * np.zeros_like(E0)
    m = 0.9 * m + 0.1 * dE0
    v = 0.999 * v + 0.001 * dE0 * dE0
    E1 = E0 - lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return loss, E1


def check():
    rng = np.random.default_rng(3)
    S, P, D, G, R = 64, 128, 64, 32, 5
    N = G * R
    n = S + P

    src = rng.integers(0, S, 600).astype(np.uint32)
    dst = rng.integers(0, P, 600).astype(np.uint32)
    att = (rng.random(600) + 0.1).astype(np.float32)
    block_src = np.concatenate([src, S + dst])
    block_dst = np.concatenate([S + dst, src])
    block_att = np.concatenate([att, att])
    A, block_att_norm = normalise(block_src, block_dst,
                                  block_att.astype(np.float64), n)

    usr = (np.arange(G) % S).astype(np.uint32)
    pos = ((np.arange(G) * 5) % P).astype(np.uint32)
    neg = rng.integers(0, P, N).astype(np.uint32)
    w = (rng.random(N) + 0.5).astype(np.float32)
    cu = (rng.random(S) * 0.1).astype(np.float32)
    cp = (rng.random(P) * 0.1).astype(np.float32)
    lr = 1e-2

    dev = Device()
    model = LightGCN(dev, S, P, dim=D, seed=7)
    model.set_graph(block_src, block_dst, block_att_norm.astype(np.float32))
    model.set_bpr(usr, pos, neg, w)
    model.set_ego(cu, cp)
    E0 = model.emb.astype(np.float64)

    loss_ref, E1_ref = reference_step(E0, A, S, usr, pos, neg, w, R, lr, 0,
                                      cu.astype(np.float64), cp.astype(np.float64))

    model.propagate()
    x1 = dev.read("sr_x1", (n, D)).astype(np.float64)
    x2 = dev.read("sr_x2", (n, D)).astype(np.float64)
    ref_x1 = A @ E0
    ref_x2 = A @ ref_x1
    out_ref = ref_x1 + ref_x2
    print(f"propagate x1 rel {np.abs(x1 - ref_x1).max() / np.abs(ref_x1).max():.2e}"
          f"  out rel {np.abs(x2 - out_ref).max() / np.abs(out_ref).max():.2e}")
    assert np.abs(x1 - ref_x1).max() / np.abs(ref_x1).max() < REL
    assert np.abs(x2 - out_ref).max() / np.abs(out_ref).max() < REL

    loss = model.bpr_forward()
    print(f"bpr loss port {loss:.6f}  ref {loss_ref:.6f}  "
          f"rel {abs(loss - loss_ref) / abs(loss_ref):.2e}")
    assert abs(loss - loss_ref) / abs(loss_ref) < REL

    model.bpr_grads()
    model.backward()
    # E1_ref was produced with the ego term folded in; the raw backward is
    # compared through the step below, and the ego term is checked by turning
    # it off here.
    model.set_ego(np.zeros(S, np.float32), np.zeros(P, np.float32))
    model.backward()
    raw = dev.read("sr_grad", (n, D)).astype(np.float64)

    A64 = A
    dE = np.zeros((n, D))
    du_g = None
    # rebuild the reference dE the same way the reference step does
    x2_ref = ref_x1 + ref_x2
    u_all, p_all = x2_ref[:S], x2_ref[S:]
    u = u_all[usr]
    q = p_all[pos]
    n4 = p_all[neg].reshape(G, R, -1)
    s = (u * q).sum(1, keepdims=True) - (u[:, None, :] * n4).sum(2)
    tw = w.reshape(G, R)
    ds_ref = (1.0 / (1.0 + np.exp(-s)) - 1.0) * tw
    du_g = ds_ref.sum(1)[:, None] * q - (ds_ref[:, :, None] * n4).sum(1)
    np.add.at(dE, usr, du_g)
    np.add.at(dE, S + pos, ds_ref.sum(1)[:, None] * u)
    for r in range(R):
        np.add.at(dE, S + neg.reshape(G, R)[:, r], -(ds_ref[:, r][:, None] * u))
    ref_raw = A64 @ (dE + A64 @ dE)
    print(f"backward dE0 rel {np.abs(raw - ref_raw).max() / np.abs(ref_raw).max():.2e}")
    assert np.abs(raw - ref_raw).max() / np.abs(ref_raw).max() < REL

    # one full step, ego included
    model.set_ego(cu, cp)
    model.propagate()
    step_loss = model.bpr_forward()
    model.bpr_grads()
    model.backward()
    model._ego()
    model.adam(lr)
    E_after = dev.read("sr_emb", (n, D)).astype(np.float64)
    rel = np.abs(E_after - E1_ref).max() / np.abs(E1_ref).max()
    print(f"one Adam step: loss {step_loss:.6f} vs {loss_ref:.6f}, "
          f"tables rel {rel:.2e}")
    assert rel < 5e-5, rel
    print("check_seareg: ok")




# --------------------------------------------------------------------------
# The tutorials enable both optional terms of ``propagate``: a scaled spatial
# graph on the spot half and the peak/motif graph on the peak half, where
# ``r_dna`` weights the peak output of each ``D`` application and the motif
# half runs unweighted (``model.py:32-54``). This section transcribes that path
# and the whole step around it -- ego L2, motif L2, global gradient clip, Adam,
# motif row cap -- and checks the device against it, including ``kout``.
# --------------------------------------------------------------------------
def _forward(E0, K0, A, Sg, Dg, rd, ns, npx):
    """``out_u, out_p, kout`` for the two-layer sum with the two side terms."""
    u0, p0 = E0[:ns], E0[ns:]
    x1 = A @ E0
    u1, p1 = x1[:ns].copy(), x1[ns:].copy()
    u1 = u1 + Sg @ u0
    k1 = kout = None
    if Dg is not None:
        t = Dg @ np.vstack([p0, K0])
        p1 = p1 + rd * t[:npx]
        k1 = t[npx:]
    x2 = A @ np.vstack([u1, p1])
    u2, p2 = x2[:ns].copy(), x2[ns:].copy()
    u2 = u2 + Sg @ u1
    if Dg is not None:
        t = Dg @ np.vstack([p1, k1])
        p2 = p2 + rd * t[:npx]
        kout = k1 + t[npx:]
    return u1 + u2, p1 + p2, kout


def _objective(E0, K0, A, Sg, Dg, rd, usr, pos, neg, w, cu, cp, ck, ns, npx,
               G, R):
    """BPR + ego L2 + motif L2 as one float64 scalar (the finite-difference target)."""
    u, p, _kout = _forward(E0, K0, A, Sg, Dg, rd, ns, npx)
    ug, q = u[usr], p[pos]
    n4 = p[neg].reshape(G, R, -1)
    s = (ug * q).sum(1, keepdims=True) - (ug[:, None, :] * n4).sum(2)
    bpr = (np.logaddexp(0.0, -s) * w.reshape(G, R)).sum()
    reg = 0.5 * ((cu * (E0[:ns] ** 2).sum(1)).sum()
                 + (cp * (E0[ns:] ** 2).sum(1)).sum())
    reg_k = 0.5 * (ck * (K0 ** 2).sum(1)).sum()
    return bpr + reg + reg_k


def _grads(E0, K0, A, Sg, Dg, rd, usr, pos, neg, w, cu, cp, ck, ns, npx, G, R):
    """The analytic gradient of ``_objective``; every graph is symmetric."""
    u, p, _kout = _forward(E0, K0, A, Sg, Dg, rd, ns, npx)
    ug, q = u[usr], p[pos]
    n4 = p[neg].reshape(G, R, -1)
    s = (ug * q).sum(1, keepdims=True) - (ug[:, None, :] * n4).sum(2)
    ds = (1.0 / (1.0 + np.exp(-s)) - 1.0) * w.reshape(G, R)
    dout = np.zeros_like(E0)
    np.add.at(dout, usr, ds.sum(1)[:, None] * q - (ds[:, :, None] * n4).sum(1))
    np.add.at(dout, ns + pos, ds.sum(1)[:, None] * ug)
    for r in range(R):
        np.add.at(dout, ns + neg.reshape(G, R)[:, r], -(ds[:, r][:, None] * ug))
    # dX = dout + A dout + [S dout_u ; rd * D [dout_p ; 0]]
    dX = dout + A @ dout
    dX[:ns] += Sg @ dout[:ns]
    dk1 = None
    if Dg is not None:
        t = Dg @ np.vstack([dout[ns:], np.zeros_like(K0)])
        dX[ns:] += rd * t[:npx]
        # k1 is unscaled, but the gradient reaching it carries r_dna because
        # p2 = p2 + r_dna * t2 and t2 reads k1
        dk1 = rd * t[npx:]
    dE = A @ dX
    dE[:ns] += Sg @ dX[:ns]
    dK = np.zeros_like(K0)
    if Dg is not None:
        # r_dna scales the peak *input* rows of the second application; the
        # motif half of the result is K0's gradient, unweighted
        t = Dg @ np.vstack([rd * dX[ns:], dk1])
        dE[ns:] += t[:npx]
        dK = t[npx:]
    dE[:ns] += cu[:, None] * E0[:ns]
    dE[ns:] += cp[:, None] * E0[ns:]
    dK += ck[:, None] * K0
    return dE, dK


def _adam_step(W, GR, lr, t):
    m = 0.9 * np.zeros_like(W) + 0.1 * GR
    v = 0.999 * np.zeros_like(W) + 0.001 * GR * GR
    return W - lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)


def _block(rows, cols, n_rows, offset, n):
    """Symmetric block edge list and its D^-1/2 A D^-1/2 values, both directions."""
    src = np.concatenate([rows, cols + offset])
    dst = np.concatenate([cols + offset, rows])
    vals = np.ones(src.size)
    deg = np.bincount(dst, weights=vals, minlength=n)
    den = np.sqrt(np.maximum(deg, 1e-12))
    return src, dst, (vals / den[dst] / den[src])


def check_full():
    rng = np.random.default_rng(11)
    ns, npx, nk, D, G, R = 40, 32, 6, 64, 24, 4
    N = G * R
    n = ns + npx
    lr, cap = 5e-3, 0.5     # clip is set below, so that it binds

    # spot/peak block adjacency from a random bipartite positive set
    all_pairs = [(i, j) for i in range(ns) for j in range(npx)]
    pick = rng.choice(len(all_pairs), size=180, replace=False)
    rows = np.array([all_pairs[k][0] for k in pick])
    cols = np.array([all_pairs[k][1] for k in pick])
    src, dst, att = _block(rows, cols, ns, ns, n)
    A = sp.coo_matrix((att, (dst, src)), (n, n)).tocsr()

    # spatial graph among spots, scaled by rs
    sr = rng.integers(0, ns, 90)
    sc = (sr + rng.integers(1, 4, 90)) % ns
    keep = sr != sc
    ss, sd_, sa = _block(sr[keep], sc[keep], ns, 0, ns)
    rs = 0.37
    Sg = sp.coo_matrix((rs * sa, (sd_, ss)), (ns, ns)).tocsr()

    # peak/motif block graph, unscaled; r_dna weights the peak output only
    pr = np.repeat(np.arange(npx), 2)
    pc = rng.integers(0, nk, pr.size)
    ps, pd_, pa = _block(pr, pc, npx, npx, npx + nk)
    rd = 0.21
    Dg = sp.coo_matrix((pa, (pd_, ps)), (npx + nk, npx + nk)).tocsr()

    # the sampler's group-major triplets, weights and coefficients
    usr = np.sort(rng.integers(0, ns, G))
    pos = rng.integers(0, npx, G)
    observed = set(zip(rows.tolist(), cols.tolist()))
    neg = np.zeros(N, np.int64)
    for t in range(N):
        u = usr[t // R]
        while True:
            cand = int(rng.integers(0, npx))
            if (int(u), cand) not in observed:
                neg[t] = cand
                break
    w = np.full(N, 1.0 / N, np.float32)
    cu = (np.bincount(usr, minlength=ns) / N).astype(np.float64)
    cp = ((np.bincount(pos, minlength=npx) + np.bincount(neg, minlength=npx))
          / N).astype(np.float64)
    ck = (rng.random(nk) * 0.02 + 0.01)

    dev = Device()
    model = LightGCN(dev, ns, npx, dim=D, seed=5, n_kmer=nk)
    model.set_graph(src, dst, att.astype(np.float32))
    model.set_spatial(ss, sd_, (rs * sa).astype(np.float32))
    model.set_dna(ps, pd_, pa.astype(np.float32), rd)
    model.set_bpr(usr.astype(np.uint32), pos.astype(np.uint32),
                  neg.astype(np.uint32), w)
    model.set_ego(cu.astype(np.float32), cp.astype(np.float32))
    model.set_kmer_reg(ck.astype(np.float32))
    E0 = model.emb.astype(np.float64)
    K0 = model.kmer.astype(np.float64)
    args = (A, Sg, Dg, rd, usr, pos, neg, w, cu, cp, ck, ns, npx, G, R)

    def rel(a, b):
        return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))

    # 1. the forward, against the transcription
    model.propagate()
    u_ref, p_ref, kout_ref = _forward(E0, K0, *args[:4], ns, npx)
    u_out = dev.read("sr_uout", (ns, D)).astype(np.float64)
    p_out = dev.read("sr_pout", (npx, D)).astype(np.float64)
    kout_out = model.motif_embedding().astype(np.float64)
    print(f"propagate(spatial+dna) u rel {rel(u_out, u_ref):.2e} "
          f"p rel {rel(p_out, p_ref):.2e} kout rel {rel(kout_out, kout_ref):.2e}")
    assert rel(u_out, u_ref) < REL and rel(p_out, p_ref) < REL
    assert rel(kout_out, kout_ref) < REL

    # 2. the analytic gradient against central differences on the objective
    dE_a, dK_a = _grads(E0, K0, *args)

    def obj(E, K):
        return _objective(E, K, *args)

    h = 1e-5
    worst = 0.0
    for (i, j) in ((0, 0), (ns - 1, D - 1), (ns + npx - 1, 3), (7, 17)):
        Ep, Em = E0.copy(), E0.copy()
        Ep[i, j] += h
        Em[i, j] -= h
        num = (obj(Ep, K0) - obj(Em, K0)) / (2 * h)
        worst = max(worst, abs(num - dE_a[i, j]) / max(abs(num), 1e-12))
    for (i, j) in ((0, 0), (nk - 1, D - 1)):
        Kp, Km = K0.copy(), K0.copy()
        Kp[i, j] += h
        Km[i, j] -= h
        num = (obj(E0, Kp) - obj(E0, Km)) / (2 * h)
        worst = max(worst, abs(num - dK_a[i, j]) / max(abs(num), 1e-12))
    print(f"analytic gradient vs finite differences: worst rel {worst:.2e}")
    assert worst < 1e-5, worst

    # 3. the device gradient, after the global clip
    loss = model.bpr_forward()
    diff = ((u_ref[usr] * p_ref[pos]).sum(1, keepdims=True)
            - (u_ref[usr][:, None, :] * p_ref[neg].reshape(G, R, -1)).sum(2))
    loss_ref = float((np.logaddexp(0.0, -diff) * w.reshape(G, R)).sum())
    print(f"bpr loss port {loss:.6f} ref {loss_ref:.6f} "
          f"rel {abs(loss - loss_ref) / abs(loss_ref):.2e}")
    assert abs(loss - loss_ref) / abs(loss_ref) < REL

    # pick a clip that binds, so the two-pass reduction is exercised rather
    # than skipped: scale is then 0.3 by construction
    g = np.sqrt((dE_a ** 2).sum() + (dK_a ** 2).sum())
    clip = 0.3 * g
    model.bpr_grads()
    model.backward()
    model._ego()
    model.clip_grads(clip)
    scale = min(1.0, clip / g)
    dE_ref, dK_ref = dE_a * scale, dK_a * scale
    g_dev = dev.read("sr_grad", (n, D)).astype(np.float64)
    k_dev = dev.read("sr_kgrad", (nk, D)).astype(np.float64)
    print(f"gradient (clipped, scale {scale:.3f}) E rel {rel(g_dev, dE_ref):.2e} "
          f"K rel {rel(k_dev, dK_ref):.2e}")
    assert rel(g_dev, dE_ref) < REL and rel(k_dev, dK_ref) < REL

    # 4. Adam and the motif row cap
    model.adam(lr)
    model.cap_kmer(cap)
    E1 = _adam_step(E0, dE_ref, lr, 1)
    K1 = _adam_step(K0, dK_ref, lr, 1)
    norm = np.sqrt((K1 ** 2).sum(1, keepdims=True))
    limit = max(float(norm.mean()) * cap, 6.0)
    K1 = K1 * np.minimum(1.0, limit / np.maximum(norm, 1e-8))
    E_dev = dev.read("sr_emb", (n, D)).astype(np.float64)
    K_dev = dev.read("sr_kmer", (nk, D)).astype(np.float64)
    print(f"after Adam+cap: E rel {rel(E_dev, E1):.2e} K rel {rel(K_dev, K1):.2e} "
          f"(cap limit {limit:.2f})")
    assert rel(E_dev, E1) < 5e-5, rel(E_dev, E1)
    assert rel(K_dev, K1) < 5e-5, rel(K_dev, K1)

    # 5. the row cap on its own, with the mean*proportional limit binding
    #    (the run above sat on the 6.0 floor, which scales nothing)
    limit = float(np.sqrt((K_dev ** 2).sum(1)).mean()) * 0.9
    K2 = K_dev * np.minimum(1.0, limit / np.sqrt((K_dev ** 2).sum(1, keepdims=True)))
    model.cap_kmer(0.9, floor=0.0)
    K_cap = dev.read("sr_kmer", (nk, D)).astype(np.float64)
    print(f"row cap (limit {limit:.4f}): K rel {rel(K_cap, K2):.2e}")
    assert rel(K_cap, K2) < 5e-5

    # 6. the ego weights from the batch's own counts, against upstream's
    #    formula: decay/T times an edge count over the *triplet-length* arrays,
    #    which is pn_r repeats of the group arrays plus the negatives
    decay = 0.7
    model.set_ego_decay(decay)
    model._ego_coefficients()
    dev.sync()
    cu_dev = dev.read("sr_cu", (ns,)).astype(np.float64)
    cp_dev = dev.read("sr_cp", (npx,)).astype(np.float64)
    cu_exp = decay * R * np.bincount(usr, minlength=ns) / N
    cp_exp = decay * (R * np.bincount(pos, minlength=npx)
                      + np.bincount(neg, minlength=npx)) / N
    print(f"ego counts: u rel {rel(cu_dev, cu_exp):.2e} p rel {rel(cp_dev, cp_exp):.2e}")
    assert rel(cu_dev, cu_exp) < 1e-6, rel(cu_dev, cu_exp)
    assert rel(cp_dev, cp_exp) < 1e-6, rel(cp_dev, cp_exp)
    print("check_seareg full objective: ok")


if __name__ == "__main__":
    check()
    check_full()
