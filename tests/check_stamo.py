"""stamo's acceptance test: one training step against a float64 second implementation.

The reference is written from ``STAMO/models/stamo.py`` (``compute_losses`` 349,
``train_step`` 495), ``models/sc.py`` (``STAGATE``, ``GraphAttentionLayer``,
``GraphEncoder``/``GraphDecoder``, ``NBDataDecoder``, ``Discriminator``) and
``models/prob.py`` / ``num.py`` -- not from the port -- and it runs the step in
the same three phases the port exposes:

1. ``forward``: both graph-attention encoders, both negative-binomial decoders,
   the guidance graph's Bernoulli loss, the paired cosine and the spatial edge
   loss, then the modality discriminator;
2. ``dsc_step``: the adversarial loss's backward and the discriminator's
   RMSprop update;
3. ``backward``: the discriminator *re-read on its updated weights* (the
   gradient that reaches the encoders), the generator backward, and the
   RMSprop update of everything else.

What is compared, and how the bar is set.  Every quantity is compared after
dividing by the reference's own largest magnitude, and its bar is ``32x`` the
floor that the *same reference evaluated in float32* measures for that
quantity, never below ``2e-6`` -- the rule the float64-transcription checks in
this directory use.  The quantities are: every loss term ``compute_losses``
returns; the forward tensors (the batch-norm output, both latents, the sampled
embedding, the softmax over features, the attention matrix, the guidance
embedding, the paired mean and the discriminator's logits); every parameter
gradient; the discriminator's parameters after its own step; and one whole
update's *parameter deltas*.

The step holds one resident set of dropout masks and sampling noise (see
``stamo.Step``), so the reference is handed the same arrays: that is the one
place where a host draw enters, and it is input, not arithmetic.

Three things keep the transcription from being self-consistent and wrong:

* ``lgamma`` is checked against ``math.lgamma`` and ``digamma`` against
  ``psi(1) = -Euler-Mascheroni`` plus the recurrence ``psi(z+1)-psi(z) = 1/z``;
* the parameter gradients are central differences of the reference's own
  float64 objective, so the port's analytic backward is the only analytic one
  under test, and it is checked at a second step size;
* the discriminator's second pass is a *different* discriminator from the first
  (its weights moved), so reading the first one's output would be visible.
"""
import math

import numpy as np

from statools.kernels.stamo import Step

BAR_MIN = 2e-6
BAR_FACTOR = 32.0
EULER = 0.5772156649015329
EPS = 1e-7


# ------------------------------------------------------------- specials
def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def l1p(t):
    """log1p, by its series where the direct form loses everything.

    The series is carried to t**10: truncating it sooner leaves the *value*
    right to a few parts in 10**4 but its slope wrong by parts in 10**3, and
    the NB gradient is an analytic slope of this value.
    """
    small = t < 0.25
    if t.dtype == np.float32:
        ser = t * (1.0 - t * (0.5 - t * (0.33333334 - t * (0.25 - t * (
            0.2 - t * (0.16666667 - t * (0.14285715 - t * (0.125 - t * (
                0.11111111 - t * 0.1)))))))))
    else:
        ser = t * (1.0 - t * (0.5 - t * (1.0 / 3.0 - t * (0.25 - t * (
            0.2 - t * (1.0 / 6.0 - t * (1.0 / 7.0 - t * (0.125 - t * (
                1.0 / 9.0 - t * 0.1)))))))))
    return np.where(small, ser, np.log1p(np.where(small, 0.0, t)))


def logsig(x):
    """log sigmoid, stable on both tails (torch's F.logsigmoid)."""
    return -np.maximum(-x, 0.0) - l1p(np.exp(-np.abs(x)))


def sps(x):
    """softplus, stable on both tails."""
    return np.maximum(x, 0.0) + l1p(np.exp(-np.abs(x)))


_COF = [0.99999999999980993, 676.5203681218851, -1259.1392167224028,
        771.32342877765313, -176.61502916214059, 12.507343278686905,
        -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7]


def lgp(z):
    z = np.maximum(np.asarray(z), 0.5)
    x = np.full_like(z, _COF[0])
    for i in range(1, 9):
        x = x + _COF[i] / (z - 1.0 + i)
    t = z + 6.5
    return (0.5 * math.log(2.0 * math.pi) + (z - 0.5) * np.log(t) - t
            + np.log(x))


def lgf(z):
    z = np.asarray(z)
    with np.errstate(all="ignore"):
        return np.where(z >= 0.5, lgp(z),
                        np.log(math.pi / np.abs(np.sin(math.pi * z)))
                        - lgp(1.0 - z))


def psi(z):
    z = np.array(z, dtype=np.float64 if not hasattr(z, "dtype") else z.dtype)
    r = np.zeros_like(z)
    while np.any(z < 10.0):
        m = z < 10.0
        r = np.where(m, r - 1.0 / np.where(m, z, 1.0), r)
        z = np.where(m, z + 1.0, z)
    inv = 1.0 / z
    iv2 = inv * inv
    r = r + np.log(z) - 0.5 * inv
    return r - iv2 * (1.0 / 12.0 - iv2 * (1.0 / 120.0 - iv2 * (
        1.0 / 252.0 - iv2 * (1.0 / 240.0 - iv2 * (1.0 / 132.0)))))


def nb_parts(x, mu, lt):
    """torch's NegativeBinomial.log_prob with total_count=exp(lt) and
    logits=log(mu+EPS)-lt, plus its two derivatives
    (negative_binomial.py 129-149)."""
    r = np.exp(lt)
    lg = np.log(mu + EPS) - lt
    p = sig(lg)
    lp = (r * logsig(-lg) + x * logsig(lg)
          + lgf(r + x) - lgf(1.0 + x) - lgf(r))
    dl = x * (1.0 - p) - r * p
    dlt = r * (logsig(-lg) + p + psi(r + x) - psi(r)) - x * (1.0 - p)
    return lp, dl, dlt


# --------------------------------------------------------------- modules
def attn_fwd(xin, W, a1, a2, mask):
    """sc.GraphAttentionLayer.forward + propagate, with STAGATE's orientation
    alpha[i, j] = Wh1[i] + Wh2[j] and the -9e15 mask."""
    xp = xin @ W
    al = sig((xp @ a1)[:, None] + (xp @ a2)[None, :])
    masked = np.where(mask, al, al.dtype.type(-9e15))
    ex = np.exp(masked - masked.max(1, keepdims=True))
    A = ex / ex.sum(1, keepdims=True)
    return A @ xp, {"xp": xp, "al": al, "A": A, "xin": xin, "W": W,
                    "a1": a1, "a2": a2}


def bn_fwd(x):
    """Training-mode batch norm: biased variance, eps=1e-5 (torch's default).
    Returns xhat (what gamma and beta scale) and sigma."""
    mu = x.mean(0)
    sd = np.sqrt(((x - mu) ** 2).mean(0) + 1e-5)
    return (x - mu) / sd, sd


def rms_step(w, g, sq, lr, alpha, eps):
    """torch.optim.RMSprop(lr, alpha=0.99, eps=1e-8, momentum=0, centered=F)."""
    sq = alpha * sq + (1.0 - alpha) * g * g
    return w - lr * g / (np.sqrt(sq) + eps), sq


# ---------------------------------------------------------------- forward
def fwd(params, d, cfg, dt):
    """``compute_losses``' forward in dt: terms, tensors, caches.

    The guidance graph is encoded first because ``u2x[k]`` decodes through
    ``vsamp[idx_k]``; upstream computes it later but nothing in the loss
    depends on the order.
    """
    K, batch, L, V = d["K"], d["batch"], d["L"], d["V"]
    p = {k: np.asarray(v, dt) for k, v in params.items()}
    enc, terms, T = [], {}, {}
    terms["dsc_loss"] = None
    # -- g2v / v2g on the guidance graph (GraphEncoder / GraphDecoder)
    # ``d["g"]`` is the graph ``set_graph`` installs -- the whole graph, which
    # ``g2v`` reads (stamo.py:401).  ``d["gl"]`` is the minibatch's edge set,
    # which ``v2g`` scores (stamo.py:405); one set serves both when it is
    # absent, as a one-step check hands it in.
    src, dst, norm, sign, gy = d["g"]
    att = sign * norm
    ptr = np.zeros((V, L), dt)
    np.add.at(ptr, dst, p["vrepr"][src] * att[:, None].astype(dt))
    loc_v = ptr @ p["gWl"] + p["gbl"]
    pre_v = ptr @ p["gWs"] + p["gbs"]
    std_v = sps(pre_v) + dt(EPS)
    v = loc_v + std_v * d["geps"]
    if d.get("gl") is None:
        lsrc, ldst, lwt, lsgn = src, dst, gy, sign
    else:
        lsrc, ldst, lwt, lsgn = d["gl"]
    lgt = lsgn * (v[lsrc] * v[ldst]).sum(1)
    # stamo.py's graph loss is -log(sigmoid + EPS), not a logsigmoid: the
    # 1e-7 is inside the log and the two differ in the sixth digit
    nllv = -(lwt * np.log(sig(lgt) + dt(EPS))
             + (1.0 - lwt) * np.log(1.0 - sig(lgt) + dt(EPS)))
    npos = int((lwt > 0.5).sum())
    nneg = int(lwt.size - npos)
    avgc = (npos > 0) + (nneg > 0)
    gnll = ((nllv[lwt <= 0.5].sum() / dt(max(nneg, 1)))
            + (nllv[lwt > 0.5].sum() / dt(max(npos, 1)))) / dt(max(avgc, 1))
    klv = dt(0.5) * (std_v * std_v + loc_v * loc_v - 1.0 - 2.0 * np.log(std_v))
    gkl = klv.sum(1).mean() / dt(V)
    terms["g_nll"], terms["g_kl"] = gnll, gkl
    terms["g_elbo"] = gnll + dt(cfg["lam_kl"]) * gkl
    # -- x2u[k] (STAGATE) and u2x[k] (NBDataDecoder)
    xel = dt(0.0)
    usamps, locs, stds, zs = [], [], [], []
    for k in range(K):
        F, M = d["F"][k], d["M"][k]
        out0, c0 = attn_fwd(d["rep"][k], p[f"k{k}_W0"], p[f"k{k}_a10"],
                            p[f"k{k}_a20"], d["mask"][k])
        lk0 = np.where(out0 > 0, out0, dt(0.2) * out0)
        xh, sd0 = bn_fwd(lk0)
        bn0 = xh * p[f"k{k}_bng"] + p[f"k{k}_bnb"]
        h = bn0 * d["dm"][k]
        loc, cl = attn_fwd(h, p[f"k{k}_Wl"], p[f"k{k}_a1l"], p[f"k{k}_a2l"],
                           d["mask"][k])
        pre, cs = attn_fwd(h, p[f"k{k}_Ws"], p[f"k{k}_a1s"], p[f"k{k}_a2s"],
                           d["mask"][k])
        std = sps(pre) + dt(EPS)
        z = loc + std * d["eps"][k]
        usamp = z[:batch]
        lv = d["x"][k].sum(1)
        # sc.STAGATE.forward's InnerProductDecoder edge loss
        es, ed, ey = d["sp"][k]
        ep, en = int((ey > 0.5).sum()), int((ey <= 0.5).sum())
        sg = sig((z[es] * z[ed]).sum(1))
        pos = ey > 0.5
        posl = -np.log(sg[pos] + dt(EPS)).mean()
        negl = -np.log(1.0 - sg[~pos] + dt(EPS)).mean()
        dlog = np.where(
            pos, -(sg * (1.0 - sg)) / (sg + dt(EPS)) * dt(1.0 / max(ep, 1)),
            (sg * (1.0 - sg)) / (1.0 - sg + dt(EPS)) * dt(1.0 / max(en, 1)))
        dz = np.zeros((M, L), dt)
        np.add.at(dz, es, dlog[:, None] * z[ed])
        np.add.at(dz, ed, dlog[:, None] * z[es])
        terms[f"gate_rec{k}"] = posl + negl
        # u2x[k] = NBDataDecoder
        vsub = v[d["idx"][k]]
        gt = usamp @ vsub.T
        scl = sps(p[f"k{k}_scale"])
        lgm = gt * scl[None, :] + p[f"k{k}_bias"][None, :]
        ex = np.exp(lgm - lgm.max(1, keepdims=True))
        t = ex / ex.sum(1, keepdims=True)
        mu = t * lv[:, None]
        lt = p[f"k{k}_lth"][None, :]
        lp, dl, dlt = nb_parts(d["x"][k], mu, lt)
        terms[f"x{k}_nll"] = -lp.mean()
        kl = dt(0.5) * (std * std + loc * loc - 1.0 - 2.0 * np.log(std))
        terms[f"x{k}_kl"] = kl.sum(1).mean() / dt(F)
        terms[f"x{k}_elbo"] = (terms[f"x{k}_nll"]
                               + dt(cfg["lam_kl"]) * terms[f"x{k}_kl"])
        xel = xel + dt(cfg["mw"][k]) * terms[f"x{k}_elbo"]
        enc.append({"h": h, "bn0": bn0, "xh": xh, "sd0": sd0, "c0": c0,
                    "lk0": lk0, "gam": p[f"k{k}_bng"], "cl": cl, "cs": cs,
                    "loc": loc, "pre": pre, "std": std, "z": z,
                    "usamp": usamp, "lv": lv, "dz": dz, "gt": gt, "scl": scl,
                    "t": t, "mu": mu, "lt": lt, "lp": lp, "dl": dl, "dlt": dlt,
                    "vsub": vsub})
        usamps.append(usamp)
        locs.append(loc)
        stds.append(std)
        zs.append(z)
    terms["vae_recon"] = dt(cfg["lam_data"]) * xel
    # -- the paired mean and the cosine term
    den = d["pmsk"].sum(1)
    mean = np.zeros((batch, L), dt)
    for k in range(K):
        mean = mean + (d["pmsk"][:, k] / np.maximum(den, 1.0))[:, None] * usamps[k]
    cos, cosc = dt(0.0), []
    for k in range(K):
        sel = np.flatnonzero(d["pmsk"][:, k] > 0)
        if sel.size == 0:
            cosc.append(None)
            continue
        X, Y = usamps[k][sel], mean[sel]
        nx = np.maximum(np.sqrt((X * X).sum(1)), dt(1e-8))
        ny = np.maximum(np.sqrt((Y * Y).sum(1)), dt(1e-8))
        cs = (X * Y).sum(1) / (nx * ny)
        cos = cos + (1.0 - cs).mean()
        cosc.append({"sel": sel, "X": X, "Y": Y, "nx": nx, "ny": ny, "cs": cs,
                     "n": dt(sel.size)})
    terms["cos_loss"] = cos
    terms["gate_rec_loss"] = sum(terms[f"gate_rec{k}"] for k in range(K))
    terms["vae_loss"] = (terms["vae_recon"]
                         + dt(cfg["lam_graph"] * K) * terms["g_elbo"]
                         + dt(cfg["lam_cos"]) * cos
                         + dt(cfg["lam_gate"]) * terms["gate_rec_loss"])
    for k in range(K):
        T[f"h{k}"] = enc[k]["h"]
        T[f"loc{k}"] = locs[k]
        T[f"std{k}"] = stds[k]
        T[f"z{k}"] = zs[k]
        T[f"usamp{k}"] = usamps[k]
        T[f"mu{k}"] = enc[k]["t"].T   # the device holds (F, batch)
        # the device keeps the attention only on the subgraph's edges, in the
        # destination-sorted order core.Graph builds (dst = row, src = column)
        ii, jj = np.nonzero(d["mask"][k])
        pd = np.argsort(ii, kind="stable")
        T[f"att{k}"] = enc[k]["cl"]["A"][ii[pd], jj[pd]]
    T["v"], T["v_loc"], T["v_std"] = v, loc_v, std_v
    T["cos_mean"] = mean
    return terms, T, {"enc": enc, "ptr": ptr, "loc_v": loc_v, "std_v": std_v,
                      "pre_v": pre_v, "v": v, "cos": cosc, "usamps": usamps,
                      "lgt": lgt, "npos": npos, "nneg": nneg, "avgc": avgc}


def du_fwd(ucat, p, d, dt):
    pre0 = ucat @ p["dW0"] + p["db0"]
    h0 = np.where(pre0 > 0, pre0, dt(0.2) * pre0)
    d0 = h0 * d["dum"][0]
    pre1 = d0 @ p["dW1"] + p["db1"]
    h1 = np.where(pre1 > 0, pre1, dt(0.2) * pre1)
    d1 = h1 * d["dum"][1]
    logits = d1 @ p["dW2"] + p["db2"]
    ex = np.exp(logits - logits.max(1, keepdims=True))
    prob = ex / ex.sum(1, keepdims=True)
    n = logits.shape[0]
    loss = -np.log(prob[np.arange(n), d["duy"]] + dt(1e-30)).mean()
    return loss, {"ucat": ucat, "pre0": pre0, "d0": d0, "pre1": pre1, "d1": d1,
                  "prob": prob, "n": n, "logits": logits}


def num_grad(f, p, names, dt, h):
    """Central differences of ``f(p)`` in each named parameter, in place.

    The step's parameter gradients are the one place where an analytic
    transcription of the upstream backward is easy to get subtly wrong -- a
    missing softplus derivative, a term lost between the two decoders -- and
    two such errors survived a hand check here.  Differentiating the
    reference's own float64 objective instead leaves the port's backward as
    the only analytic implementation under test.
    """
    g = {}
    for name in names:
        a = np.asarray(p[name], dt)
        out = np.empty(a.size, dt)
        for i in range(a.size):
            keep = a.reshape(-1)[i]
            a.reshape(-1)[i] = keep + h
            up = f(p)
            a.reshape(-1)[i] = keep - h
            dn = f(p)
            a.reshape(-1)[i] = keep
            out[i] = (up - dn) / (2.0 * h)
        g[name] = out.reshape(a.shape)
    return g


def run(params0, d, cfg, dt=np.float64, h=None):
    """One ``train_step`` in dt, phase for phase.

    ``h`` is the central difference's step.  A float64 evaluation resolves
    1e-6; in float32 the loss' own rounding swamps a difference that small, so
    the step there is 1e-2 -- measured as the one that leaves the smallest
    spread against the float64 gradients, which is what this floor is for.

    The port's step is differentiable except at the optimizer: the
    discriminator's update is an optimiser step of a separate module, so the
    generator's objective sees the *updated* discriminator as a constant, and
    that is how the reference evaluates it.
    """
    p = {k: np.array(v, dt) for k, v in params0.items()}
    sq = {k: np.zeros_like(v) for k, v in p.items()}
    before = {k: v.copy() for k, v in p.items()}
    K, batch = d["K"], d["batch"]
    if h is None:
        h = 1e-6 if dt is np.float64 else 1e-2
    du_names = ("dW0", "db0", "dW1", "db1", "dW2", "db2")
    terms, T, c = fwd(p, d, cfg, dt)

    def ucat_of(cc):
        """The discriminator's input: each modality's first ``batch`` rows."""
        u = np.concatenate([cc["enc"][k]["loc"][:batch] for k in range(K)], 0)
        if cfg["anneal"] and d["noise"] is not None:
            u = u + dt(cfg["anneal"] * 1.5) * d["noise"]
        return u

    # ---- 1. the discriminator's own step
    ucat = ucat_of(c)
    dsc1, duc = du_fwd(ucat, p, d, dt)
    T["du_logits"] = duc["logits"]
    terms["dsc_loss"] = dsc1
    # `compute_losses(..., dsc_only=True)` returns `lam_align * dsc_loss`
    # (stamo.py:375-376) and `train_step` backwards that (:506-508), so the
    # discriminator's step is on the scaled loss; the reported `dsc_loss`
    # above stays unscaled, as `compute_losses` returns it (:473).
    gdu = num_grad(lambda q: dt(cfg["lam_align"]) * du_fwd(ucat, q, d, dt)[0],
                   p, du_names, dt, h)
    for name in du_names:
        p[name], sq[name] = rms_step(p[name], gdu[name], sq[name], dt(cfg["lr"]),
                                     dt(cfg["alpha"]), dt(cfg["eps"]))
    du_after = {k: p[k].copy() for k in du_names}
    # ---- 2. the discriminator it now faces, and the generator's objective
    dsc2 = du_fwd(ucat, du_after, d, dt)[0]

    def gen(q):
        tt, _, cc = fwd(q, d, cfg, dt)
        return (tt["vae_loss"]
                - dt(cfg["lam_align"]) * du_fwd(ucat_of(cc), du_after, d,
                                                dt)[0])

    names = [k for k in p if k not in du_names]
    g = num_grad(gen, p, names, dt, h)
    # ---- 3. one RMSprop step for everything but the discriminator
    for name in names:
        p[name], sq[name] = rms_step(p[name], g[name], sq[name], dt(cfg["lr"]),
                                     dt(cfg["alpha"]), dt(cfg["eps"]))
    return {"terms": terms, "tensors": T, "grads": g, "du_grads": gdu,
            "du_params": du_after, "params": p,
            "deltas": {k: p[k] - before[k] for k in p}, "dsc2": dsc2,
            "ucat": ucat, "gen": gen}


# ------------------------------------------------------------------ data
def make_case(seed=7, partial=True, anneal=0.0):
    rng = np.random.RandomState(seed)
    K, batch, M, F, R, H, L, hd, V, E = 2, 5, [8, 7], [5, 4], [3, 2], 4, 3, 5, 6, 9
    x = [rng.randint(0, 5, (batch, F[k])).astype(np.float32) for k in range(K)]
    rep = [rng.randn(M[k], R[k]).astype(np.float32) for k in range(K)]
    mask = []
    for k in range(K):
        a = np.zeros((M[k], M[k]), bool)
        np.fill_diagonal(a, True)
        for i in range(M[k]):
            a[i, (i + 1) % M[k]] = True
            if k == 0:            # modality 1 stays directed: a symmetric
                a[(i + 1) % M[k], i] = True   # adjacency cannot tell the
        mask.append(a)            # attention's two axes apart
    # the spatial edge loss' pairs: the upper triangle of nonzero(adj) as
    # positives, and PyG negative_sampling's rule as negatives (as many as
    # positives, no self-loop, no existing undirected edge)
    sp = []
    for k in range(K):
        i, j = np.nonzero(mask[k])
        keep = i <= j
        pi, pj = i[keep], j[keep]
        known = {(int(a), int(b)) for a, b in zip(pi, pj)}
        known |= {(b, a) for a, b in known}
        ni, nj = [], []
        while len(ni) < pi.size:
            a, b = rng.randint(0, M[k], 2)
            if a == b or (int(a), int(b)) in known:
                continue
            ni.append(a)
            nj.append(b)
        sp.append((np.concatenate([pi, ni]), np.concatenate([pj, nj]),
                   np.concatenate([np.ones(pi.size), np.zeros(len(ni))
                                   ]).astype(np.float32)))
    src = rng.randint(0, V, E)
    dst = rng.randint(0, V, E)
    keep = src != dst
    src, dst = src[keep], dst[keep]
    idx = [rng.permutation(V)[:F[k]].astype(np.uint32) for k in range(K)]
    pmsk = np.ones((batch, K), np.float32)
    if partial:
        pmsk[0, 1] = 0.0
    d = {"K": K, "batch": batch, "M": M, "F": F, "R": R, "H": H, "L": L,
         "hd": hd, "V": V, "x": x, "rep": rep, "mask": mask, "idx": idx,
         "pmsk": pmsk,
         "eps": [rng.randn(M[k], L).astype(np.float32) for k in range(K)],
         "dm": [(rng.rand(M[k], H) < 0.8).astype(np.float32) / 0.8
                for k in range(K)],
         "geps": rng.randn(V, L).astype(np.float32),
         "dum": [(rng.rand(2 * batch, hd) < 0.8).astype(np.float32) / 0.8
                 for _ in range(2)],
         "noise": (rng.randn(2 * batch, L).astype(np.float32) if anneal else None),
         "sp": sp,
         "duy": np.concatenate([np.full(batch, k) for k in range(K)]),
         "g": (src, dst, rng.rand(src.size).astype(np.float32),
               rng.choice([-1.0, 1.0], src.size).astype(np.float32),
               (rng.rand(src.size) < 0.5).astype(np.float32))}
    return d


def init_params(d, seed=11):
    rng = np.random.RandomState(seed)
    H, L, hd, K, V = d["H"], d["L"], d["hd"], d["K"], d["V"]
    p = {}
    for k in range(K):
        R, F = d["R"][k], d["F"][k]
        for nm, shp, sc in (("W0", (R, H), .5), ("a10", (H,), .5),
                            ("a20", (H,), .5), ("Wl", (H, L), .5),
                            ("a1l", (L,), .5), ("a2l", (L,), .5),
                            ("Ws", (H, L), .5), ("a1s", (L,), .5),
                            ("a2s", (L,), .5), ("scale", (F,), .5),
                            ("bias", (F,), .5), ("lth", (F,), .7),
                            ("bng", (H,), .1), ("bnb", (H,), .1)):
            v = rng.randn(*shp) * sc
            p[f"k{k}_{nm}"] = (v + (1.0 if nm == "bng" else 0.0)).astype(np.float32)
    p["vrepr"] = (rng.randn(V, L) * .5).astype(np.float32)
    p["gWl"] = (rng.randn(L, L) * .5).astype(np.float32)
    p["gbl"] = (rng.randn(L) * .3).astype(np.float32)
    p["gWs"] = (rng.randn(L, L) * .5).astype(np.float32)
    p["gbs"] = (rng.randn(L) * .3).astype(np.float32)
    p["dW0"] = (rng.randn(L, hd) * .5).astype(np.float32)
    p["db0"] = (rng.randn(hd) * .2).astype(np.float32)
    p["dW1"] = (rng.randn(hd, hd) * .3).astype(np.float32)
    p["db1"] = (rng.randn(hd) * .2).astype(np.float32)
    p["dW2"] = (rng.randn(hd, K) * .3).astype(np.float32)
    p["db2"] = (rng.randn(K) * .2).astype(np.float32)
    return p


CFG = {"lam_data": 1.0, "lam_kl": 1.0, "lam_graph": 0.02, "lam_align": 0.05,
       "lam_cos": 0.02, "lam_gate": 0.001, "lr": 2e-3, "alpha": 0.99,
       "eps": 1e-8, "mw": [1.0, 1.0], "anneal": 0.0}


# ------------------------------------------------------------------ device
def drive(d, params, cfg):
    """Run the three phases on the device and collect what is compared."""
    st = Step(d["x"], d["rep"], d["mask"], d["pmsk"], d["g"], d["idx"],
              H=d["H"], L=d["L"], hd=d["hd"], seed=3, anneal=cfg["anneal"],
              noise=d["noise"], sp_edges=d["sp"], init=params)
    # the port's resident draws are the ones this check's reference reads
    writes = [("du_dm0", d["dum"][0]), ("du_dm1", d["dum"][1]),
              ("gd_eps", d["geps"])]
    for k in range(d["K"]):
        writes += [(f"k{k}_eps", d["eps"][k]), (f"k{k}_dm", d["dm"][k])]
    for nm, arr in writes:
        st.dev.queue.write_buffer(st.named[nm], 0,
                                  np.ascontiguousarray(arr).tobytes())
    st.inp[:] = [{"eps": d["eps"][k], "dm": d["dm"][k]} for k in range(d["K"])]
    st.du_mask = d["dum"]
    st.ginp = {"eps": d["geps"]}
    before = st.params()
    st.forward()
    t1, fw = st.terms(), st.forward_tensors()
    st.dsc_step()
    dug = st.grads()
    du_after = {k: st.params()[k] for k in st.du_names}
    st.backward()
    g, after = st.grads(), st.params()
    dsc2 = st.terms()["dsc_loss"]
    got = {}
    for k, v in t1.items():
        got["term." + k] = np.asarray(v, np.float64)
    for k, v in fw.items():
        got["fwd." + k] = np.asarray(v, np.float64)
    for k in st.vae_names:
        got["grad." + k] = np.asarray(g[k], np.float64)
    for k in st.du_names:
        got["dugrad." + k] = np.asarray(dug[k], np.float64)
        got["duparam." + k] = np.asarray(du_after[k], np.float64)
    for k in st.p:
        got["delta." + k] = np.asarray(after[k] - before[k], np.float64)
    got["term.dsc2"] = np.asarray(dsc2, np.float64)
    return got


def collect(out):
    q = {}
    for k, v in out["terms"].items():
        if v is not None:
            q["term." + k] = np.asarray(v, np.float64)
    for k, v in out["tensors"].items():
        q["fwd." + k] = np.asarray(v, np.float64)
    for k, v in out["grads"].items():
        q["grad." + k] = np.asarray(v, np.float64)
    for k, v in out["du_grads"].items():
        if k != "ucat":
            q["dugrad." + k] = np.asarray(v, np.float64)
    for k, v in out["du_params"].items():
        q["duparam." + k] = np.asarray(v, np.float64)
    for k, v in out["deltas"].items():
        q["delta." + k] = np.asarray(v, np.float64)
    q["term.dsc2"] = np.asarray(out["dsc2"], np.float64)
    return q


def compare(got, want64, want32, label):
    print(f"\n{label}")
    worst, bad = 0.0, []
    for name in want64:
        w = np.asarray(want64[name], np.float64)
        if name not in got:
            bad.append((name, "missing"))
            continue
        g = np.asarray(got[name], np.float64)
        a = np.asarray(want32[name], np.float64)
        scale = max(float(np.abs(w).max()), 1e-30)
        floor = float(np.abs(a - w).max()) / scale
        bar = max(BAR_MIN, BAR_FACTOR * floor)
        rel = float(np.abs(g - w).max()) / scale
        r = rel / bar
        worst = max(worst, r)
        if not np.isfinite(rel) or rel > bar:
            bad.append((name, rel, floor, bar))
        elif r > 0.25:
            print(f"  {name:<18} {rel:9.2e}  floor {floor:8.1e}  "
                  f"bar {bar:8.1e}  {r:6.2f}x")
    for row in bad:
        print(f"  FAIL {row}")
    print(f"  {len(want64)} quantities, {len(bad)} over the bar, "
          f"worst {worst:.2f}x")
    return worst


def fd_witness(d, params, cfg):
    """The gradients at a second step size.

    ``run`` differentiates the objective centrally at 1e-6; 3e-6 must agree.
    A kink in the objective (a branch that flips, a mask that moves) gives the
    same wrong value at both only by coincidence, and a step too small shows
    up as cancellation noise.
    """
    p = {k: np.asarray(v, np.float64) for k, v in params.items()}
    out = run(p, d, cfg)
    names = ["k0_W0", "k0_Ws", "k0_scale", "k1_a1l", "k1_lth", "vrepr",
             "gWl", "gWs", "k0_bng"]
    got = num_grad(out["gen"], p, names, np.float64, 3e-6)
    worst = 0.0
    print("\nthe reference's gradients at 1e-6 against 3e-6:")
    for name in names:
        a1, a3 = np.asarray(out["grads"][name]), np.asarray(got[name])
        err = float(np.abs(a1 - a3).max()) / max(float(np.abs(a3).max()), 1e-30)
        worst = max(worst, err)
        print(f"  {name:<9} max {np.abs(a3).max(): .6e}  {err:8.2e}")
    return worst


def check_mean_encoder():
    """Match the old full forward on two modalities with different shapes."""
    from statools.kernels.stamo._step import MeanEncoder

    d = make_case()
    params = init_params(d)
    st = Step(d["x"], d["rep"], d["mask"], d["pmsk"], d["g"], d["idx"],
              H=d["H"], L=d["L"], hd=d["hd"], dropout=0.0, init=params)
    st.forward()
    encoder = MeanEncoder(st.dev)
    bindings = st.dev.names.copy()
    for k in range(d["K"]):
        expected = st.dev.read(f"k{k}_loc", (d["M"][k], d["L"]))
        actual = encoder.read(k, d["rep"][k], d["mask"][k], params)
        np.testing.assert_array_equal(actual, expected)
        assert st.dev.names == bindings
    print("mean encoder matches full forward and restores device bindings")


def main():
    check_mean_encoder()
    print("not covered here: anchor_pairs (stage-2 FGW pairing -- the solver "
          "is gw.SemirelaxedFGW's, checked by check_gw), u2c/sup_loss (not "
          "ported; u2c is None in the tutorial), normalize_u, the commented-out "
          "joint/real cross terms, and BatchNorm's running statistics.")
    xs = np.array([0.5, 1.0, 2.3, 7.5, 30.0])
    err = np.abs(lgf(xs) - np.array([math.lgamma(x) for x in xs])).max()
    print(f"reference lgamma against math.lgamma: {err:.2e}")
    assert err < 1e-12, "the reference's lgamma is not libm's"
    z = np.array([0.3, 1.0, 2.7, 11.0, 40.0])
    rec = np.abs(psi(z + 1.0) - psi(z) - 1.0 / z).max()
    one = abs(float(psi(np.array([1.0]))[0]) + EULER)
    print(f"reference digamma: psi(1)+gamma {one:.2e}, recurrence {rec:.2e}")
    assert one < 1e-12 and rec < 1e-12, "the reference's digamma is wrong"

    worst = 0.0
    for ci, (partial, anneal) in enumerate(((False, 0.0), (True, 0.7))):
        d = make_case(seed=7 + ci, partial=partial, anneal=anneal)
        params = init_params(d, seed=11 + ci)
        cfg = dict(CFG)
        cfg["anneal"] = anneal
        print(f"\ncase {ci}: paired mask {'partial' if partial else 'full'}, "
              f"burn-in anneal {anneal}")
        out64 = run(params, d, cfg, np.float64)
        out32 = run(params, d, cfg, np.float32)
        got = drive(d, params, cfg)
        worst = max(worst, compare(got, collect(out64), collect(out32),
                                   f"case {ci}"))
        if ci == 0:
            fd = fd_witness(d, params, cfg)
            ok = fd < 2e-6
            print(f"  worst second-step mismatch {fd:.2e} "
                  f"{'ok' if ok else 'FAIL'}")
            worst = max(worst, fd / 2e-6)
        # witness: the second pass is a different discriminator
        a, b = float(out64["terms"]["dsc_loss"]), float(out64["dsc2"])
        gap = abs(b - a) / max(abs(a), 1e-30)
        print(f"  witness: the discriminator's own step moved its loss by "
              f"{gap:.3f} relative  {'ok' if gap > 1e-3 else 'BLIND'}")
        worst = max(worst, 1e-3 / max(gap, 1e-30))
    print(f"\nworst deviation is {worst:.2f}x its bar")
    return worst


if __name__ == "__main__":
    w = main()
    print(f"\nWORST OVERALL {w:.2f}x its bar  {'PASS' if w <= 1.0 else 'FAIL'}")
    raise SystemExit(0 if w <= 1.0 else 1)
