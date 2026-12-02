"""stamapper's acceptance test: one forward and one backward of the supervised
head on a fixed embedding, against a float64 numpy reference written from the
vendored formulae.

Two layers of check:

* the head of ``CGGCNet`` (``model/cggc.py:341`` ``_make_out_gat`` ->
  ``BaseMixConvLayer`` with one GAT relation) applied to a given
  ``h_gene``/``h_cell``, then LayerNorm, ``out_bias`` and
  ``LabelSmoothingCrossEntropy``.  It exercises, in one pass: the
  per-(spot, head) edge softmax, the head mean, LayerNorm with affine
  parameters, the two-normaliser smoothed weighted CE, and every one of their
  backwards;
* the whole ``CGGC`` step -- ``embed_layer`` -> ``HiddenRRGCN``'s shared
  two-application block -> the head -> the head's backward -> two more
  backwards -> one Adam step per module.  The reference is written from
  base_layers.py:413-591/760-915, hidden.py:191-265 and utils/train.py:312-313
  and reuses the head's reference rather than re-deriving it.  The parameter
  comparison is on the *deltas* one Adam step produces, because a delta is
  what the optimiser is responsible for; the intermediate tensors and the
  gradients are compared where they are produced.

Still not covered: the graph builder's edge set, the minibatch sampler,
dropout (0.2 on the embed layer's output and 0.6 in the head's attention --
the hidden block's dropout is disabled upstream too, `hidden.py:191-198`;
the reference is the zero-dropout model), and the training schedule.

Witnesses:

* the *same* reference evaluated in float32 sets the floor each bar is
  measured from (32x it, never below 2e-6), fixed before the GPU result is
  read -- the port's arithmetic is float32 and the difference between two
  float32 evaluations of one formula is the only honest floor here;
* central differences of the reference loss in float64 along two parameter
  entries, as a witness that is not another evaluation of the same
  derivation;
* every strided kernel this module adds is watched: ``STRIDE_SLOT`` is
  asserted non-zero on every dispatch, because a zero grid stride leaves the
  index where it is and the queue stops with no error.
"""
import sys
import time

import numpy as np

from statools.kernels.core import Device
from statools.kernels.stamapper import CGGC, GATHead, STRIDE_SLOT


# ----------------------------------------------------------------- reference
def ref_forward(par, dat, dt=np.float64):
    """Forward from base_layers.py:538-607 and cggc.py:341-377, literal.

    ``par['WS']``/``par['WD']`` are torch's ``fc_*.weight`` layout (C*heads, H).
    """
    hg = np.asarray(dat["hg"], dt)
    hc = np.asarray(dat["hc"], dt)
    src, dst = dat["src"], dat["dst"]
    WS = np.asarray(par["WS"], dt)
    WD = np.asarray(par["WD"], dt)
    AL = np.asarray(par["AL"], dt)
    AR = np.asarray(par["AR"], dt)
    GAM = np.asarray(par["GAM"], dt)
    BET = np.asarray(par["BET"], dt)
    BS = np.asarray(par["BS"], dt)
    ng, H = hg.shape
    nc = hc.shape[0]
    NH, C = AL.shape
    HC = NH * C
    Fg = (hg @ WS.T).reshape(ng, NH, C)
    Fc = (hc @ WD.T).reshape(nc, NH, C)
    el = np.einsum("nhc,hc->nh", Fg, AL)
    er = np.einsum("nhc,hc->nh", Fc, AR)
    u = el[src] + er[dst]
    s = np.where(u > 0.0, u, dt(0.2) * u)
    mx = np.full((nc, NH), -np.inf, dt)
    np.maximum.at(mx, dst, s)
    ex = np.exp(s - mx[dst])
    den = np.zeros((nc, NH), dt)
    np.add.at(den, dst, ex)
    att = ex / den[dst]
    o = np.zeros((nc, C), dt)
    # sum over heads first: o[dst] is (E, C) here, not (E, heads, C)
    np.add.at(o, dst, (att[:, :, None] * Fg[src]).sum(1))
    o = o / dt(NH)
    mu = o.mean(1, keepdims=True)
    var = ((o - mu) ** 2).mean(1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + dt(1e-5))
    xh = (o - mu) * rstd
    z = xh * GAM + BET
    y = z + BS
    eps = dt(dat["eps"])
    w = np.asarray(dat["w"], dt)
    ylab = dat["y"]
    Wy = w[ylab]
    # the batch: every row unless a minibatch mask narrows the loss
    keep = np.asarray(dat.get("mask", np.ones(nc, bool)), bool)
    nrm = dt(max(int(keep.sum()), 1))
    Wsum = Wy[keep].sum()
    m = y.max(1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(y - m).sum(1))
    q = np.exp(y - lse[:, None])
    rows = np.arange(nc)
    loss = (eps / dt(C) * ((C * lse - y.sum(1))[keep]).sum() / nrm
            + (1.0 - eps) * (Wy * (lse - y[rows, ylab]))[keep].sum() / Wsum)
    return {"FG": Fg.reshape(ng, HC), "FC": Fc.reshape(nc, HC),
            "EL": el, "ER": er, "S": s, "EX": ex, "DEN": den, "AT": att,
            "O": o, "XH": xh, "Z": z, "Y": y, "Q": q, "LSE": lse,
            "loss": loss}


def ref_backward(par, dat, fw, dt=np.float64):
    """Backward written from the same formulae, not from the forward's autograd."""
    src, dst = dat["src"], dat["dst"]
    WS = np.asarray(par["WS"], dt)
    WD = np.asarray(par["WD"], dt)
    AL = np.asarray(par["AL"], dt)
    AR = np.asarray(par["AR"], dt)
    GAM = np.asarray(par["GAM"], dt)
    hg = np.asarray(dat["hg"], dt)
    hc = np.asarray(dat["hc"], dt)
    ng, H = hg.shape
    nc = hc.shape[0]
    NH, C = AL.shape
    HC = NH * C
    eps = dt(dat["eps"])
    w = np.asarray(dat["w"], dt)
    ylab = dat["y"]
    Wy = w[ylab]
    keep = np.asarray(dat.get("mask", np.ones(nc, bool)), bool)
    nrm = dt(max(int(keep.sum()), 1))
    Wsum = Wy[keep].sum()
    q = fw["Q"]
    dlog = keep[:, None] * (eps / nrm * (q - dt(1.0) / dt(C))
                            + (1.0 - eps) * Wy[:, None] / Wsum
                            * (q - np.eye(C, dtype=dt)[ylab]))
    db = dlog.sum(0)
    xh = fw["XH"]
    rstd = 1.0 / np.sqrt(((fw["O"] - fw["O"].mean(1, keepdims=True)) ** 2)
                         .mean(1, keepdims=True) + dt(1e-5))
    dxhat = dlog * GAM
    s1 = dxhat.mean(1, keepdims=True)
    s2 = (dxhat * xh).mean(1, keepdims=True)
    do = rstd * (dxhat - s1 - xh * s2)
    dGAM = (dlog * xh).sum(0)
    dBET = dlog.sum(0)
    Fg = fw["FG"].reshape(ng, NH, C)
    Fc = fw["FC"].reshape(nc, NH, C)
    att, den, ex = fw["AT"], fw["DEN"], fw["EX"]
    datt = (1.0 / dt(NH)) * np.einsum("ec,ehc->eh", do[dst], Fg[src])
    dFg = np.zeros((ng, NH, C), dt)
    np.add.at(dFg, src, (1.0 / dt(NH)) * att[:, :, None] * do[dst][:, None, :])
    # att = ex/den, so d att_e'/d ex_e = (delta - att_e')/den and
    # dL/dex_e = (datt_e - sum_e' datt_e' att_e')/den: the product is inside
    # the destination's reduction, not att_e times sum(datt)
    sd = np.zeros((nc, NH), dt)
    np.add.at(sd, dst, datt * att)
    # the signal is leaky_relu(score)'s sign; recover it from s (leaky keeps
    # the sign, so sign(s) == sign(u))
    dact = np.where(fw["S"] > 0.0, dt(1.0), dt(0.2))
    du = (datt - sd[dst]) / den[dst] * ex * dact
    del_g = np.zeros((ng, NH), dt)
    np.add.at(del_g, src, du)
    del_c = np.zeros((nc, NH), dt)
    np.add.at(del_c, dst, du)
    dFg = dFg + del_g[:, :, None] * AL[None]
    dAL = np.einsum("nhc,nh->hc", Fg, del_g)
    dFc = del_c[:, :, None] * AR[None]
    dAR = np.einsum("nhc,nh->hc", Fc, del_c)
    dFg2 = dFg.reshape(ng, HC)
    dFc2 = dFc.reshape(nc, HC)
    return {"DLOG": dlog, "DO": do, "DATT": datt, "DU": du,
            "DELG": del_g, "DELD": del_c,
            "WS": dFg2.T @ hg, "WD": dFc2.T @ hc,
            "AL": dAL, "AR": dAR,
            "GAM": dGAM, "BET": dBET, "BS": db,
            "hg": dFg2 @ WS, "hc": dFc2 @ WD}


# ------------------------------------------------------------------- measures
def relerr(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    s = np.linalg.norm(b)
    return np.linalg.norm(a - b) / s if s > 0 else np.linalg.norm(a - b)


def bar_for(floor):
    return max(32.0 * floor, 2e-6)


class Rows:
    def __init__(self):
        self.worst = 0.0

    @staticmethod
    def _finite(*vals):
        return all(np.isfinite(np.asarray(v)).all() for v in vals)

    def record(self, d, floor, bar, *vals):
        """Fold one ratio into ``worst`` and report whether the row held.

        Any non-finite operand -- the measured error, the floor it is measured
        against, the bar, or the arrays they came from -- is a failure by
        itself.  ``max`` silently keeps the finite side of a NaN (every
        comparison with NaN is false), so a NaN row would print FAIL, leave
        ``worst`` finite and let the whole check exit 0.  Infinity is recorded
        instead, so the run's verdict turns to FAIL through the same
        comparison every other row uses.
        """
        if not self._finite(d, floor, bar, *vals):
            self.worst = np.inf
            return False
        self.worst = max(self.worst, d / bar)
        return d < bar

    def add(self, label, got, want, floor_ref):
        d = relerr(got, want)
        floor = relerr(floor_ref, want)
        bar = bar_for(floor)
        ok = self.record(d, floor, bar, got, want, floor_ref)
        print(f"  {label:<26} {d:9.2e}  floor {floor:8.1e}  bar {bar:8.1e}  "
              f"{'ok' if ok else 'FAIL'}", flush=True)
        return d


class StrideSpy:
    def __init__(self, dev):
        self.dev, self.real, self.seen = dev, dev.dispatch, {}

    def __call__(self, cp, name, bufs, uni, groups, scope=None):
        slot = STRIDE_SLOT.get(name)
        if slot is not None:
            a = np.zeros(8, np.uint32)
            v = np.asarray(uni, np.uint32)
            a[:v.size] = v
            assert a[slot] != 0, f"{name}: zero grid stride in p[{slot}]"
            self.seen[name] = self.seen.get(name, 0) + 1
        self.real(cp, name, bufs, uni, groups, scope=scope)


def make_case(seed=1, n_cell=48, n_gene=40, per=10, H=64, C=8):
    """A graph with a fixed number of expressed genes per spot."""
    rng = np.random.RandomState(seed)
    hg = rng.normal(0.0, 1.0, (n_gene, H)).astype(np.float32)
    hc = rng.normal(0.0, 1.0, (n_cell, H)).astype(np.float32)
    src = np.concatenate([rng.choice(n_gene, per, replace=False)
                          for _ in range(n_cell)]).astype(np.int64)
    dst = np.repeat(np.arange(n_cell), per).astype(np.int64)
    y = rng.randint(0, C, n_cell)
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    w = 1.0 / np.sqrt(cnt)                    # make_class_weights(..., foo=sqrt)
    w = w / w.sum()
    return {"hg": hg, "hc": hc, "src": src, "dst": dst, "y": y,
            "w": w.astype(np.float32), "eps": 0.1}


def make_uneven(seed=2, n_cell=64, n_gene=50, H=48, C=6):
    """Variable in-degree per spot: the real graph's ranges are ragged, and a
    constant degree cannot tell a right range from a fixed-width walk."""
    rng = np.random.RandomState(seed)
    hg = rng.normal(0.0, 1.0, (n_gene, H)).astype(np.float32)
    hc = rng.normal(0.0, 1.0, (n_cell, H)).astype(np.float32)
    deg = rng.randint(3, 14, n_cell)
    src = np.concatenate([rng.choice(n_gene, d, replace=False)
                          for d in deg]).astype(np.int64)
    dst = np.repeat(np.arange(n_cell), deg).astype(np.int64)
    y = rng.randint(0, C, n_cell)
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    w = 1.0 / np.sqrt(cnt)
    w = w / w.sum()
    return {"hg": hg, "hc": hc, "src": src, "dst": dst, "y": y,
            "w": w.astype(np.float32), "eps": 0.1}


def head_case(rows, dev, case, seed=3, force_splits=None):
    nc, ng = case["hc"].shape[0], case["hg"].shape[0]
    H, C = case["hg"].shape[1], case["w"].size
    e = case["src"].size
    print(f"\nhead: n_cell={nc} n_gene={ng} H={H} heads=12 C={C}, E={e} "
          f"({e / nc:.1f} genes/spot)"
          + (f", splits={force_splits}" if force_splits else ""))
    head = GATHead(dev, nc, ng, H, 12, C,
                   case["src"], case["dst"], seed=seed, eps=0.1)
    head.force_splits = force_splits
    head.set_inputs(case["hg"], case["hc"], case["y"], case["w"])
    head.run()
    got_t = head.tensors()
    got_g = head.grads()
    got_loss = head.loss()

    par = head.params()
    dat = dict(case)
    want = ref_forward(par, dat)
    f32 = ref_forward(par, dat, np.float32)
    want_g = ref_backward(par, dat, want)
    f32_g = ref_backward(par, dat, ref_forward(par, dat, np.float32),
                         np.float32)

    # the initial parameters are the vendored ones
    assert np.allclose(par["GAM"], 1.0) and np.allclose(par["BET"], 0.0)
    assert np.allclose(par["BS"], 0.0)
    assert par["WS"].shape == (12 * C, H), par["WS"].shape
    assert par["AL"].shape == (12, C), par["AL"].shape

    print(" forward")
    for k in ("FG", "FC", "EL", "ER", "S", "EX", "AT", "O", "Z", "Y"):
        rows.add(k, got_t[k], want[k], f32[k])
    rows.add("loss", got_loss, float(want["loss"]), float(f32["loss"]))
    print(" backward")
    for k in ("DLOG", "DO", "DATT", "DU", "DELG", "DELD"):
        rows.add("d " + k, got_t[k], want_g[k], f32_g[k])
    for k in ("WS", "WD", "AL", "AR", "GAM", "BET", "BS", "hg", "hc"):
        rows.add("d " + k, got_g[k], want_g[k], f32_g[k])

    # the graph softmax normalises per (spot, head): the in-edge attention of
    # each spot sums to one in every head.  The class softmax is the loss's.
    per = np.zeros_like(want["DEN"])
    np.add.at(per, dat["dst"], want["AT"])
    print(f"  attention sums to 1 per (spot,head): max err "
          f"{np.abs(per - 1.0).max():.2e}"
          f"   class softmax rows sum(q) - 1 = "
          f"{np.abs(want['Q'].sum(1) - 1).max():.2e}")
    return head, par, dat, want_g


def head_mask_case(rows, dev, case, seed=3):
    """The same head step with the loss restricted to a batch of rows.

    ``set_rows`` zeroes the rows DGL's sampler would not have put in the
    graph; the two normalisers (row count, class-weight sum) are the batch's.
    Everything outside the mask must leave the loss's gradient exactly as the
    full step would for the other rows.
    """
    nc, ng = case["hc"].shape[0], case["hg"].shape[0]
    H, C = case["hg"].shape[1], case["w"].size
    keep = np.zeros(nc, bool)
    keep[1::3] = True
    print(f"\nhead, minibatch mask: {int(keep.sum())}/{nc} rows")
    head = GATHead(dev, nc, ng, H, 12, C, case["src"], case["dst"], seed=seed,
                   eps=0.1)
    head.set_inputs(case["hg"], case["hc"], case["y"], case["w"])
    head.set_rows(np.flatnonzero(keep))
    head.run()
    got_t, got_g, got_loss = head.tensors(), head.grads(), head.loss()
    par = head.params()
    dat = dict(case)
    dat["mask"] = keep
    want = ref_forward(par, dat)
    f32 = ref_forward(par, dat, np.float32)
    want_g = ref_backward(par, dat, want)
    f32_g = ref_backward(par, dat, ref_forward(par, dat, np.float32),
                         np.float32)
    rows.add("loss (masked)", got_loss, float(want["loss"]),
             float(f32["loss"]))
    rows.add("d DLOG (masked)", got_t["DLOG"], want_g["DLOG"],
             f32_g["DLOG"])
    for k in ("WS", "WD", "AL", "AR", "GAM", "BET", "BS", "hg", "hc"):
        rows.add("d " + k + " (masked)", got_g[k], want_g[k], f32_g[k])
    # rows outside the batch carry no gradient
    assert np.all(got_t["DLOG"][~keep] == 0.0), "masked rows leaked"
    return head


def witness(rows, par, dat, grads, seed=9):
    """Central differences of the reference loss in float64 on two entries."""
    print("\ncentral differences (float64) on parameter entries")
    rng = np.random.RandomState(seed)
    h = 1e-5
    picks = [("WS", int(rng.randint(par["WS"].size))),
             ("WD", int(rng.randint(par["WD"].size))),
             ("AL", int(rng.randint(par["AL"].size)))]

    def loss_at(key, idx, t):
        p = {k: np.array(v, np.float64) for k, v in par.items()}
        p[key].reshape(-1)[idx] += t
        return float(ref_forward(p, dat)["loss"])

    for key, idx in picks:
        fp = loss_at(key, idx, h)
        fm = loss_at(key, idx, -h)
        fd = (fp - fm) / (2.0 * h)
        fp2 = loss_at(key, idx, 0.5 * h)
        fm2 = loss_at(key, idx, -0.5 * h)
        fd2 = (fp2 - fm2) / h
        an = float(np.asarray(grads[key], np.float64).reshape(-1)[idx])
        scale = max(abs(an), 1e-8)
        d = abs(an - fd2) / scale
        floor = abs(fd - fd2) / scale
        bar = max(32.0 * floor, 1e-6)
        ok = rows.record(d, floor, bar, an, fd, fd2)
        print(f"  {key}[{idx}]  {d:9.2e}  floor {floor:8.1e}  bar {bar:8.1e}  "
              f"{'ok' if ok else 'FAIL'}   (dL/dp {an:+.8e} fd {fd2:+.8e})")


# ------------------------------------------------- the rest of CGGCNet
# The three functions below are written from the vendored source, not from the
# port: base_layers.py:413-591 (GeneralRGCLayer) and :760-915 (GraphConvLayer)
# for the embed layer and the hidden block's per-relation convolution,
# hidden.py:191-265 for the shared two-application block, and
# utils/train.py:312-313 for the Adam step.  They reuse ``ref_forward``/
# ``ref_backward`` for the head rather than re-deriving it.

def _ln(y, gam, bet, bias, dt):
    """nn.LayerNorm(eps=1e-5, affine) followed by the layer's bias."""
    mu = y.mean(1, keepdims=True)
    var = ((y - mu) ** 2).mean(1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + dt(1e-5))
    xh = (y - mu) * rstd
    return xh * gam + bet + bias, xh, rstd[:, 0]


def _ln_bwd(dpre, xh, rstd, gam, dt):
    dxhat = dpre * gam
    s1 = dxhat.mean(1, keepdims=True)
    s2 = (dxhat * xh).mean(1, keepdims=True)
    return rstd[:, None] * (dxhat - s1 - xh * s2)


def _leaky(v, slope, dt):
    return np.where(v > 0.0, v, dt(slope) * v)


def _leaky_bwd(pre, dout, slope, dt):
    return dout * np.where(pre > 0.0, dt(1.0), dt(slope))


def _deg(dst, n, dt):
    """GraphConvLayer's in-degree, clamped to 1 and inverted (base_layers.py:900)."""
    return dt(1.0) / np.maximum(np.bincount(dst, minlength=n), 1).astype(dt)


def ref_embed_fwd(par, dat, dt=np.float64):
    """``GeneralRGCLayer`` forward over ``express`` and ``self_loop_cell``.

    Both relations share the source features and keep their own weight; each
    sums its in-edges, multiplies by that weight and divides by the
    destination's in-degree (base_layers.py:881-907), then the two
    destination types get LayerNorm, bias and LeakyReLU(0.05) in that order
    (base_layers.py:573-584).
    """
    X = np.asarray(dat["X"], dt)
    Nc, F = X.shape
    Ng, H = int(dat["n_gene"]), np.asarray(par["e_WX"], dt).shape[1]
    WX = np.asarray(par["e_WX"], dt)
    WS = np.asarray(par["e_WSELF"], dt)
    se, de = dat["express"]
    ss, ds = dat["self_loop"]
    pre_mul = F > H          # base_layers.py:881
    if pre_mul:
        fme = X @ WX
        agg_ex = np.zeros((Ng, H), dt)
        np.add.at(agg_ex, de, fme[se])
        aw_ex = agg_ex
        fms = X @ WS
        agg_sc = np.zeros((Nc, H), dt)
        np.add.at(agg_sc, ds, fms[ss])
        aw_sc = agg_sc
    else:
        agg_ex = np.zeros((Ng, F), dt)
        np.add.at(agg_ex, de, X[se])
        aw_ex = agg_ex @ WX
        agg_sc = np.zeros((Nc, F), dt)
        np.add.at(agg_sc, ds, X[ss])
        aw_sc = agg_sc @ WS
    y_g = aw_ex * _deg(de, Ng, dt)[:, None]
    y_c = aw_sc * _deg(ds, Nc, dt)[:, None]
    pre_g, xh_g, rstd_g = _ln(y_g, np.asarray(par["e_gamG"], dt),
                              np.asarray(par["e_betG"], dt),
                              np.asarray(par["e_bG"], dt), dt)
    pre_c, xh_c, rstd_c = _ln(y_c, np.asarray(par["e_gamC"], dt),
                              np.asarray(par["e_betC"], dt),
                              np.asarray(par["e_bC"], dt), dt)
    sl = dat["slope"]
    return {"X": X, "agg_ex": agg_ex, "aw_ex": aw_ex,
            "agg_sc": agg_sc, "aw_sc": aw_sc,
            "y_g": y_g, "y_c": y_c, "xh_g": xh_g, "xh_c": xh_c,
            "pre_g": pre_g, "pre_c": pre_c, "rstd_g": rstd_g,
            "rstd_c": rstd_c,
            "out_g": _leaky(pre_g, sl, dt), "out_c": _leaky(pre_c, sl, dt)}


def ref_embed_bwd(par, dat, fw, dout_g, dout_c, dt=np.float64):
    """The same layer's backward, written from the forward's formulae."""
    X = fw["X"]
    Nc, F = X.shape
    Ng, H = int(dat["n_gene"]), np.asarray(par["e_WX"], dt).shape[1]
    se, de = dat["express"]
    ss, ds = dat["self_loop"]
    sl = dat["slope"]
    pre_mul = F > H
    out = {}
    for t, n, dout, ntype, sig in (("g", Ng, dout_g, "G", (se, de)),
                                   ("c", Nc, dout_c, "C", (ss, ds))):
        dp = _leaky_bwd(fw["pre_" + t], dout, sl, dt)
        out["dp_" + t] = dp
        out["e_b" + ntype] = dp.sum(0)
        out["e_gam" + ntype] = (dp * fw["xh_" + t]).sum(0)
        out["e_bet" + ntype] = dp.sum(0)
        dy = _ln_bwd(dp, fw["xh_" + t], fw["rstd_" + t],
                     np.asarray(par["e_gam" + ntype], dt), dt)
        out["dy_" + t] = dy
        src, dst = sig
        daw = dy * _deg(dst, n, dt)[:, None]
        W = np.asarray(par["e_W" + ("X" if t == "g" else "SELF")], dt)
        if pre_mul:
            dfm = np.zeros((Nc, H), dt)
            np.add.at(dfm, src, daw[dst])
            out["e_W" + ("X" if t == "g" else "SELF")] = X.T @ dfm
            dx = dfm @ W.T
        else:
            out["e_W" + ("X" if t == "g" else "SELF")] = fw["agg_" + (
                "ex" if t == "g" else "sc")].T @ daw
            dagg = daw @ W.T
            dx = np.zeros_like(X)
            np.add.at(dx, src, dagg[dst])
        out["dx"] = dx if "dx" not in out else out["dx"] + dx
    return out


def ref_hidden_fwd(par, dat, in_cell, in_gene, dt=np.float64):
    """``HiddenRRGCN``: one ``BaseMixConvLayer`` applied ``apps`` times.

    Per relation (hidden.py:163-175): sum the source rows over in-edges,
    multiply by the relation's ``(H, H)`` weight (in_dim == out_dim, so the
    aggregate comes first), divide by the destination's in-degree.  Relations
    landing on one node type are summed (heteroframe.py:179-183); then
    LayerNorm, bias, LeakyReLU(0.05) on each node type (base_layers.py:165).
    """
    H = np.asarray(par["h_bC"], dt).size
    N = {"cell": int(dat["n_cell"]), "gene": int(dat["n_gene"])}
    sl = dat["slope"]
    h = {"cell": np.asarray(in_cell, dt), "gene": np.asarray(in_gene, dt)}
    out = {}
    for a in range(int(dat["apps"])):
        Y = {t: np.zeros((N[t], H), dt) for t in N}
        for tag, st, dtp, se, de in dat["hrels"]:
            n_dt = N[dtp]
            agg = np.zeros((n_dt, H), dt)
            np.add.at(agg, de, h[st][se])
            aw = agg @ np.asarray(par["h_W_" + tag], dt)
            Y[dtp] = Y[dtp] + aw * _deg(de, n_dt, dt)[:, None]
            out[f"a{a}_agg_{tag}"] = agg
            out[f"a{a}_aw_{tag}"] = aw
        nxt = {}
        for t, cap in (("cell", "C"), ("gene", "G")):
            pre, xh, rstd = _ln(Y[t], np.asarray(par["h_gam" + cap], dt),
                                np.asarray(par["h_bet" + cap], dt),
                                np.asarray(par["h_b" + cap], dt), dt)
            nxt[t] = _leaky(pre, sl, dt)
            out[f"a{a}_y_{t}"] = Y[t]
            out[f"a{a}_xh_{t}"] = xh
            out[f"a{a}_pre_{t}"] = pre
            out[f"a{a}_out_{t}"] = nxt[t]
            out[f"a{a}_rstd_{t}"] = rstd
        h = nxt
    out["out_cell"], out["out_gene"] = h["cell"], h["gene"]
    return out


def ref_hidden_bwd(par, dat, fw, dout_c, dout_g, dt=np.float64):
    """Reverse of both applications; the weights are shared, so their
    gradients sum over the applications."""
    H = np.asarray(par["h_bC"], dt).size
    N = {"cell": int(dat["n_cell"]), "gene": int(dat["n_gene"])}
    sl = dat["slope"]
    out = {f"W_{tag}": np.zeros((H, H), dt) for tag, _, _, _, _ in dat["hrels"]}
    for t, cap in (("cell", "C"), ("gene", "G")):
        out["b" + cap] = np.zeros(H, dt)
        out["gam" + cap] = np.zeros(H, dt)
        out["bet" + cap] = np.zeros(H, dt)
    dout = {"cell": np.asarray(dout_c, dt), "gene": np.asarray(dout_g, dt)}
    for a in reversed(range(int(dat["apps"]))):
        dY = {}
        for t, cap in (("cell", "C"), ("gene", "G")):
            dp = _leaky_bwd(fw[f"a{a}_pre_{t}"], dout[t], sl, dt)
            out[f"a{a}_dp_{t}"] = dp
            out["b" + cap] = out["b" + cap] + dp.sum(0)
            out["gam" + cap] = out["gam" + cap] + (dp * fw[f"a{a}_xh_{t}"]).sum(0)
            out["bet" + cap] = out["bet" + cap] + dp.sum(0)
            dY[t] = _ln_bwd(dp, fw[f"a{a}_xh_{t}"], fw[f"a{a}_rstd_{t}"],
                            np.asarray(par["h_gam" + cap], dt), dt)
            out[f"a{a}_dy_{t}"] = dY[t]
        din = {t: np.zeros((N[t], H), dt) for t in N}
        for tag, st, dtp, se, de in dat["hrels"]:
            n_dt = N[dtp]
            aw = dY[dtp] * _deg(de, n_dt, dt)[:, None]
            W = np.asarray(par["h_W_" + tag], dt)
            out[f"W_{tag}"] = out[f"W_{tag}"] + fw[f"a{a}_agg_{tag}"].T @ aw
            dagg = aw @ W.T
            np.add.at(din[st], se, dagg[de])
        dout = din
    out["din_cell"], out["din_gene"] = dout["cell"], dout["gene"]
    return out


def ref_model(par, dat, dt=np.float64):
    """Embed -> hidden (twice) -> head, forward and backward, plus the loss."""
    fe = ref_embed_fwd(par, dat, dt)
    fh = ref_hidden_fwd(par, dat, fe["out_c"], fe["out_g"], dt)
    hpar = {k[3:]: v for k, v in par.items() if k.startswith("hd_")}
    hdat = {"hg": fh["out_gene"], "hc": fh["out_cell"], "src": dat["eb_src"],
            "dst": dat["eb_dst"], "y": dat["y"], "w": dat["w"],
            "eps": dat["eps"]}
    hf = ref_forward(hpar, hdat, dt)
    hb = ref_backward(hpar, hdat, hf, dt)
    hbw = ref_hidden_bwd(par, dat, fh, hb["hc"], hb["hg"], dt)
    ebw = ref_embed_bwd(par, dat, fe, hbw["din_gene"], hbw["din_cell"], dt)

    tens = {"e_" + k: fe[k] for k in
            ("agg_ex", "aw_ex", "agg_sc", "aw_sc", "y_g", "y_c", "xh_g",
             "xh_c", "pre_g", "pre_c", "out_g", "out_c", "rstd_g", "rstd_c")}
    tens.update({"e_" + k: ebw[k] for k in ("dp_g", "dp_c", "dy_g", "dy_c")})
    tens.update({"h_" + k: v for k, v in fh.items()})
    tens.update({f"h_a{a}_{k.split('_', 1)[1]}": v
                 for a in range(int(dat["apps"]))
                 for k, v in hbw.items()
                 if k.startswith((f"a{a}_dp_", f"a{a}_dy_"))})
    for k in ("FG", "FC", "EL", "ER", "S", "EX", "AT", "O", "Z", "Y",
              "DLOG", "DO", "DATT", "DU", "DELG", "DELD"):
        tens["hd_" + k] = (hf if k in hf else hb)[k]

    grads = {k: ebw[k] for k in
             ("e_WX", "e_WSELF", "e_bG", "e_bC", "e_gamG", "e_betG",
              "e_gamC", "e_betC", "dx")}
    grads.update({"h_" + k: v for k, v in hbw.items()
                  if k.startswith("W_") or k in
                  ("bC", "bG", "gamC", "gamG", "betC", "betG")})
    grads["din_cell"], grads["din_gene"] = hbw["din_cell"], hbw["din_gene"]
    grads.update({"hd_" + k: hb[k] for k in
                  ("WS", "WD", "AL", "AR", "GAM", "BET", "BS", "hg", "hc")})
    return tens, grads, float(hf["loss"])


def adam_delta(par, grads, lr, wd, dt=np.float64):
    """One Adam step's parameter change, as core's ``adam`` kernel computes it.

    torch folds the weight decay into the gradient, then bias-corrects
    (utils/train.py:312-313; core.ADAM).  The delta is written as ``(p - s) -
    p`` so the float32 witness sees the same rounding the device's subtraction
    of the readback does.
    """
    c1, c2 = 1.0 - 0.9 ** 1, 1.0 - 0.999 ** 1
    out = {}
    for k, p0 in par.items():
        p = np.asarray(p0, dt)
        g = np.asarray(grads[k], dt) + dt(wd) * p
        m = dt(0.1) * g
        v = dt(0.001) * g * g
        step = dt(lr) * (m / dt(c1)) / (np.sqrt(v / dt(c2)) + dt(1e-8))
        out[k] = (p - step) - p
    return out


def make_model_case(seed=11, n_cell=24, n_gene=20, per=5, n_feat=18, H=32,
                    C=5, sim=3, heads=12):
    """A cell-gene graph with the five relation types a trained run builds
    (datapair/aligned.py:443-467) and a ragged in-degree."""
    rng = np.random.RandomState(seed)
    X = rng.normal(0.0, 1.0, (n_cell, n_feat)).astype(np.float32)
    g = np.concatenate([rng.choice(n_gene, per, replace=False)
                        for _ in range(n_cell)]).astype(np.int64)
    c = np.repeat(np.arange(n_cell), per).astype(np.int64)
    st = np.concatenate([rng.choice(n_cell, sim, replace=False)
                         for _ in range(n_cell)]).astype(np.int64)
    std = np.repeat(np.arange(n_cell), sim).astype(np.int64)
    loop_c = np.arange(n_cell)
    loop_g = np.arange(n_gene)
    edges = {
        "express": ("cell", "gene", c, g),
        "self_loop_cell": ("cell", "cell", loop_c, loop_c),
        "expressed_by": ("gene", "cell", g, c),
        "similar_to": ("cell", "cell", st, std),
        "self_loop_gene": ("gene", "gene", loop_g, loop_g),
    }
    hrels = [("eb", "gene", "cell", g, c), ("sc", "cell", "cell", loop_c, loop_c),
             ("st", "cell", "cell", st, std), ("ex", "cell", "gene", c, g),
             ("sg", "gene", "gene", loop_g, loop_g)]
    y = rng.randint(0, C, n_cell)
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    w = 1.0 / np.sqrt(np.maximum(cnt, 1.0))
    w = (w / w.sum()).astype(np.float32)
    return {"X": X, "edges": edges, "hrels": hrels, "express": (c, g),
            "self_loop": (loop_c, loop_c), "eb_src": g, "eb_dst": c,
            "y": y, "w": w, "eps": 0.1, "n_cell": n_cell,
            "n_gene": n_gene, "H": H, "heads": heads, "apps": 2,
            "slope": 0.05, "lr": 2e-2, "wd": 1e-2}


def model_case(rows, dev, case, seed=13):
    """One full CGGC step: forward, backward, and Adam, against the reference."""
    nc, ng, F = case["n_cell"], case["n_gene"], case["X"].shape[1]
    H, C = case["H"], case["w"].size
    print(f"\nmodel: n_cell={nc} n_gene={ng} n_feat={F} H={H} C={C} "
          f"heads={case['heads']} (embed {'pre' if F > H else 'post'}-mul)")
    m = CGGC(dev, nc, ng, F, H, case["heads"], C, case["edges"],
                seed=seed, eps=case["eps"], slope=case["slope"],
                lr=case["lr"], wd=case["wd"])
    m.set_inputs(case["X"], case["y"], case["w"])
    par0 = m.params()
    m.run(update=False)
    got_t, got_g, got_loss = m.tensors(), m.grads(), m.loss()
    want_t, want_g, want_loss = ref_model(par0, case, np.float64)
    f32_t, f32_g, f32_loss = ref_model(par0, case, np.float32)

    print(" forward")
    for k in sorted(got_t):
        rows.add("t " + k, got_t[k], want_t[k], f32_t[k])
    rows.add("loss", got_loss, want_loss, f32_loss)
    print(" backward")
    for k in sorted(got_g):
        rows.add("g " + k, got_g[k], want_g[k], f32_g[k])
    # Note on the destination path: ``er[c,h]`` is added to every in-edge
    # score of destination c, so the softmax would cancel it if it were not
    # for ``leaky_relu`` between u and the softmax -- the shift is only a
    # constant when every score in the group has the same sign.  AR/WD/hc
    # therefore usually carry a small, real gradient (measured against the
    # vendored autograd: 2.2e-6 and 2.9e-6 at this shape, matching exactly),
    # and in the all-same-sign configuration they are exactly zero.  Both
    # regimes are compared above; dropping this path entirely, or folding it
    # into the source path, would fail one of the cases.

    # one Adam step, compared as a parameter *delta*
    m.update()
    par1 = m.params()
    want_d = adam_delta(par0, want_g, case["lr"], case["wd"], np.float64)
    floor_d = adam_delta(par0, f32_g, case["lr"], case["wd"], np.float32)
    print(" one Adam step (parameter deltas)")
    for k in sorted(par0):
        rows.add("step " + k, par1[k] - par0[k], want_d[k], floor_d[k])
    return m, par0, case, want_g


def witness_model(rows, par, dat, grads, seed=17):
    """Central differences of the *composite* reference loss in float64.

    The head's own witness in ``witness`` cannot see the chain through the
    hidden block and the embedding, so this picks one weight in each.
    """
    print("\ncentral differences (float64) of the composed loss")
    rng = np.random.RandomState(seed)
    h = 1e-5
    picks = [("e_WX", int(rng.randint(par["e_WX"].size))),
             ("h_W_eb", int(rng.randint(par["h_W_eb"].size)))]

    def loss_at(key, idx, t):
        p = {k: np.array(v, np.float64) for k, v in par.items()}
        p[key].reshape(-1)[idx] += t
        return ref_model(p, dat, np.float64)[2]

    for key, idx in picks:
        fp = loss_at(key, idx, h)
        fm = loss_at(key, idx, -h)
        fd = (fp - fm) / (2.0 * h)
        fp2 = loss_at(key, idx, 0.5 * h)
        fm2 = loss_at(key, idx, -0.5 * h)
        fd2 = (fp2 - fm2) / h
        an = float(np.asarray(grads[key], np.float64).reshape(-1)[idx])
        scale = max(abs(an), 1e-8)
        d = abs(an - fd2) / scale
        floor = abs(fd - fd2) / scale
        bar = max(32.0 * floor, 1e-6)
        ok = rows.record(d, floor, bar, an, fd, fd2)
        print(f"  {key}[{idx}]  {d:9.2e}  floor {floor:8.1e}  bar {bar:8.1e}  "
              f"{'ok' if ok else 'FAIL'}   (dL/dp {an:+.8e} fd {fd2:+.8e})")


def dropout_case(rows, dev, case, seed=41):
    """The train-mode dropout upstream keeps on while it scores.

    Four things are checked, none of which the float64 reference can
    express: the mask path with an all-but-one keep probability reproduces
    the zero-dropout step exactly (so the mask, the multiply and its backward
    are wired the same way); the mask's zero share matches the requested
    probability and its kept value is the 1/keep rescale; a layer's output is
    the mask times its *activation*, not the pre-activation, which is where
    ``apply_out`` puts it; and consecutive steps draw different masks.
    """
    nc, ng, F = case["n_cell"], case["n_gene"], case["X"].shape[1]
    H, C = case["H"], case["w"].size

    def one(drop_hidden, drop_attn, steps=1):
        m = CGGC(dev, nc, ng, F, H, case["heads"], C, case["edges"],
                 seed=seed, eps=case["eps"], slope=case["slope"],
                 lr=case["lr"], wd=case["wd"],
                 dropout_hidden=drop_hidden, dropout_attn=drop_attn)
        m.set_inputs(case["X"], case["y"], case["w"])
        for _ in range(steps):
            m.run(update=False)
        out = (m.tensors(), m.grads(), m.loss())
        masks = {}
        if drop_hidden or drop_attn:
            masks = {
                "hidden": dev.read("h0_dm_cell", (nc, H), m.hidden.b).copy(),
                "embed": dev.read("e_dm_c", (nc, H), m.embed.b).copy(),
                "attn": dev.read("ATM", (m.head.e, m.head.NH),
                                 m.head.b).copy(),
            }
        return out, masks

    base, _ = one(0.0, 0.0)
    # 1e-9 keeps nothing -- f32 rounds 1/(1-1e-9) to exactly 1.0 -- but it
    # sends the step through the mask path
    near, _ = one(1e-9, 1e-9)
    print("\ndropout")
    for k in sorted(base[0]):
        rows.add("dm0 t " + k, near[0][k], base[0][k], base[0][k])
    for k in sorted(base[1]):
        rows.add("dm0 g " + k, near[1][k], base[1][k], base[1][k])
    rows.add("dm0 loss", near[2], base[2], base[2])

    first, mask1 = one(0.4, 0.6)
    _, mask2 = one(0.4, 0.6, steps=2)
    for name, mask, want_zero in (("hidden", mask1["hidden"], 0.4),
                                  ("embed", mask1["embed"], 0.4),
                                  ("attn", mask1["attn"], 0.6)):
        zero = float((mask == 0.0).mean())
        kept = mask[mask > 0.0]
        want_keep = 1.0 / (1.0 - want_zero)
        # a few hundred entries: the zero share's standard error is ~0.02
        assert abs(zero - want_zero) < 0.05, (name, zero, want_zero)
        assert kept.size > 0 and np.array_equal(
            kept, np.full_like(kept, want_keep)), (name, kept[:4], want_keep)
    assert not np.array_equal(mask1["hidden"], mask2["hidden"]), \
        "two steps drew the same hidden mask"
    assert not np.array_equal(mask1["embed"], mask1["hidden"]), \
        "the embed layer and the hidden block drew the same mask"

    # where the mask sits: out = mask * leaky(pre), so an entry the mask
    # dropped is 0 and a kept one is the rescaled activation
    def leaky(pre):
        return np.where(pre > 0.0, pre, case["slope"] * pre).astype(np.float32)

    for name, pre, out, mask in (
            ("embed cell", first[0]["e_pre_c"], first[0]["e_out_c"],
             mask1["embed"]),
            ("hidden cell", first[0]["h_a0_pre_cell"],
             first[0]["h_a0_out_cell"], mask1["hidden"])):
        want = (leaky(pre.reshape(mask.shape)) * mask).reshape(out.shape)
        got = out.reshape(want.shape)
        assert np.array_equal(got[mask == 0.0],
                              np.zeros_like(got[mask == 0.0])), name
        scale = float(np.abs(want).max())
        err = float(np.abs(got - want).max()) / max(scale, 1e-30)
        assert err < 2e-6, (name, err)
    print(f"  hidden mask: {float((mask1['hidden'] == 0.0).mean()):.3f} "
          f"zeros (asked 0.400); embed: "
          f"{float((mask1['embed'] == 0.0).mean()):.3f}; attention: "
          f"{float((mask1['attn'] == 0.0).mean()):.3f} (asked 0.600); "
          f"outputs are mask x activation")


def main():
    t_start = time.perf_counter()
    dev = Device()
    print("adapter:", dev.adapter.info.get("device"))
    spy = StrideSpy(dev)
    dev.dispatch = spy
    rows = Rows()

    case = make_case(seed=1)
    head, par, dat, want_g = head_case(rows, dev, case, seed=3)
    witness(rows, par, dat, want_g)

    # ragged in-degree: a constant 10-genes-per-spot graph cannot distinguish a
    # per-destination range from a fixed-width walk, and the real graph's
    # spots carry anywhere from a few to every gene
    head_case(rows, dev, make_uneven(seed=2), seed=4)
    # a shape where the GEMMs tile and the elementwise kernels sweep several
    # workgroups per dimension
    head_case(rows, dev, make_case(seed=5, n_cell=256, n_gene=400, per=12,
                                   H=128, C=12), seed=6)
    # the same case with the three long reductions cut into four slices: the
    # reference and the bars are the serial path's, so this is what covers the
    # stacked branch -- the tutorial's graph is the only place S>1 comes up on
    # its own, and a check never runs at that size
    head_case(rows, dev, make_case(seed=1), seed=3, force_splits=4)
    # a minibatch loss: only the masked rows contribute, and the normalisers
    # are the batch's
    head_mask_case(rows, dev, make_case(seed=1), seed=3)

    # the composed model: embed -> hidden (twice) -> head -> backward -> Adam.
    # The first case has n_feat > H (GraphConvLayer multiplies before
    # aggregating), the second n_feat < H (it aggregates first).
    _, mpar, mdat, mgrads = model_case(rows, dev, make_model_case(seed=11),
                                       seed=13)
    witness_model(rows, mpar, mdat, mgrads)
    model_case(rows, dev, make_model_case(seed=21, n_cell=40, n_gene=30,
                                          per=6, n_feat=40, H=24, C=6,
                                          sim=4), seed=23)
    # ragged degrees and a shape where the elementwise kernels stride
    model_case(rows, dev, make_model_case(seed=31, n_cell=300, n_gene=220,
                                          per=7, n_feat=28, H=64, C=9,
                                          sim=2), seed=32)

    dropout_case(rows, dev, make_model_case(seed=51, n_cell=120, n_gene=90,
                                            per=6, n_feat=64, H=32, C=5,
                                            sim=4))

    # the strided kernels this module drives must all have run
    need = {"sm_score", "sm_ex", "sm_att", "sm_msg", "sm_ln", "sm_lsce",
            "sm_dm",
            "sm_datt", "sm_du", "sm_dxfs", "sm_des", "sm_dotb", "sm_dabs",
            "sm_dot", "sm_mx", "sm_den", "sm_sumd", "sm_lnb", "mul",
            "sm_rsum", "sm_axpyr", "sm_lky", "sm_lkyb"}
    missing = need - set(spy.seen)
    print("\nstrided dispatches observed")
    print("  " + "  ".join(f"{k}x{v}" for k, v in sorted(spy.seen.items())))
    assert not missing, f"never dispatched: {sorted(missing)}"

    worst = rows.worst
    print(f"\ncheck took {time.perf_counter() - t_start:.1f} s")
    print(f"\nWORST OVERALL {worst:.2f}x its bar  "
          f"{'PASS' if worst < 1.0 else 'FAIL'}")
    return worst


if __name__ == "__main__":
    sys.exit(0 if main() < 1.0 else 1)
