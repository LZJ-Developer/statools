"""stalocator's acceptance test: the float64 diff of the adversarial core, the
entropic transport plan, the sliced-Wasserstein term and the joint GAN step.

The reference below is written from the vendored text (``networks.py``,
``model.py``, ``train.py``), never by importing torch, scipy or POT:

* ``discriminator.forward`` (networks.py:46-65): W stored ``(out, in)``,
  ``torch.clamp(score, -50, 50)`` inside the forward;
* ``loss_D_A`` (model.py:215-225): ``log(1 + exp(+-s))``, no ``logaddexp``,
  the ``[-5, 5]`` margin applied to the score *before* the log, and torch's
  clamp backward -- zero, not attenuated, outside the band;
* ``optimizer_D`` (model.py:173, 228): Adam, lr 1e-3, weight_decay 0;
* ``encoder``/``generator`` (networks.py:10-44): ``relu(x W1^T + b1) W2^T +
  b2``, ReLU on the hidden layer only, every W and b N(0, 0.1);
* one iteration of ``Model.train`` (model.py:194-263): the eight
  generator-side forwards, ``loss_D`` backwards and stepped, ``loss_GAN`` read
  off the *stepped* discriminators, and ``loss_G`` backwards once into the four
  E/G nets and stepped by the second Adam -- including the two terms whose
  gradient path is easy to lose, ``loss_LA``'s identity path and the
  discriminator's input gradient;
* ``trans_plan_b`` (train.py:30-73): scipy's correlation/cosine in float64,
  cast to float32 where train.py:53 casts, ``exp(-cost/reg)``, exactly ten
  ``p_t``-then-``p_s`` linear-domain normalisations, ``plan = p_t^T P p_s``;
* ``sliced_wasserstein_distance`` (train.py:75-138): explicit projections (the
  RNG draw is not testable), row-sort both clouds, mean of the squared
  differences, gradient through both permutations.

Every tensor is compared against ``bar_for`` = 32x the same reference re-run
with float32 arithmetic (never below 2e-6), so the bar is measured before the
GPU number is looked at. The witnesses are not another evaluation of the same
derivation: the post-step score and input gradient are compared with their
pre-step twins (the tracer's whole point is the ordering); the plan's
transport cost is held against the assignment-problem optimum of a 5x5 square
subproblem, enumerated over 120 permutations; the joint step's updates are
compared as parameter *deltas*, and its gradient is re-derived with
``lamGAN = 0`` so the GAN term's share of it is measured rather than assumed.
"""
import itertools
import sys
import time

import numpy as np

from statools.kernels.core import Device
from statools.kernels.stalocator import Discriminator, JointStep, OTPlan, SlicedW

# ------------------------------------------------------------------ helpers
def relerr(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    nb = np.linalg.norm(b)
    return float(np.linalg.norm(a - b) / (nb if nb > 0 else 1.0))


def bar_for(floor):
    """32x the measured float32 floor, never below 2e-6."""
    return max(32.0 * floor, 2e-6)


class Rows:
    def __init__(self):
        self.worst = 0.0

    def add(self, label, got, want, floor_ref):
        d = relerr(got, want)
        floor = relerr(floor_ref, want)
        bar = bar_for(floor)
        self.worst = max(self.worst, d / bar)
        print(f"  {label:<26} {d:9.2e}  floor {floor:8.1e}  bar {bar:8.1e}  "
              f"{'ok' if d < bar else 'FAIL'}", flush=True)
        return d


# ---------------------------------------------------------------- reference
def fwd(x, P, dt):
    """networks.py:61-65, the +-50 clamp inside the forward."""
    x = np.asarray(x, dt)
    pre1 = x @ P["W1"].T + P["b1"]
    h1 = np.maximum(pre1, dt(0.0))
    pre2 = h1 @ P["W2"].T + P["b2"]
    h2 = np.maximum(pre2, dt(0.0))
    s = h2 @ P["W3"].T + P["b3"]
    z = np.clip(s, -dt(50.0), dt(50.0))
    return {"pre1": pre1, "h1": h1, "pre2": pre2, "h2": h2, "s": s, "z": z}


def gan_ref(z, sign, margin, dt):
    """One half of model.py:215-225. ``sign`` is -1 for the real term
    (log(1+exp(-s))) and +1 for the fake term (log(1+exp(+s)))."""
    z = np.asarray(z, dt)
    zc = np.clip(z, -dt(5.0), dt(5.0)) if margin else z
    t = dt(sign) * zc
    e = np.exp(t)
    y = np.log(dt(1.0) + e)
    g = dt(sign) * e / (dt(1.0) + e)
    if margin:
        g = g * ((z >= -dt(5.0)) & (z <= dt(5.0)))
    return y, g / dt(z.shape[0])


def bwd_ref(x, P, F, ds, dt):
    """Backward of one input's half of the loss."""
    x = np.asarray(x, dt)
    dh2 = ds @ P["W3"]
    dpre2 = dh2 * (F["pre2"] > 0)
    dh1 = dpre2 @ P["W2"]
    dpre1 = dh1 * (F["pre1"] > 0)
    return {"dh2": dh2, "dpre2": dpre2, "dh1": dh1, "dpre1": dpre1,
            "gW3": ds.T @ F["h2"], "gb3": ds.sum(0),
            "gW2": dpre2.T @ F["h1"], "gb2": dpre2.sum(0),
            "gW1": dpre1.T @ x, "gb1": dpre1.sum(0),
            "dx": dpre1 @ P["W1"]}


def adam_all(P, G, dt, t, lr):
    """torch.optim.Adam(lr, weight_decay=0), one step."""
    out = {}
    for k in P:
        w = np.asarray(P[k], dt)
        g = np.asarray(G[k], dt)
        m = dt(0.9) * np.zeros_like(w) + dt(0.1) * g
        v = dt(0.999) * np.zeros_like(w) + dt(0.001) * g * g
        out[k] = (w - dt(lr) * (m / (dt(1.0) - dt(0.9) ** t))
                  / (np.sqrt(v / (dt(1.0) - dt(0.999) ** t)) + dt(1e-8)))
    return out


def chain(init, xr, xf, dt):
    """The whole pre-step chain, in one dtype."""
    P = {k: np.asarray(v, dt) for k, v in init.items()}
    Fr, Ff = fwd(xr, P, dt), fwd(xf, P, dt)
    out = {"P": P, "Fr": Fr, "Ff": Ff, "loss": {}}
    for reg, margin in (("wu", False), ("mg", True)):
        d = {}
        for tag, F, sign in (("r", Fr, -1), ("f", Ff, +1)):
            y, dz = gan_ref(F["z"], sign, margin, dt)
            s = np.asarray(F["s"], dt)
            mask = (s >= -dt(50.0)) & (s <= dt(50.0))
            d["rl_" + tag] = y
            d["dz_" + tag] = dz
            d["ds_" + tag] = dz * mask
            d["sum_" + tag] = y.sum(0)
        out["loss"][reg] = d
    Br = bwd_ref(xr, P, Fr, out["loss"]["mg"]["ds_r"], dt)
    Bf = bwd_ref(xf, P, Ff, out["loss"]["mg"]["ds_f"], dt)
    out["B_r"], out["B_f"] = Br, Bf
    out["combined"] = {k: Br[k] + Bf[k]
                       for k in ("gW3", "gb3", "gW2", "gb2", "gW1", "gb1")}
    return out


# ------------------------------------------------------------------- disc
def disc_case(rows, dev):
    n, d, H, seed = 48, 20, 512, 7
    rng = np.random.RandomState(seed)
    xr = rng.normal(0.0, 1.0, (n, d)).astype(np.float32)
    # x_fake stands for x_BtoA; the 30x push is deliberate, so the +-50 clamp
    # and its zero gradient are exercised on a non-trivial subset
    xf = ((rng.normal(0.0, 1.0, (n, d)) * 1.3 + 0.6) * 30.0).astype(np.float32)

    print(f"\nD_A: n={n} n_in={d} H={H}, GAN both regimes, one Adam step, "
          f"then the generator term re-forwarded")
    disc = Discriminator(dev, n, d, seed=seed, H=H)
    disc.set_inputs(xr, xf)
    disc.run("mg")

    ref = chain(disc.init, xr, xf, np.float64)
    ref32 = chain(disc.init, xr, xf, np.float32)

    # -- forward ---------------------------------------------------------
    for tag, Fk in (("r", "Fr"), ("f", "Ff")):
        for nm in ("pre1", "h1", "pre2", "h2", "s", "z"):
            got = disc.read(tag + nm, ref[Fk][nm].shape)
            rows.add(f"{tag} {nm}", got, ref[Fk][nm], ref32[Fk][nm])

    sat = int((np.abs(ref["Ff"]["s"]) > 50).sum())
    print(f"  |s| > 50 on {sat}/{n} rows of x_fake (the -50/50 mask bites)")
    assert sat > 0, "the tracer needs a saturated score to exercise the clamp"

    # -- both loss regimes ----------------------------------------------
    for reg in ("wu", "mg"):
        for tag in ("r", "f"):
            rows.add(f"loss {reg} {tag} rows",
                     disc.read(f"rl_{reg}_{tag}", (n,)),
                     ref["loss"][reg]["rl_" + tag],
                     ref32["loss"][reg]["rl_" + tag])
            rows.add(f"loss {reg} {tag} sum",
                     disc.read(f"sum_{reg}_{tag}", (1,)),
                     ref["loss"][reg]["sum_" + tag],
                     ref32["loss"][reg]["sum_" + tag])
        got = disc.loss(reg)
        want = (float(ref["loss"][reg]["sum_r"][0])
                + float(ref["loss"][reg]["sum_f"][0])) / n
        want32 = (float(ref32["loss"][reg]["sum_r"][0])
                  + float(ref32["loss"][reg]["sum_f"][0])) / n
        rows.add(f"loss {reg} total", [got], [want], [want32])

    # -- backward, margin regime ----------------------------------------
    keys = {"ds": "ds_mg_{t}", "dh2": "dh2_{t}", "dpre2": "dpre2_{t}",
            "dh1": "dh1_{t}", "dpre1": "dpre1_{t}", "dx": "dx{t}"}
    for tag in ("r", "f"):
        for nm, pat in keys.items():
            want = (ref["loss"]["mg"]["ds_" + tag] if nm == "ds"
                    else ref["B_" + tag][nm])
            floor = (ref32["loss"]["mg"]["ds_" + tag] if nm == "ds"
                     else ref32["B_" + tag][nm])
            rows.add(f"bwd mg {tag} {nm}", disc.read(pat.format(t=tag),
                                                     want.shape),
                     want, floor)

    got = disc.grads()
    for k in ("W1", "b1", "W2", "b2", "W3", "b3"):
        rows.add(f"bwd mg {k}", got[k], ref["combined"]["g" + k],
                 ref32["combined"]["g" + k])

    # the warm-up regime has no +-5 clamp, so only the +-50 mask stands
    # between dz and ds: a port that drops it is caught here and nowhere else
    for tag in ("r", "f"):
        rows.add(f"bwd wu {tag} ds",
                 disc.read(f"ds_wu_{tag}", (n, 1)),
                 ref["loss"]["wu"]["ds_" + tag],
                 ref32["loss"]["wu"]["ds_" + tag])

    # -- Adam step (t=1) -------------------------------------------------
    g_dev = disc.grads()
    disc.step_only()
    after = disc.params()
    state = {}
    for dt in (np.float64, np.float32):
        state[dt] = adam_all(disc.init, g_dev, dt, 1, disc.lr)
    for k in disc.shape:
        rows.add(f"adam t=1 {k}", after[k], state[np.float64][k],
                 state[np.float32][k])

    # -- the generator's term, re-forwarded after the step ---------------
    comb64 = {k: ref["combined"]["g" + k] for k in disc.shape}
    comb32 = {k: ref32["combined"]["g" + k] for k in disc.shape}
    P64 = adam_all(disc.init, comb64, np.float64, 1, disc.lr)
    P32 = adam_all(disc.init, comb32, np.float32, 1, disc.lr)
    post = fwd(xf, P64, np.float64)
    post32 = fwd(xf, P32, np.float32)

    disc.gen_term("mg")
    rows.add("gen q_s", disc.read("q_s", (n, 1)), post["s"], post32["s"])
    rows.add("gen q_z", disc.read("q_z", (n, 1)), post["z"], post32["z"])
    y, dz = gan_ref(post["z"], -1, True, np.float64)
    y32, dz32 = gan_ref(post32["z"], -1, True, np.float32)
    rows.add("gen q_rl", disc.read("q_rl", (n,)), y, y32)
    rows.add("gen q_sum", disc.read("q_sum", (1,)), y.sum(0), y32.sum(0))
    s = post["s"]
    ds = dz * ((s >= -np.float64(50)) & (s <= np.float64(50)))
    s32 = post32["s"]
    ds32 = dz32 * ((s32 >= -np.float32(50)) & (s32 <= np.float32(50)))
    bpost = bwd_ref(xf, P64, post, ds, np.float64)
    bpost32 = bwd_ref(xf, P32, post32, ds32, np.float32)
    rows.add("gen q_dx", disc.read("q_dx", (n, d)), bpost["dx"],
             bpost32["dx"])

    # -- ordering witness -------------------------------------------------
    # the same generator term evaluated against the PRE-step D: how far the
    # step moves the score and the generator's input gradient
    Ff = ref["Ff"]
    ypre, dzpre = gan_ref(Ff["z"], -1, True, np.float64)
    spre = Ff["s"]
    dspre = dzpre * ((spre >= -np.float64(50)) & (spre <= np.float64(50)))
    bpre = bwd_ref(xf, ref["P"], Ff, dspre, np.float64)
    ws = relerr(post["s"], spre)
    wdx = relerr(bpost["dx"], bpre["dx"])
    print(f"\n  ordering witness: ||s'-s||/||s|| = {ws:.3e}   "
          f"||dx'-dx||/||dx|| = {wdx:.3e}")
    print("    (a port that used the pre-step D would match these zeros, "
          "not the tensors above)")
    assert ws > 1e-3 and wdx > 1e-3, (ws, wdx)


# --------------------------------------------------------------- Sinkhorn
def sink_ref(za, zb, centered, reg, itermax, dt):
    A = np.asarray(za, dt)
    B = np.asarray(zb, dt)
    if centered:
        A = A - A.mean(1, keepdims=True)
        B = B - B.mean(1, keepdims=True)
    uv = A @ B.T
    uu = (A * A).sum(1)[:, None]
    vv = (B * B).sum(1)[None, :]
    # scipy's cdist does not clip (distance.py:133-136); only the scalar
    # correlation() does, and this path never calls it.
    dist = 1.0 - uv / np.sqrt(uu * vv)
    if dt is np.float64:
        # train.py:49-53: scipy's float64 cost, then ``.float()``
        dist = np.asarray(dist, np.float32).astype(np.float64)
    n, m = A.shape[0], B.shape[0]
    P = np.exp(-dist / dt(reg))
    us = np.ones((n, 1), dt) / dt(n)
    ut = np.ones((m, 1), dt) / dt(m)
    ps, pt = us.copy(), ut.copy()
    for _ in range(itermax):
        pt = ut / (P.T @ ps)
        ps = us / (P @ pt)
    plan = pt.T * P * ps
    return {"cost": dist, "P": P, "ps": ps, "pt": pt, "plan": plan}


def lp_opt(cost):
    """Assignment optimum of a square subproblem with uniform marginals 1/n:
    enumerate the permutations and divide by n (a permutation matrix scaled by
    1/n is the extreme feasible coupling)."""
    n, m = cost.shape
    assert n == m
    best = np.inf
    for p in itertools.permutations(range(n)):
        best = min(best, float(cost[np.arange(n), p].sum()))
    return best / n


def sink_case(rows, dev, n, m, L, reg, centered, tag):
    rng = np.random.RandomState(11 + n)
    za = rng.normal(0.0, 1.0, (n, L)).astype(np.float32)
    zb = (rng.normal(0.0, 1.0, (m, L)) * 1.2 + 0.4).astype(np.float32)
    metric = "correlation" if centered else "cosine"
    print(f"\ntrans_plan_b {tag}: n={n} m={m} L={L} reg={reg} {metric}, "
          f"10 linear-domain iterations")
    op = OTPlan(dev, n, m, L, reg=reg, itermax=10, centered=centered)
    op.set_inputs(za, zb)
    op.run()

    ref = sink_ref(za, zb, centered, reg, 10, np.float64)
    ref32 = sink_ref(za, zb, centered, reg, 10, np.float32)
    got_cost, got_P = op.cost(), op.P()
    got_plan = op.plan()
    rows.add(f"{tag} cost", got_cost, ref["cost"], ref32["cost"])
    rows.add(f"{tag} P", got_P, ref["P"], ref32["P"])
    rows.add(f"{tag} p_s", op.ps(), ref["ps"][:, 0], ref32["ps"][:, 0])
    rows.add(f"{tag} p_t", op.pt(), ref["pt"][:, 0], ref32["pt"][:, 0])
    rows.add(f"{tag} plan", got_plan, ref["plan"], ref32["plan"])

    # a transport plan: uniform marginals were the constraint
    rs = np.asarray(got_plan, np.float64).sum(1)
    cs = np.asarray(got_plan, np.float64).sum(0)
    ms = max(np.abs(rs - 1.0 / n).max(), np.abs(cs - 1.0 / m).max())
    print(f"  {tag} marginals: max |row-1/n|,|col-1/m| = {ms:.3e}")
    # rows are exact to roundoff; columns carry the last p_s update's residual,
    # because the loop ends on the p_s half-step exactly as train.py:67-69 does
    assert ms < 1e-4, ms
    return za, zb, ref


def sink_lp(dev, rows):
    """5x5 square subproblem: the plan's transport cost sits above the
    assignment optimum and falls as reg falls."""
    n, m, L = 5, 5, 5
    rng = np.random.RandomState(23)
    za = rng.normal(0.0, 1.0, (n, L)).astype(np.float32)
    zb = rng.normal(0.0, 1.0, (m, L)).astype(np.float32)
    costs = {}
    print("\n5x5 square subproblem: plan transport cost vs the assignment LP")
    for reg in (0.5, 0.1):
        op = OTPlan(dev, n, m, L, reg=reg, itermax=10, centered=True)
        op.set_inputs(za, zb)
        op.run()
        C = sink_ref(za, zb, True, reg, 10, np.float64)["cost"]
        plan = np.asarray(op.plan(), np.float64)
        costs[reg] = float((C * plan).sum())
    lp = lp_opt(sink_ref(za, zb, True, 0.1, 10, np.float64)["cost"])
    print(f"  LP optimum {lp:.6f}   plan@0.5 {costs[0.5]:.6f}   "
          f"plan@0.1 {costs[0.1]:.6f}")
    assert costs[0.5] >= lp - 1e-6
    assert costs[0.1] >= lp - 1e-6
    assert costs[0.1] < costs[0.5], costs
    print("  lower reg -> lower transport cost, both above the LP bound")


# -------------------------------------------------------------------- SWD
def swd_ref(za, zb, proj, dt):
    za = np.asarray(za, dt)
    zb = np.asarray(zb, dt)
    pr = np.asarray(proj, dt)
    pza = pr @ za.T
    pzb = pr @ zb.T
    ia = np.argsort(pza, axis=1)
    ib = np.argsort(pzb, axis=1)
    sza = np.take_along_axis(pza, ia, axis=1)
    szb = np.take_along_axis(pzb, ib, axis=1)
    ds = sza - szb
    K, n = ds.shape
    value = (ds * ds).mean()
    ga = np.zeros((K, n), dt)
    gb = np.zeros((K, n), dt)
    np.put_along_axis(ga, ia, dt(2.0) * ds / dt(K * n), axis=1)
    np.put_along_axis(gb, ib, -dt(2.0) * ds / dt(K * n), axis=1)
    return {"value": value, "dza": ga.T @ pr, "dzb": gb.T @ pr,
            "sza": sza, "szb": szb}


def swd_case(rows, dev):
    n, L, K, seed = 48, 20, 500, 5
    rng = np.random.RandomState(seed)
    za = rng.normal(0.0, 1.0, (n, L)).astype(np.float32)
    zb = (rng.normal(0.0, 1.0, (n, L)) * 1.4 - 0.3).astype(np.float32)
    w = rng.normal(size=(K, L))
    proj = (w / np.sqrt((w ** 2).sum(axis=1, keepdims=True))).astype(np.float32)

    print(f"\nsliced Wasserstein: n={n} L={L} K={K}")
    sw = SlicedW(dev, n, L, K=K)
    sw.set_inputs(za, zb)
    sw.run(proj)
    ref = swd_ref(za, zb, proj, np.float64)
    ref32 = swd_ref(za, zb, proj, np.float32)
    rows.add("swd value", [sw.value()], [ref["value"]], [ref32["value"]])
    gza, gzb = sw.grads()
    rows.add("swd dz_A", gza, ref["dza"], ref32["dza"])
    rows.add("swd dz_B", gzb, ref["dzb"], ref32["dzb"])
    sza, szb = sw.sorted_rows()
    rows.add("swd sorted A", sza[:, :n], ref["sza"], ref32["sza"])
    rows.add("swd sorted B", szb[:, :n], ref["szb"], ref32["szb"])


# ------------------------------------------------------------------ joint
# The integration phase of model.py:194-263: four encoder/generator nets
# (networks.py:10-44), two discriminators, five generator losses and the two
# Adam steps. The discriminator halves reuse ``fwd``/``gan_ref``/``bwd_ref``/
# ``adam_all`` above -- they are the same functions, written from the same
# lines -- so what is new here is the E/G forward and backward and the order
# the gradients are summed in.
def dnorm(X, dt):
    """``F.normalize(x, p=2, dim=1)``, whose eps is 1e-12."""
    X = np.asarray(X, dt)
    return X / np.maximum(np.sqrt((X * X).sum(1, keepdims=True)), dt(1e-12))


def cos_loss(X, Y, dt):
    """model.py:234-236: ``(1 - sum(u * v, 1)).mean()``, per row then mean."""
    return (dt(1.0) - (dnorm(X, dt) * dnorm(Y, dt)).sum(1)).mean()


def cos_grad(X, Y, dt):
    """d/dX of ``cos_loss``."""
    X = np.asarray(X, dt)
    Y = np.asarray(Y, dt)
    nx = np.maximum(np.sqrt((X * X).sum(1, keepdims=True)), dt(1e-12))
    ny = np.maximum(np.sqrt((Y * Y).sum(1, keepdims=True)), dt(1e-12))
    u, v = X / nx, Y / ny
    cs = (u * v).sum(1, keepdims=True)
    return -(v - cs * u) / nx / dt(X.shape[0])


def mlp_fwd(X, P, dt):
    """networks.py:23-26 (encoder) and 41-44 (generator)."""
    X = np.asarray(X, dt)
    pre1 = X @ P["W1"].T + P["b1"]
    h1 = np.maximum(pre1, dt(0.0))
    return {"pre1": pre1, "h1": h1, "out": h1 @ P["W2"].T + P["b2"]}


def mlp_bwd(X, P, F, dO, dt):
    """Backward of one E or G net: parameter gradients and dL/dX."""
    X = np.asarray(X, dt)
    dO = np.asarray(dO, dt)
    dh1 = dO @ P["W2"]
    dpre1 = dh1 * (F["pre1"] > 0)
    return {"gW2": dO.T @ F["h1"], "gb2": dO.sum(0),
            "gW1": dpre1.T @ X, "gb1": dpre1.sum(0),
            "dX": dpre1 @ P["W1"]}


def mask50(s, dt):
    """``torch.clamp(score, -50, 50)``'s backward: 1 inside, 0 outside."""
    s = np.asarray(s, dt)
    return (s >= -dt(50.0)) & (s <= dt(50.0))


def d_update(Xr, Xf, Pd, dt, margin, lr):
    """loss_D for one discriminator: forward, both halves, backward, Adam.

    Two inputs of one D is exactly ``loss_D_A``/``loss_D_B`` (model.py:215-225),
    and the parameter gradients accumulate from both.
    """
    Fr, Ff = fwd(Xr, Pd, dt), fwd(Xf, Pd, dt)
    yr, dzr = gan_ref(Fr["z"], -1, margin, dt)
    yf, dzf = gan_ref(Ff["z"], +1, margin, dt)
    Br = bwd_ref(Xr, Pd, Fr, dzr * mask50(Fr["s"], dt), dt)
    Bf = bwd_ref(Xf, Pd, Ff, dzf * mask50(Ff["s"], dt), dt)
    G = {k: Br["g" + k] + Bf["g" + k] for k in Pd}
    return {"loss": float((yr + yf).mean()), "grad": G,
            "post": adam_all(Pd, G, dt, 1, lr)}


def d_gen(Xf, Pd, dt, margin):
    """model.py:252-258: the generator's half, against the *stepped* D."""
    F = fwd(Xf, Pd, dt)
    y, dz = gan_ref(F["z"], -1, margin, dt)
    b = bwd_ref(Xf, Pd, F, dz * mask50(F["s"], dt), dt)
    return {"sum": float(y.sum()), "dx": b["dx"]}


def joint_ref(xA, xB, proj, init, dinit, lam, dt, margin=True, lr=1e-3):
    """One iteration of model.py:194-263, in ``dt``."""
    xA = np.asarray(xA, dt)
    xB = np.asarray(xB, dt)
    n, d = xA.shape
    L = len(init["EA"]["b2"])
    P = {k: {p: np.asarray(v, dt) for p, v in init[k].items()}
         for k in ("EA", "EB", "GA", "GB")}
    D0 = {k: {p: np.asarray(v, dt) for p, v in dinit[k].items()}
          for k in ("DA", "DB")}
    # -- model.py:200-209, in the loop's own order ----------------------
    FAz, FBz = mlp_fwd(xA, P["EA"], dt), mlp_fwd(xB, P["EB"], dt)
    zA, zB = FAz["out"], FBz["out"]
    GBa, GAb = mlp_fwd(zA, P["GB"], dt), mlp_fwd(zB, P["GA"], dt)
    xAtoB, xBtoA = GBa["out"], GAb["out"]
    GAr, GBr = mlp_fwd(zA, P["GA"], dt), mlp_fwd(zB, P["GB"], dt)
    xArecon, xBrecon = GAr["out"], GBr["out"]
    FBab, EAb = mlp_fwd(xAtoB, P["EB"], dt), mlp_fwd(xBtoA, P["EA"], dt)
    zAtoB, zBtoA = FBab["out"], EAb["out"]

    # -- model.py:211-228: loss_D, backward, optimizer_D.step -----------
    dA = d_update(xA, xBtoA, D0["DA"], dt, margin, lr)
    dB = d_update(xB, xAtoB, D0["DB"], dt, margin, lr)

    # -- model.py:251-258, against the updated discriminators -----------
    gA = d_gen(xBtoA, dA["post"], dt, margin)
    gB = d_gen(xAtoB, dB["post"], dt, margin)

    # -- model.py:230-242: the five terms -------------------------------
    nd, nl = n * d, n * L
    dae_a = (xArecon - xA) * dt(2.0) / dt(nd)
    dae_b = (xBrecon - xB) * dt(2.0) / dt(nd)
    dla_a = (zAtoB - zA) * dt(2.0) / dt(nl)
    dla_b = (zBtoA - zB) * dt(2.0) / dt(nl)
    sw = swd_ref(zA, zB, proj, dt)
    loss = {"D_A": dA["loss"], "D_B": dB["loss"],
            "GAN": (gA["sum"] + gB["sum"]) / n,
            "AE": float(((xArecon - xA) ** 2).mean()
                        + ((xBrecon - xB) ** 2).mean()),
            "cos": float(cos_loss(xAtoB, xA, dt) + cos_loss(xBtoA, xB, dt)),
            "LA": float(((zA - zAtoB) ** 2).mean()
                        + ((zB - zBtoA) ** 2).mean()),
            "SWD": float(sw["value"])}
    loss["D"] = loss["D_A"] + loss["D_B"]
    loss["G"] = (dt(lam["gan"]) * loss["GAN"] + dt(lam["cos"]) * loss["cos"]
                 + dt(lam["ae"]) * loss["AE"] + dt(lam["la"]) * loss["LA"]
                 + dt(lam["swd"]) * loss["SWD"])

    # -- model.py:260-263: one backward into four nets ------------------
    # the two latents first: loss_LA's identity path, then the SWD term
    dzA = -dt(lam["la"]) * dla_a + dt(lam["swd"]) * sw["dza"]
    dzB = -dt(lam["la"]) * dla_b + dt(lam["swd"]) * sw["dzb"]
    # E_A/E_B on their x_BtoA/x_AtoB call: one more term of the fakes'
    # gradient, and their own parameter gradients
    EBab = mlp_bwd(xAtoB, P["EB"], FBab, dt(lam["la"]) * dla_a, dt)
    EAb_ = mlp_bwd(xBtoA, P["EA"], EAb, dt(lam["la"]) * dla_b, dt)
    dxAtoB = (dt(lam["gan"]) * gB["dx"]
              + dt(lam["cos"]) * cos_grad(xAtoB, xA, dt) + EBab["dX"])
    dxBtoA = (dt(lam["gan"]) * gA["dx"]
              + dt(lam["cos"]) * cos_grad(xBtoA, xB, dt) + EAb_["dX"])
    # the generators, on the completed fake gradients
    GAr_ = mlp_bwd(zA, P["GA"], GAr, dt(lam["ae"]) * dae_a, dt)
    GAbt = mlp_bwd(zB, P["GA"], GAb, dxBtoA, dt)
    GBab = mlp_bwd(zA, P["GB"], GBa, dxAtoB, dt)
    GBr_ = mlp_bwd(zB, P["GB"], GBr, dt(lam["ae"]) * dae_b, dt)
    dzA = dzA + GAr_["dX"] + GBab["dX"]
    dzB = dzB + GAbt["dX"] + GBr_["dX"]
    # and the encoders on the summed latents
    EAz = mlp_bwd(xA, P["EA"], FAz, dzA, dt)
    EBz = mlp_bwd(xB, P["EB"], FBz, dzB, dt)

    G = {"EA": {k: EAb_[k] + EAz[k] for k in ("gW1", "gb1", "gW2", "gb2")},
         "EB": {k: EBab[k] + EBz[k] for k in ("gW1", "gb1", "gW2", "gb2")},
         "GA": {k: GAr_[k] + GAbt[k] for k in ("gW1", "gb1", "gW2", "gb2")},
         "GB": {k: GBab[k] + GBr_[k] for k in ("gW1", "gb1", "gW2", "gb2")}}
    upd, dlt = {}, {}
    for k, g in G.items():
        gg = {p: g["g" + p] for p in ("W1", "b1", "W2", "b2")}
        upd[k] = adam_all(P[k], gg, dt, 1, lr)
        dlt[k] = {p: upd[k][p] - P[k][p] for p in P[k]}
    return {"fwd": {"zA": zA, "zB": zB, "xAtoB": xAtoB, "xBtoA": xBtoA,
                    "xArecon": xArecon, "xBrecon": xBrecon,
                    "zAtoB": zAtoB, "zBtoA": zBtoA},
            "loss": loss, "grad": G, "delta": dlt,
            "dgrad": {"DA": dA["grad"], "DB": dB["grad"]},
            "ddelta": {"DA": {k: dA["post"][k] - D0["DA"][k] for k in D0["DA"]},
                       "DB": {k: dB["post"][k] - D0["DB"][k] for k in D0["DB"]}}}


def joint_case(rows, dev, reg="mg"):
    n, d, L, K, seed = 48, 20, 20, 500, 5
    rng = np.random.RandomState(seed + 2)
    # 5x the unit scale: at the initial weights that puts a third of the score
    # rows outside the +-5 margin while no row reaches the +-50 clamp, so the
    # margin's zero-gradient branch is exercised on both inputs of both Ds
    xA = (rng.normal(0.0, 1.0, (n, d)) * 5.0).astype(np.float32)
    xB = ((rng.normal(0.0, 1.0, (n, d)) * 1.3 + 0.4) * 5.0).astype(np.float32)
    w = rng.normal(size=(K, L))
    proj = (w / np.sqrt((w ** 2).sum(axis=1, keepdims=True))).astype(np.float32)

    margin = reg == "mg"
    js = JointStep(dev, n, d=d, L=L, seed=seed, K=K)
    print(f"\njoint step, {'post-warm-up (margin 5)' if margin else 'warm-up'}: "
          f"n={n} d={d} L={L} K={K}, weights "
          + ", ".join(f"{k}={v:g}" for k, v in js.lam.items()))
    js.set_inputs(xA, xB)
    got = js.step(reg, proj=proj)
    init, dinit = js.init(), {"DA": js.DA.init, "DB": js.DB.init}
    ref = joint_ref(xA, xB, proj, init, dinit, js.lam, np.float64, margin,
                    js.lr)
    ref32 = joint_ref(xA, xB, proj, init, dinit, js.lam, np.float32, margin,
                      js.lr)

    # -- how much of the score range each branch covers ------------------
    for D, nm in ((js.DA, "D_A"), (js.DB, "D_B")):
        for p, which in (("r", "real"), ("f", "fake")):
            s = np.abs(np.asarray(D.read(p + "s", (n, 1)), np.float64))
            print(f"  {nm} {which:<5} |s| > 5 on {int((s > 5).sum()):2d}/{n} "
                  f"rows, max |s| {s.max():5.2f}")
            # both sides of the margin's switch, on both inputs of both Ds
            assert (s > 5).any() and (s <= 5).any(), (nm, which)

    # -- the generator-side forwards ------------------------------------
    for nm, want in ref["fwd"].items():
        rows.add(f"fwd {nm}", js.read(nm, want.shape), want, ref32["fwd"][nm])

    # -- every loss ------------------------------------------------------
    for nm in ("D_A", "D_B", "D", "GAN", "AE", "cos", "LA", "SWD", "G"):
        rows.add(f"loss {nm}", [got[nm]], [ref["loss"][nm]],
                 [ref32["loss"][nm]])

    # -- generator gradients, discriminator gradients --------------------
    g = js.grads()
    dg = {"DA": js.DA.grads(), "DB": js.DB.grads()}
    for mod in ("EA", "EB", "GA", "GB"):
        for k in ("W1", "b1", "W2", "b2"):
            rows.add(f"grad {mod} {k}", g[mod][k], ref["grad"][mod]["g" + k],
                     ref32["grad"][mod]["g" + k])
    for mod in ("DA", "DB"):
        for k in ("W1", "b1", "W2", "b2", "W3", "b3"):
            rows.add(f"dgrad {mod} {k}", dg[mod][k], ref["dgrad"][mod][k],
                     ref32["dgrad"][mod][k])

    # -- one update: the *deltas*, not the parameters --------------------
    # (the parameters carry float32's own rounding of ``w - w_new``; the
    # delta is what Adam decided, and it is 1e-3 wide against a 0.1 weight)
    par = js.params()
    for mod in ("EA", "EB", "GA", "GB"):
        for k in ("W1", "b1", "W2", "b2"):
            rows.add(f"delta {mod} {k}", par[mod][k] - init[mod][k],
                     ref["delta"][mod][k], ref32["delta"][mod][k])
    for mod, D in (("DA", js.DA), ("DB", js.DB)):
        post = D.params()
        for k in ("W1", "b1", "W2", "b2", "W3", "b3"):
            rows.add(f"ddelta {mod} {k}", post[k] - dinit[mod][k],
                     ref["ddelta"][mod][k], ref32["ddelta"][mod][k])

    # -- two witnesses, not another evaluation of the same derivation ----
    # (1) the cosine term's normaliser: F.normalize clamps at 1e-12 while the
    #     shared cosg kernel clamps at 1e-8, so the identity only holds away
    #     from a collapsed row. Every row's norm is asserted to be far above it.
    nn = [float(np.sqrt((np.asarray(js.read(nm, (n, L)), np.float64) ** 2)
                        .sum(1)).min())
          for nm in ("xAtoB", "xBtoA")]
    print(f"  smallest generator-output row norm {min(nn):.3e} "
          f"(both cosine epsilons are inactive above 1e-6)")
    assert min(nn) > 1e-6, nn
    # (2) the GAN term's share of the generator gradient: the reference with
    #     lamGAN = 0, so a port that dropped the term would not be hidden
    #     behind loss_AE/loss_LA's much larger magnitudes
    flat = lambda d: np.concatenate([np.ravel(d[m]["g" + k]) for m in
                                     ("EA", "EB", "GA", "GB")
                                     for k in ("W1", "b1", "W2", "b2")])
    lam0 = dict(js.lam, gan=0.0)
    nog = joint_ref(xA, xB, proj, init, dinit, lam0, np.float64, margin, js.lr)
    share = relerr(flat(ref["grad"]), flat(nog["grad"]))
    print(f"  GAN share of the generator gradient "
          f"(lamGAN 1 -> 0): {share:.3e}")
    assert share > 1e-3, share


# ------------------------------------------------------------------- main
def main():
    t0 = time.perf_counter()
    dev = Device()
    print("adapter:", dev.adapter.info.get("device"))
    rows = Rows()

    disc_case(rows, dev)
    sink_case(rows, dev, 48, 48, 20, 0.1, True, "correlation")
    sink_case(rows, dev, 48, 48, 20, 0.1, False, "cosine")
    sink_lp(dev, rows)
    swd_case(rows, dev)
    joint_case(rows, dev, "mg")
    joint_case(rows, dev, "wu")

    worst = rows.worst
    print(f"\ncheck took {time.perf_counter() - t0:.1f} s")
    print(f"\nWORST OVERALL {worst:.2f}x its bar  "
          f"{'PASS' if worst < 1.0 else 'FAIL'}")
    return worst


if __name__ == "__main__":
    sys.exit(0 if main() < 1.0 else 1)
