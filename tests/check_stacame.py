"""stacame's acceptance test: the RBF-kernel MMD and the discriminator against
an independent float64 numpy reference.

The reference is written from ``STACAME/STACAME.py``, not from ``stacame.py``:
``RBF.forward`` (five bandwidths ``2**(k-2)``, bandwidth =
``sum(d2)/(N**2 - N)`` read through ``.data``), ``MMDLoss.forward`` (three block
means), and ``MultiClassDiscriminator.forward`` with ``F.cross_entropy``'s mean.

Four witnesses, because each catches something the others cannot:

* the *same* reference evaluated in float32 measures the floor every bar is set
  from (32x that floor, never below 2e-6), so the bar is fixed before the GPU
  result is looked at;
* central differences of the reference's value in float64 along three random
  directions -- the one witness that is not another evaluation of the same
  derivation. The bandwidth is frozen at the base point for the difference
  quotient, because that is the function upstream's autograd differentiates
  (``L2_distances.data``): the derivative through the bandwidth is dropped
  upstream, and a witness that kept it would be differentiating something else;
* the mm form of d2 against the direct form, both on the device, at the small
  shape where the direct form is cheap: the port's d2 is a difference of two
  big positive numbers, and the cross-check says that difference still is the
  squared distance;
* the discriminator at 64 rows and at 2048, the real batch, so the GEMM
  layouts (dW is TN, dz is NN) are exercised at a size where the tiling takes
  several k-rounds.

Every strided kernel this module adds is watched: the check intercepts
``Device.dispatch`` and asserts the uniform slot each kernel keeps its grid
stride in is non-zero. A zero stride leaves `i` where it is and the queue stops
without an error.
"""
import sys
import time

import numpy as np

from statools.kernels.core import Device
from statools.kernels.stacame import STRIDE_SLOT, Discriminator, MMD

MULTS = np.array([0.25, 0.5, 1.0, 2.0, 4.0])


# ----------------------------------------------------------------- reference
def mmd_reference(X, Y, dt=np.float64):
    """Upstream's value and its gradient: value, dX, dY, bandwidth, d2, raw."""
    n, m = X.shape[0], Y.shape[0]
    N = n + m
    Z = np.vstack([np.asarray(X, dt), np.asarray(Y, dt)])
    nr = (Z * Z).sum(1)
    raw = nr[:, None] + nr[None, :] - 2.0 * (Z @ Z.T)
    mask = raw > 0.0
    np.maximum(raw, 0.0, out=raw)
    d2 = raw
    bw = d2.sum() / dt(N * N - N)
    sxx = sxy = syy = 0.0
    G = np.zeros((N, N), dt)
    for mu in MULTS:
        e = np.exp(-d2 / (bw * dt(mu)))
        sxx += e[:n, :n].sum()
        sxy += e[:n, n:].sum()
        syy += e[n:, n:].sum()
        G += e / (bw * dt(mu))
    value = (sxx / dt(n * n) - 2.0 * sxy / dt(n * m) + syy / dt(m * m))
    # the gradient's coefficients, from the derivation in stacame.py: both
    # endpoints of a same-block pair move (4), only one of a cross pair (2);
    # the clamp passes no gradient where it fired, as torch's clamp does not
    G[:n, :n] *= -4.0 / dt(n * n)
    G[:n, n:] *= 4.0 / dt(n * m)
    G[n:, :n] *= 4.0 / dt(n * m)
    G[n:, n:] *= -4.0 / dt(m * m)
    G *= mask
    gz = G.sum(1)[:, None] * Z - G @ Z
    return value, gz[:n], gz[n:], bw, d2


def mmd_value_frozen(X, Y, bw):
    """The value with the bandwidth held: what autograd sees as the variable."""
    n = X.shape[0]
    Z = np.vstack([X, Y])
    nr = (Z * Z).sum(1)
    d2 = np.maximum(nr[:, None] + nr[None, :] - 2.0 * (Z @ Z.T), 0.0)
    s = np.zeros_like(d2)
    for mu in MULTS:
        s += np.exp(-d2 / (bw * mu))
    return (s[:n, :n].mean() - 2.0 * s[:n, n:].mean() + s[n:, n:].mean())


def d2_direct(Z):
    """Squared distances by the difference vectors instead of the norms."""
    Z = np.asarray(Z)
    out = np.empty((Z.shape[0], Z.shape[0]))
    for i in range(Z.shape[0]):
        e = Z[i][None, :] - Z
        out[i] = (e * e).sum(1)
    return out


def disc_reference(x, init, y, dt=np.float64):
    """``MultiClassDiscriminator`` plus ``F.cross_entropy``'s mean and backward."""
    W1, b1, W3, b3 = (np.asarray(init[k], dt) for k in ("W1", "b1", "W3", "b3"))
    x = np.asarray(x, dt)
    n = x.shape[0]
    pre1 = x @ W1.T + b1
    h = np.maximum(pre1, 0.0)
    logits = h @ W3.T + b3
    mx = logits.max(1, keepdims=True)
    lse = mx[:, 0] + np.log(np.exp(logits - mx).sum(1))
    rows = np.arange(n)
    loss = (lse - logits[rows, y]).mean()
    dl = np.exp(logits - lse[:, None])
    dl[rows, y] -= 1.0
    dl /= dt(n)
    dh = dl @ W3
    dpre = dh * (pre1 > 0.0)
    return {"logits": logits, "loss": loss, "W1": dpre.T @ x,
            "b1": dpre.sum(0), "W3": dl.T @ h, "b3": dl.sum(0), "dz": dpre @ W1}


# ------------------------------------------------------------------- measures
def relerr(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    s = np.linalg.norm(b)
    return np.linalg.norm(a - b) / s if s > 0 else np.linalg.norm(a - b)


def bar_for(floor):
    """32x the measured float32 floor, never below 2e-6."""
    return max(32.0 * floor, 2e-6)


class Rows:
    def __init__(self):
        self.worst = 0.0

    def add(self, label, got, want, floor_ref, unit=""):
        d = relerr(got, want)
        floor = relerr(floor_ref, want)
        bar = bar_for(floor)
        self.worst = max(self.worst, d / bar)
        print(f"  {label:<26} {d:9.2e}  floor {floor:8.1e}  bar {bar:8.1e}  "
              f"{'ok' if d < bar else 'FAIL'}{unit}", flush=True)
        return d


class StrideSpy:
    """Fail the run if a strided kernel is ever given a zero stride."""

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


# ---------------------------------------------------------------------- cases
def mmd_case(rows, dev, n, m, d, seed, label):
    rng = np.random.RandomState(seed)
    X = rng.normal(0.0, 1.0, (n, d)).astype(np.float32)
    Y = (rng.normal(0.0, 1.0, (m, d)) * 1.3 + 0.6).astype(np.float32)
    print(f"\nMMD {label}: n={n} m={m} d={d}, N={n + m}")
    mm = MMD(dev, n, m, d)
    mm.set_inputs(X, Y)
    mm.run()
    got_v, (got_x, got_y) = mm.value(), mm.grads()
    bw_dev = mm.bandwidth()

    want_v, want_x, want_y, bw, d2 = mmd_reference(X, Y)
    f_v, f_x, f_y, _, _ = mmd_reference(X, Y, np.float32)
    print(f"  value {got_v:+.8e}   ref {want_v:+.8e}   "
          f"bandwidth wgpu {bw_dev:.8e} ref {bw:.8e}")
    rows.add("mmd value", got_v, want_v, f_v)
    rows.add("dmmd/dX", got_x, want_x, f_x)
    rows.add("dmmd/dY", got_y, want_y, f_y)
    rel_bw = abs(bw_dev - bw) / bw
    print(f"  {'bandwidth':<26} {rel_bw:9.2e}  (divides every kernel's scale)")

    # the mm form against the direct form of the same distances, on the device
    dmm = mm.pairwise()
    ddir = mm.pairwise(direct=True)
    Z64 = np.vstack([X, Y]).astype(np.float64)
    f_mm = mmd_reference(X, Y, np.float32)[4]          # float32 mm form
    f_dir = d2_direct(np.vstack([X, Y]))               # float32 direct form
    d_dir = d2_direct(Z64)                             # and the reference's
    floor = relerr(f_mm, d2) + relerr(f_dir, d_dir)
    d = relerr(ddir, dmm)
    bar = bar_for(floor)
    rows.worst = max(rows.worst, d / bar)
    print(f"  {'d2 mm vs direct (dev)':<26} {d:9.2e}  floor {floor:8.1e}  "
          f"bar {bar:8.1e}  {'ok' if d < bar else 'FAIL'}")
    return mm, X.astype(np.float64), Y.astype(np.float64), want_x, want_y, bw


def witness(rows, X, Y, gx, gy, bw, seed=5):
    """Central differences in float64 along three random directions."""
    print("\ncentral differences (float64, bandwidth frozen at the base point)")
    rng = np.random.RandomState(seed)
    h = 1e-5
    for i in range(3):
        Dx = rng.normal(size=X.shape)
        Dy = rng.normal(size=Y.shape)

        def value(t, Dx=Dx, Dy=Dy):
            return mmd_value_frozen(X + t * Dx, Y + t * Dy, bw)

        fd = (value(h) - value(-h)) / (2.0 * h)
        fd2 = (value(0.5 * h) - value(-0.5 * h)) / h      # h against h/2
        an = float((gx * Dx).sum() + (gy * Dy).sum())
        # the Cauchy-Schwarz bound on |an|: well conditioned even if the
        # random direction happens to be nearly orthogonal to the gradient
        scale = (np.linalg.norm(gx) * np.linalg.norm(Dx)
                 + np.linalg.norm(gy) * np.linalg.norm(Dy))
        d = abs(an - fd2) / scale
        floor = abs(fd - fd2) / scale          # the difference quotient's own
        bar = max(32.0 * floor, 1e-6)          # step-size residual, measured
        rows.worst = max(rows.worst, d / bar)
        print(f"  direction {i}  {d:9.2e}  floor {floor:8.1e}  "
              f"bar {bar:8.1e}  {'ok' if d < bar else 'FAIL'}   "
              f"(dL/ds {an:+.6e}  fd {fd2:+.6e})")


def adam_step(w, g, m, v, t, lr, wd, dt=np.float64):
    """torch.optim.Adam with L2 weight decay folded into the gradient."""
    gp = np.asarray(g, dt) + dt(wd) * np.asarray(w, dt)
    m = dt(0.9) * m + dt(0.1) * gp
    v = dt(0.999) * v + dt(0.001) * gp * gp
    w = (np.asarray(w, dt)
         - dt(lr) * (m / (1.0 - dt(0.9) ** t))
         / (np.sqrt(v / (1.0 - dt(0.999) ** t)) + dt(1e-8)))
    return w, m, v


def disc_case(rows, dev, n, n_in, n_class, seed, xin=None):
    rng = np.random.RandomState(seed)
    x = rng.normal(size=(n, n_in)).astype(np.float32)
    y = rng.randint(0, n_class, n).astype(np.uint32)
    print(f"\ndiscriminator: n={n} n_in={n_in} n_class={n_class}"
          + (f", reading {xin} in place" if xin else ""))
    if xin is not None:
        # the trainer's path: the embedding is the generator's live buffer
        dev.register({xin: dev.up(x)})
    d = Discriminator(dev, n, n_in, y, n_class=n_class, seed=seed, xin=xin)
    assert d.init["W1"].shape == (256, n_in), d.init["W1"].shape
    assert d.init["W3"].shape == (n_class, 256), d.init["W3"].shape
    assert (np.abs(d.init["W1"]).max() < 0.6), "normal(0, 0.1) init"
    if xin is None:
        d.set_input(x)
    d.step(update=False)
    got = d.grads()
    got["logits"] = d.logits()
    got["loss"] = d.loss()
    got["dz"] = d.input_grad()

    want = disc_reference(x, d.init, y)
    floor = disc_reference(x, d.init, y, np.float32)
    for k in ("logits", "loss", "W1", "b1", "W3", "b3", "dz"):
        rows.add(f"disc {k}", got[k], want[k], floor[k])

    # the step itself: two Adam updates driven by the gradients the device
    # just computed, against torch's rule. Both the float64 reference and its
    # float32 twin start from the same weights and see the same gradients, so
    # the float32 twin *is* this row's floor. t=1 reduces to a sign step; the
    # second step is the one that exercises the bias correction.
    state = {dt: {k: (d.init[k].astype(dt), np.zeros(d.init[k].shape, dt),
                     np.zeros(d.init[k].shape, dt))
                  for k in d.init}
             for dt in (np.float64, np.float32)}
    for t in (1, 2):
        d.step(update=True)
        g_dev = d.grads()
        after = d.params()
        for dt in (np.float64, np.float32):
            for k in d.init:
                w, m, v = state[dt][k]
                state[dt][k] = adam_step(w, g_dev[k], m, v, t, d.lr, d.wd, dt)
        for k in d.init:
            rows.add(f"adam t={t} {k}", after[k], state[np.float64][k][0],
                     state[np.float32][k][0])
    return d


def main():
    t_start = time.perf_counter()
    dev = Device()
    print("adapter:", dev.adapter.info.get("device"))
    spy = StrideSpy(dev)
    dev.dispatch = spy
    rows = Rows()

    _, X, Y, gx, gy, bw = mmd_case(rows, dev, 64, 64, 8, seed=3,
                                   label="small")
    witness(rows, X, Y, gx, gy, bw)
    # n != m: the two blocks' coefficients (1/n^2, 1/m^2) and the cross term's
    # 4/(nm) are separate uniform slots, and a square shape cannot tell them
    # apart. The trainer always draws equal blocks; the class does not assume it.
    mmd_case(rows, dev, 48, 80, 5, seed=4, label="unequal blocks")

    big, _, _, _, _, _ = mmd_case(rows, dev, 2048, 2048, 30, seed=11,
                                  label="real shape, mm form")
    # one call at the real shape, best of five, with a sync
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        big.run()
        dev.queue.read_buffer(big.b["vsum"], 0, 4)
        times.append(time.perf_counter() - t0)
    print(f"\nMMD 2048x2048x30, one call, best of 5 with a sync: "
          f"{min(times) * 1e3:.2f} ms   (worst {max(times) * 1e3:.2f} ms)")

    disc_case(rows, dev, 64, 30, 5, seed=7, xin="stacame_probe_z")
    disc_case(rows, dev, 2048, 30, 5, seed=8)

    print("\nstrided dispatches observed (grid stride non-zero in every one)")
    print("  " + "  ".join(f"{k}x{v}" for k, v in sorted(spy.seen.items())))
    assert set(spy.seen) >= {"mmd_pair", "mmd_d2", "mmd_bw", "mmd_cat",
                             "mmd_split", "act", "actg", "bias"}, spy.seen

    worst = rows.worst
    print(f"\ncheck took {time.perf_counter() - t_start:.1f} s")
    print(f"\nWORST OVERALL {worst:.2f}x its bar  "
          f"{'PASS' if worst < 1.0 else 'FAIL'}")
    return worst


if __name__ == "__main__":
    sys.exit(0 if main() < 1.0 else 1)
