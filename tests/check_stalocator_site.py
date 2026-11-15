"""stalocator's localization half against a float64 transcription.

The reference is written from the vendored text, never by importing torch:

* ``encoder_site``/``decoder_site`` (networks.py:67-130): four
  ``Linear -> BatchNorm1d -> ReLU`` layers, then a linear head. ``nn.Linear``
  initialises ``U(-1/sqrt(fan_in), 1/sqrt(fan_in))``; ``BatchNorm1d`` starts at
  gamma 1 / beta 0 and normalises by the **biased** batch variance with
  eps 1e-5 (the unbiased variance only feeds the running estimate, which this
  port does not keep);
* ``loss1 = nn.L1Loss()`` / ``loss2 = nn.MSELoss()`` (train.py:13-14), both
  means, and model.py:268-271: ``loss_lat = L1(m, c) + 0.1*SWD``,
  ``loss_rec = MSE(rec, z) + 0.1*L1(rec, z)``,
  ``loss_S = lambdalat*loss_lat + lambdarec*loss_rec``;
* ``sliced_wasserstein_distance`` (train.py:75-138) with explicit projections
  and the gradient routed through both sorts' permutations;
* one Adam step (model.py:173, lr 1e-3, weight_decay 0) shared by E_s and D_s.

The batch-norm backward is the part worth writing twice: the mean and variance
are functions of the batch, so ``dx`` carries the two correction terms
(``sum_j dxh_j`` and ``sum_j dxh_j xh_j``), not just ``gamma*dy/sigma``.

Bars follow ``check_stalocator``: 32x the same reference re-run in float32,
never below 2e-6.
"""
import sys

import numpy as np

from statools.kernels.core import Device
from statools.kernels.stalocator import SITE_DEC, SITE_ENC, SiteStep

L, C, N, K = 20, 2, 64, 500
LAM_LAT, LAM_REC, W_SWD, W_L1 = 10.0, 0.1, 0.1, 0.1
LR, EPS = 1e-3, 1e-5


def relerr(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    nb = np.linalg.norm(b)
    return float(np.linalg.norm(a - b) / (nb if nb > 0 else 1.0))


class Rows:
    def __init__(self):
        self.worst = 0.0
        self.fails = []

    def add(self, label, got, want, floor_ref):
        want = np.asarray(want, np.float64)
        d = relerr(got, want)
        bar = max(32.0 * relerr(floor_ref, want), 2e-6)
        self.worst = max(self.worst, d / bar)
        ok = d < bar
        if not ok:
            self.fails.append(label)
        print(f"  {label:<28} {d:9.2e}  bar {bar:8.1e}  "
              f"{'ok' if ok else 'FAIL'}", flush=True)
        return d


# ------------------------------------------------------------- reference
def forward(x, params, hidden, dt):
    caches, h = [], x
    for i, p in enumerate(params):
        pre = h @ p["W"].astype(dt) + p["b"].astype(dt)
        if i < hidden:
            mu = pre.mean(axis=0)
            var = pre.var(axis=0)
            inv = 1.0 / np.sqrt(var + dt(EPS))
            xh = (pre - mu) * inv
            y = p["gamma"].astype(dt) * xh + p["beta"].astype(dt)
            caches.append({"x": h, "pre": pre, "y": y, "xh": xh, "inv": inv})
            h = np.maximum(y, 0.0)
        else:
            caches.append({"x": h, "pre": pre, "y": None, "xh": None,
                           "inv": None})
            h = pre
    return h, caches


def backward(dout, params, caches, hidden, dt):
    grads = [{} for _ in params]
    dh = dout
    for i in reversed(range(len(params))):
        c = caches[i]
        if i < hidden:
            dy = dh * (c["y"] > 0)
            dxh = dy * params[i]["gamma"].astype(dt)
            dpre = c["inv"] * (dxh - dxh.mean(axis=0)
                               - c["xh"] * (dxh * c["xh"]).mean(axis=0))
            grads[i]["gamma"] = (dy * c["xh"]).sum(axis=0)
            grads[i]["beta"] = dy.sum(axis=0)
        else:
            dpre = dh
            grads[i]["gamma"] = grads[i]["beta"] = None
        grads[i]["W"] = c["x"].T @ dpre
        grads[i]["b"] = dpre.sum(axis=0)
        dh = dpre @ params[i]["W"].astype(dt).T
    return dh, grads


def swd(m, c, proj, dt):
    """mean squared sorted-projection difference, and d/dm through the sort."""
    pz = proj.astype(dt) @ m.T          # (K, N): one row per projection
    pc = proj.astype(dt) @ c.T
    order = np.argsort(pz, axis=1)
    sm = np.take_along_axis(pz, order, axis=1)
    sc = np.take_along_axis(pc, np.argsort(pc, axis=1), axis=1)
    diff = sm - sc
    value = float((diff ** 2).mean())
    d_sorted = dt(2.0) * diff / dt(K * N)
    dpz = np.empty_like(d_sorted)
    np.put_along_axis(dpz, order, d_sorted, axis=1)
    return value, dpz.T @ proj.astype(dt)


def run_reference(z, c, proj, enc_p, dec_p, dt):
    """Forward, all five losses, every gradient, and one Adam delta."""
    z, c = z.astype(dt), c.astype(dt)
    m, mc = forward(z, enc_p, len(SITE_ENC), dt)
    rec, rc = forward(m, dec_p, len(SITE_DEC), dt)
    swd_val, dm_swd = swd(m, c, proj, dt)
    l1_lat = np.abs(m - c).mean()
    mse = ((rec - z) ** 2).mean()
    l1_rec = np.abs(rec - z).mean()
    losses = {"L1_lat": l1_lat, "SWD": swd_val, "MSE": mse, "L1_rec": l1_rec}
    losses["lat"] = l1_lat + dt(W_SWD) * swd_val
    losses["rec"] = mse + dt(W_L1) * l1_rec
    losses["S"] = dt(LAM_LAT) * losses["lat"] + dt(LAM_REC) * losses["rec"]
    dm = (dt(LAM_LAT) * np.sign(m - c) / dt(N * C)
          + dt(LAM_LAT) * dt(W_SWD) * dm_swd)
    drec = dt(LAM_REC) * (dt(2.0) * (rec - z) / dt(N * L)
                          + dt(W_L1) * np.sign(rec - z) / dt(N * L))
    _, g_dec = backward(drec, dec_p, rc, len(SITE_DEC), dt)
    _, g_enc = backward(dm, enc_p, mc, len(SITE_ENC), dt)
    return {"m": m, "rec": rec, "losses": losses,
            "g": {"ES": g_enc, "DS": g_dec}}


def adam_delta(grad, par, dt=np.float64, lr=LR):
    """Adam's first step from zero state, as the delta ``(w + step) - w``.

    The subtraction is the point: ``step`` is ~1e-3 while ``w`` is order 1, so
    in float32 the delta carries the cancellation of the two, ~5e-5 relative.
    A closed form that skips it understates the floor by two orders of
    magnitude and fails a correct port.
    """
    c1, c2, eps = dt(1 - 0.9), dt(1 - 0.999), dt(1e-8)
    g = np.asarray(grad, dt)
    step = -dt(lr) * (dt(0.1) * g / c1) / (np.sqrt(dt(0.001) * g * g / c2)
                                           + eps)
    w = np.asarray(par, dt)
    return (w + step) - w


def main():
    rng = np.random.RandomState(0)
    z = rng.normal(size=(N, L))
    c = rng.normal(size=(N, C)) * 0.5
    proj = rng.normal(size=(K, C))
    proj = proj / np.sqrt((proj ** 2).sum(axis=1, keepdims=True))

    ss = SiteStep(Device(), N, L=L, n_coord=C, seed=0, K=K,
                  lambdalat=LAM_LAT, lambdarec=LAM_REC)
    before = _params(ss)
    enc_p = _stack_params(before, ss.ES)
    dec_p = _stack_params(before, ss.DS)

    ss.set_inputs(z, c)
    loss = ss.step(proj=proj)
    after = _params(ss)
    m_port = ss.read("m", (N, C))
    rec_port = ss.read("rec", (N, L))

    ref = run_reference(z, c, proj, enc_p, dec_p, np.float64)
    flo = run_reference(z, c, proj, enc_p, dec_p, np.float32)

    rows = Rows()
    rows.add("E_s(z)", m_port, ref["m"], flo["m"])
    rows.add("D_s(m)", rec_port, ref["rec"], flo["rec"])
    for k in ("L1_lat", "SWD", "MSE", "L1_rec", "S"):
        rows.add(k, [loss[k]], [ref["losses"][k]], [flo["losses"][k]])

    for name, stack in (("ES", ss.ES), ("DS", ss.DS)):
        pg = stack.grads()
        for i, tag in enumerate(stack.order):
            for nm in ("W", "b", "gamma", "beta"):
                want = ref["g"][name][i][nm]
                if want is None:
                    continue
                rows.add(f"d{tag}_{nm}", pg[f"{tag}_{nm}"], want,
                         flo["g"][name][i][nm])

    for name, stack in (("ES", ss.ES), ("DS", ss.DS)):
        for i, tag in enumerate(stack.order):
            for nm in ("W", "b", "gamma", "beta"):
                want = ref["g"][name][i][nm]
                if want is None:
                    continue
                key = f"{stack.name}_{tag}_{nm}"
                p0 = before[key]
                rows.add(f"d@{tag}_{nm}", after[key] - p0,
                         adam_delta(want, p0),
                         adam_delta(flo["g"][name][i][nm], p0, np.float32))

    print(f"\nWORST OVERALL {rows.worst:.2f}x its bar  "
          f"{'PASS' if rows.worst < 1.0 else 'FAIL'}")
    return 0 if rows.worst < 1.0 else 1


def _params(ss):
    out = {}
    for stack in (ss.ES, ss.DS):
        for k, v in stack.params().items():
            out[f"{stack.name}_{k}"] = v.astype(np.float64)
    return out


def _stack_params(flat, stack):
    return [{"W": flat[f"{stack.name}_{tag}_W"],
             "b": flat[f"{stack.name}_{tag}_b"],
             "gamma": flat[f"{stack.name}_{tag}_gamma"],
             "beta": flat[f"{stack.name}_{tag}_beta"]}
            for tag in stack.order]


if __name__ == "__main__":
    sys.exit(main())
