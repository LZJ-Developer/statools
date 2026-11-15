"""stavelo's acceptance test: every parameter gradient of one step.

The reference is the vendored model in float64 -- four passes (attention,
plain, tied-attention, plain), the softplus head, the rate composition and the
two cosine terms -- differentiated by hand from the same formulae.
"""
import numpy as np

from statools.kernels.stavelo import Veloc
from tools.run_stagate import graph

# the bar for every absolute deviation in this check
BAR = 2e-4


def reference(x, src, dst, obs, dims, init, term_w=(1.0, 1.0)):
    F, H1, _H2, H3 = dims
    n = x.shape[0]
    w1, a1s, a1d, w2, w3, w4 = (init[k] for k in ("w1", "a1s", "a1d", "w2", "w3", "w4"))
    s_obs, u_obs = obs["s"], obs["u"]

    def gd(v):
        o = np.zeros(n)
        np.add.at(o, dst, v)
        return o

    def gs(v):
        o = np.zeros(n)
        np.add.at(o, src, v)
        return o

    xp1 = x @ w1
    ue = (xp1 @ a1s)[src] + (xp1 @ a1d)[dst]
    sg = 1.0 / (1.0 + np.exp(-np.clip(ue, -80, 80)))
    mx = np.full(n, -np.inf)
    np.maximum.at(mx, dst, sg)
    ex = np.exp(sg - mx[dst])
    den = gd(ex)
    att = ex / den[dst]
    out1 = np.zeros((n, H1))
    np.add.at(out1, dst, att[:, None] * xp1[src])
    h1 = np.where(out1 > 0, out1, np.expm1(np.minimum(out1, 0.0)))
    xp2 = h1 @ w2
    h2 = xp2                       # attention=False: no message pass upstream
    xp3 = h2 @ w3
    out3 = np.zeros((n, H3))
    np.add.at(out3, dst, att[:, None] * xp3[src])
    h3 = np.where(out3 > 0, out3, np.expm1(np.minimum(out3, 0.0)))
    xp4 = h3 @ w4
    raw = xp4                      # attention=False: no message pass upstream
    out = np.log1p(np.exp(raw)) + 1e-6
    alpha, beta, gamma = out[:, :F], out[:, F:2 * F], out[:, 2 * F:]
    ds = beta * u_obs - gamma * s_obs
    du = alpha - beta * u_obs

    def cos_grad(p, o, wgt):
        nx = np.maximum(np.linalg.norm(p, axis=1), 1e-8)
        ny = np.maximum(np.linalg.norm(o, axis=1), 1e-8)
        cs = (p * o).sum(1) / (nx * ny)
        d = -(wgt / n) * (o / ny[:, None] - cs[:, None] * p / nx[:, None]) / nx[:, None]
        return float((1 - cs).mean() * wgt), d

    l1, dds = cos_grad(ds, obs["ds"], term_w[0])
    l2, ddu = cos_grad(du, obs["du"], term_w[1])

    dalpha, dbeta, dgamma = ddu, dds * u_obs - ddu * u_obs, -dds * s_obs
    dout = np.concatenate([dalpha, dbeta, dgamma], 1)
    draw = dout * (1.0 / (1.0 + np.exp(-raw)))
    dxp4 = draw                    # the same identity, differentiated
    dw4 = h3.T @ dxp4
    dh3 = dxp4 @ w4.T
    dh3 = np.where(out3 <= 0, dh3 * (h3 + 1.0), dh3)
    datt = (dh3[dst] * xp3[src]).sum(1)
    dxp3 = np.zeros((n, H3))
    np.add.at(dxp3, src, att[:, None] * dh3[dst])
    dw3 = h2.T @ dxp3
    dh2 = dxp3 @ w3.T
    dxp2 = dh2                     # the same identity, differentiated
    dw2 = h1.T @ dxp2
    dh1 = dxp2 @ w2.T
    dh1 = np.where(out1 <= 0, dh1 * (h1 + 1.0), dh1)
    datt = datt + (dh1[dst] * xp1[src]).sum(1)
    dxp1 = np.zeros((n, H1))
    np.add.at(dxp1, src, att[:, None] * dh1[dst])
    dden = gd(-(datt * att) / den[dst])
    dug = (datt / den[dst] + dden[dst]) * ex * sg * (1.0 - sg)
    dus, dud = gs(dug), gd(dug)
    da1s = xp1.T @ dus
    da1d = xp1.T @ dud
    dxp1 = dxp1 + np.outer(dus, a1s) + np.outer(dud, a1d)
    dw1 = x.T @ dxp1
    return l1 + l2, {"w1": dw1, "a1s": da1s, "a1d": da1d, "w2": dw2, "w3": dw3,
                     "w4": dw4}


def main(n=150, F=60, H=(20, 16, 24), seed=3):
    src, dst = graph(n)
    rng = np.random.RandomState(seed)
    x = rng.rand(n, 2 * F).astype(np.float32)
    obs = {k: rng.rand(n, F) for k in ("s", "u", "ds", "du")}
    vel = Veloc(x, src, dst, obs, (F, *H), seed=9)
    print(f"{n} spots, 2F={2 * F}, hidden {H}, {vel.e} edges")
    print("adapter:", vel.dev.adapter.info.get("device"))
    loss = vel.step()
    got = vel.grads()

    ref_init = {k: vel.init[k].astype(np.float64) for k in vel.init}
    loss_ref, want = reference(x.astype(np.float64), src, dst,
                               {k: v.astype(np.float64) for k, v in obs.items()},
                               (F, *H), ref_init)
    print(f"\nloss  wgpu {loss:.6f}   reference {loss_ref:.6f}")
    scale = max(np.abs(w).max() for w in want.values())
    worst = 0.0
    for k, w in want.items():
        d = np.abs(got[k].astype(np.float64) - w).max() / scale
        worst = max(worst, d)
        print(f"  d{k:<4} {d:9.2e}   {'ok' if d < BAR else 'FAIL'}")
    print(f"\nWORST OVERALL {worst:.2e}  {'PASS' if worst < BAR else 'FAIL'}")
    return worst


if __name__ == "__main__":
    raise SystemExit(0 if main() < BAR else 1)
