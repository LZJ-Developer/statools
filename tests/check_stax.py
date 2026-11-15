"""stax's acceptance test: one step's forward tensors and every parameter gradient.

The reference is written from the vendored definitions in float64 -- the dgl
GATConv with ``leaky_relu(0.2)`` attention, per-head passes averaged, batch
norm in training mode (biased variance, eps=1e-5), ``leaky_relu(0.01)`` and
``relu`` in the decoder, the reparameterisation, and the KL term.
"""
import numpy as np

from statools.kernels.stax import Stax
from tools.run_stagate import graph

# the bar for every absolute deviation in this check
BAR = 2e-4


def reference(x, src, dst, dims, init, eps, alpha=1.0, beta=1.0):
    F, D, HL, NH = dims
    n = x.shape[0]
    gamma, beta_bn = init["gamma"], init["beta"]
    n_out = {k[:-2]: init[k].shape[1] for k in init if k.endswith("_W")}

    def gat(tag, xin):
        W, al, ar, bias = (init[f"{tag}_{k}"] for k in ("W", "al", "ar", "b"))
        xp = xin @ W
        u = (xp @ al)[src] + (xp @ ar)[dst]
        e = np.where(u > 0, u, 0.2 * u)
        mx = np.full(n, -np.inf)
        np.maximum.at(mx, dst, e)
        ex = np.exp(e - mx[dst])
        den = np.zeros(n)
        np.add.at(den, dst, ex)
        att = ex / den[dst]
        out = np.zeros((n, n_out[tag]))
        np.add.at(out, dst, att[:, None] * xp[src])
        out = out + bias
        return out, {"xp": xp, "al": al, "ar": ar, "e": e, "ex": ex, "att": att,
                     "den": den, "xin": xin, "tag": tag}

    def gat_back(cache, dout):
        xp, al, ar, e, ex, att, den, xin = (cache[k] for k in
                                            ("xp", "al", "ar", "e", "ex", "att",
                                             "den", "xin"))
        W = init[f"{cache['tag']}_W"]
        datt = np.einsum("ec,ec->e", dout[dst], xp[src])
        dxp = np.zeros_like(xp)
        np.add.at(dxp, src, att[:, None] * dout[dst])
        dden = np.zeros(n)
        np.add.at(dden, dst, -(datt * att) / den[dst])
        de = (datt / den[dst] + dden[dst]) * ex * np.where(e > 0, 1.0, 0.2)
        ds = np.zeros(n)
        dd = np.zeros(n)
        np.add.at(ds, src, de)
        np.add.at(dd, dst, de)
        dxp = dxp + np.outer(ds, al) + np.outer(dd, ar)
        g = {"al": xp.T @ ds, "ar": xp.T @ dd, "b": dout.sum(0), "W": xin.T @ dxp}
        return dxp @ W.T, g

    h1, c_e1 = gat("e1", x)
    e2 = [gat(f"e2_{i}", h1) for i in range(NH)]
    h2 = sum(o for o, _ in e2) / NH + h1
    mh = [gat(f"m_{i}", h2) for i in range(NH)]
    mu = sum(o for o, _ in mh) / NH
    vh = [gat(f"v_{i}", h2) for i in range(NH)]
    mv = sum(o for o, _ in vh) / NH
    var = np.exp(mv)
    z = mu + np.sqrt(var) * eps
    dh = [gat(f"d_{i}", z) for i in range(NH)]
    bnx = sum(o for o, _ in dh) / NH
    bmu = bnx.mean(0)
    bvar = bnx.var(0)
    sd = np.sqrt(bvar + 1e-5)
    xh = (bnx - bmu) / sd
    y = xh * gamma + beta_bn
    t = np.where(y > 0, y, 0.01 * y)
    pre, c_o = gat("o", t)
    rec = np.maximum(pre, 0)

    mse = ((rec - x) ** 2).mean() * F
    kl = (0.5 * (var + mu ** 2 - 1.0 - mv)).sum(1).mean()
    loss = alpha * mse + beta * kl

    dpre = (alpha * 2.0 * (rec - x) / n) * (pre > 0)
    dt, g_o = gat_back(c_o, dpre)
    dy = dt * np.where(y > 0, 1.0, 0.01)
    dbnx = gamma / sd * (dy - dy.mean(0) - xh * (dy * xh).mean(0))
    grads = {f"o_{k}": v for k, v in g_o.items()}
    grads["gamma"] = (dy * xh).sum(0)
    grads["beta"] = dy.sum(0)

    dz = np.zeros((n, HL))
    for i in range(NH):
        dx, g = gat_back(dh[i][1], dbnx / NH)
        dz += dx
        grads.update({f"d_{i}_{k}": v for k, v in g.items()})
    dmu = dz + beta / n * mu
    dmv = dz * eps / (2.0 * np.sqrt(var)) * var + 0.5 * beta / n * (var - 1.0)
    dh2 = np.zeros((n, D))
    for i in range(NH):
        dx, g = gat_back(mh[i][1], dmu / NH)
        dh2 += dx
        grads.update({f"m_{i}_{k}": v for k, v in g.items()})
        dx, g = gat_back(vh[i][1], dmv / NH)
        dh2 += dx
        grads.update({f"v_{i}_{k}": v for k, v in g.items()})
    dh1 = dh2.copy()
    for i in range(NH):
        dx, g = gat_back(e2[i][1], dh2 / NH)
        dh1 += dx
        grads.update({f"e2_{i}_{k}": v for k, v in g.items()})
    _, g = gat_back(c_e1, dh1)
    grads.update({f"e1_{k}": v for k, v in g.items()})
    return loss, {"h1": h1, "h2": h2, "mu": mu, "var": var, "z": z, "bn_y": y,
                  "t": t, "pre": pre, "rec": rec}, grads


def main(n=120, F=60, h=8, multiple=3, heads=2, seed=7):
    src, dst = graph(n)
    rng = np.random.RandomState(seed)
    x = rng.rand(n, F).astype(np.float32)
    print(f"{n} spots, {F} features, h={h} multiple={multiple} heads={heads}, "
          f"{src.size} edges")
    st = Stax(x, src, dst, h=h, multiple=multiple, heads=heads, seed=seed)
    print("adapter:", st.dev.adapter.info.get("device"))
    st.step(update=False)
    got = st.grads_np()
    fw = {k: st.dev.read(k, sh) for k, sh in
          (("h1", (n, st.D)), ("h2", (n, st.D)), ("mu", (n, st.HL)),
           ("var", (n, st.HL)), ("z", (n, st.HL)), ("bn_y", (n, st.D)),
           ("t", (n, st.D)), ("pre", (n, F)), ("rec", (n, F)))}

    init = {k: v.astype(np.float64) for k, v in st.init.items()}
    dims = (F, st.D, st.HL, heads)
    loss_ref, fw_ref, want = reference(
        x.astype(np.float64), src, dst, dims, init,
        st.eps_np.astype(np.float64), alpha=1.0, beta=1.0)

    worst = 0.0
    print("\nforward tensors")
    for k, w in fw_ref.items():
        scale = max(np.abs(w).max(), 1e-12)
        d = np.abs(fw[k].astype(np.float64) - w).max() / scale
        worst = max(worst, d)
        print(f"  {k:<5} {d:9.2e}   {'ok' if d < BAR else 'FAIL'}")

    print("\nparameter gradients")
    gscale = max(np.abs(g).max() for g in want.values())
    for k in sorted(want):
        d = np.abs(got[k].astype(np.float64) - want[k]).max() / gscale
        worst = max(worst, d)
        print(f"  {k:<10} {d:9.2e}   {'ok' if d < BAR else 'FAIL'}")

    print(f"\nloss wgpu {sum(st.loss()):.6f}   reference {loss_ref:.6f}")
    if abs(sum(st.loss()) - loss_ref) > 1e-4 * max(1.0, abs(loss_ref)):
        worst = 1.0
    print(f"\nWORST OVERALL {worst:.2e}  {'PASS' if worst < BAR else 'FAIL'}")
    return worst


if __name__ == "__main__":
    raise SystemExit(0 if main() < BAR else 1)
