"""Hold the wgpu epoch against the numpy reference, tensor by tensor.

The reference is ``nn/fast.py`` from the pre-deletion commit, run in float64 —
the same code the port's gradient tests used. Scale is global, not per tensor:
the bias of a linear feeding a BatchNorm has gradient exactly zero, and
normalising per tensor turns that into a large "error".

Two things are checked, and they fail differently:
  * the forward tensors, which catch an index or stride mistake at once;
  * the six parameter gradients plus the edge/attention path, which catch an
    operator applied in the wrong order -- the failure that still trains.
"""
import numpy as np

from statools.kernels.core import SHADERS
from statools.kernels.stagate_epoch import Epoch

# the bar for every absolute deviation in this check
BAR = 2e-4


def graph_for(n, dim=3, k=6, seed=1):
    """k-nearest-neighbour graph, both directions, plus a self loop per spot."""
    rng = np.random.RandomState(seed)
    pts = rng.rand(n, dim)
    d = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    nn = np.argsort(d, axis=1)[:, :k]
    src = np.concatenate([np.repeat(np.arange(n), k), nn.ravel(),
                          np.arange(n)]).astype(np.uint32)
    dst = np.concatenate([nn.ravel(), np.repeat(np.arange(n), k),
                          np.arange(n)]).astype(np.uint32)
    return src, dst


def reference(x, src, dst, params, dz_extra=None):
    """The same model in float64, straight from the vendored definition.

    ``dz_extra`` is another objective's gradient at the embedding; it joins
    the reconstruction's at ``dzin``, which is where
    ``Epoch.backward(dz_extra=...)`` adds it.
    """
    w1, a1s, a1d, w2, w3, w4 = params
    n = x.shape[0]
    src, dst = src.astype(np.int64), dst.astype(np.int64)

    def gdst(v):
        o = np.zeros(n)
        np.add.at(o, dst, v)
        return o

    def gsrc(v):
        o = np.zeros(n)
        np.add.at(o, src, v)
        return o

    xp1 = x @ w1
    u = (xp1 @ a1s)[src] + (xp1 @ a1d)[dst]
    sg = 1.0 / (1.0 + np.exp(-np.clip(u, -80, 80)))
    mx = np.full(n, -np.inf)
    np.maximum.at(mx, dst, sg)
    ex = np.exp(sg - mx[dst])
    den = gdst(ex)
    att = ex / den[dst]
    out1 = np.zeros_like(xp1)
    np.add.at(out1, dst, att[:, None] * xp1[src])
    h1 = np.where(out1 > 0, out1, np.expm1(np.minimum(out1, 0.0)))
    z = h1 @ w2
    xp3 = z @ w3
    out3 = np.zeros_like(xp3)
    np.add.at(out3, dst, att[:, None] * xp3[src])
    h3 = np.where(out3 > 0, out3, np.expm1(np.minimum(out3, 0.0)))
    rec = h3 @ w4
    size = rec.size
    d = rec - x
    loss = float((d * d).sum() / size)
    drec = d * (2.0 / size)

    dw4 = h3.T @ drec
    dh3 = drec @ w4.T
    dh3 = np.where(out3 <= 0, dh3 * (h3 + 1.0), dh3)
    datt = np.einsum("ec,ec->e", dh3[dst], xp3[src])
    dxp3 = np.zeros_like(xp3)
    np.add.at(dxp3, src, att[:, None] * dh3[dst])
    dw3 = z.T @ dxp3
    dzin = dxp3 @ w3.T
    if dz_extra is not None:
        dzin = dzin + np.asarray(dz_extra, np.float64)
    dw2 = h1.T @ dzin
    dh1 = dzin @ w2.T
    dh1 = np.where(out1 <= 0, dh1 * (h1 + 1.0), dh1)
    datt = datt + np.einsum("ec,ec->e", dh1[dst], xp1[src])
    dxp1 = np.zeros_like(xp1)
    np.add.at(dxp1, src, att[:, None] * dh1[dst])

    dex = datt / den[dst]
    dden = gdst(-(datt * att) / den[dst])
    du = (dex + dden[dst]) * ex * sg * (1.0 - sg)
    dus = gsrc(du)
    dud = gdst(du)
    da1s = xp1.T @ dus
    da1d = xp1.T @ dud
    dxp1 = dxp1 + np.outer(dus, a1s) + np.outer(dud, a1d)
    dw1 = x.T @ dxp1
    fwd = {"xp1": xp1, "h1": h1, "z": z, "xp3": xp3, "h3": h3, "rec": rec,
           "att": att, "den": den}
    return loss, fwd, (dw1, da1s, da1d, dw2, dw3, dw4)


def stride_audit(ep, fn):
    """Every kernel whose WGSL advances with ``p.c`` must be dispatched with a
    non-zero stride.

    A zero stride is not a validation error: ``i = i + 0`` never reaches the
    bound, the queue stops, and the run reads as slow rather than wrong. Two
    occasions here: an ``act`` dispatch with the slot left at 0 hung a VGG
    stack, and making ``elu`` strided (so it could cover more than 65535
    workgroups at STACAME's 21986-spot shape) hung this check when the stride
    landed in slot 1 instead of 2 -- ``U(a, b, c)`` packs positionally.

    The strided set is read off the shader source, not listed, so a new strided
    kernel cannot be forgotten.
    """
    strided = {k for k, src in SHADERS.items() if "+ p.c" in src}
    seen, d = {}, ep.dev.dispatch

    def checked(cp, name, bufs, uni, groups, scope=None):
        if name in strided:
            assert len(uni) > 2 and int(uni[2]) != 0, (
                f"{name} dispatched with a zero grid stride")
            seen[name] = seen.get(name, 0) + 1
        return d(cp, name, bufs, uni, groups, scope)

    ep.dev.dispatch = checked
    try:
        fn()
    finally:
        ep.dev.dispatch = d
    assert seen, "no strided dispatch observed: the audit proves nothing"
    return seen


def main(n=220, G=150, H=32, L=8, k=6):
    src, dst = graph_for(n, k=k)
    rng = np.random.RandomState(7)
    x = rng.rand(n, G)
    print(f"{n} spots, {G} genes, {H} hidden, {L} latent, {src.size} directed edges")

    ep = Epoch(x.astype(np.float32), src, dst, H=H, L=L, seed=42)
    print("adapter:", ep.dev.adapter.info.get("device"))

    # forward + backward without the update, so the tensors read here are the
    # ones the gradients were computed from -- and both sides use the init
    seen = stride_audit(ep, lambda: (ep.forward(), ep.backward()))
    print("strided dispatches, all with a non-zero stride:",
          ", ".join(f"{k}x{v}" for k, v in sorted(seen.items())))
    ep.dev.dev.queue.read_buffer(ep.dev.get("stat"), 0, 4)
    p32 = {k: v.astype(np.float64) for k, v in ep.pinit.items()}
    g_w1 = np.frombuffer(ep.dev.queue.read_buffer(ep.grad["g_w1"], 0, ep.grad["g_w1"].size),
                         np.float32).reshape(G, H).astype(np.float64)
    g_w4 = np.frombuffer(ep.dev.queue.read_buffer(ep.grad["g_w4"], 0, ep.grad["g_w4"].size),
                         np.float32).reshape(G, H).astype(np.float64)
    g_w2 = np.frombuffer(ep.dev.queue.read_buffer(ep.grad["g_w2"], 0, ep.grad["g_w2"].size),
                         np.float32).reshape(H, L).astype(np.float64)
    g_w3 = np.frombuffer(ep.dev.queue.read_buffer(ep.grad["g_w3"], 0, ep.grad["g_w3"].size),
                         np.float32).reshape(H, L).astype(np.float64)
    g_a1s = np.frombuffer(ep.dev.queue.read_buffer(ep.grad["g_a1s"], 0, H * 4),
                          np.float32).astype(np.float64)
    g_a1d = np.frombuffer(ep.dev.queue.read_buffer(ep.grad["g_a1d"], 0, H * 4),
                          np.float32).astype(np.float64)
    fwd_bufs = {k: ep.b[k] for k in ("xp1", "h1", "z", "xp3", "h3", "rec", "att", "den")}

    # the edge-ordered arrays are stored destination-sorted, so they come back
    # in a different order from the reference's
    back = np.argsort(np.argsort(dst, kind="stable"), kind="stable")

    def host(name, shape):
        b = fwd_bufs[name]
        raw = ep.dev.queue.read_buffer(b, 0, int(np.prod(shape)) * 4)
        v = np.frombuffer(raw, np.float32).reshape(shape).astype(np.float64)
        return v[back] if v.shape[0] == src.size else v

    # ---- the reference, in float64, on the same weights ----------------
    w1, a1s, a1d, w2 = (p32["w1"], p32["a1s"], p32["a1d"], p32["w2"])
    w3, w4 = w2.T.copy(), w1.T.copy()
    x64 = x.astype(np.float64)
    loss64, fwd, grads = reference(x64, src, dst, (w1, a1s, a1d, w2, w3, w4))
    dw1, da1s, da1d, dw2, dw3, dw4 = grads

    scale = max(np.abs(q).max() for q in
                (g_w1, g_w4, g_w2, g_w3, g_a1s, g_a1d, dw1, dw4, dw2, dw3, da1s, da1d))
    print(f"\ngradient global scale {scale:.3e}")

    def cmp(label, got, want):
        d = np.abs(got - want).max() / max(scale, 1e-30)
        print(f"  {label:<28} {d:9.2e}   {'ok' if d < BAR else 'FAIL'}")
        return d

    worst = 0.0
    print("forward tensors (relative to their own scale):")
    for name, shape, want in (("xp1", (n, H), fwd["xp1"]), ("h1", (n, H), fwd["h1"]),
                              ("z", (n, L), fwd["z"]), ("xp3", (n, H), fwd["xp3"]),
                              ("h3", (n, H), fwd["h3"]), ("rec", (n, G), fwd["rec"]),
                              ("att", (ep.e,), fwd["att"]), ("den", (n,), fwd["den"])):
        got = host(name, shape)
        d = np.abs(got - want).max() / max(np.abs(want).max(), 1e-30)
        worst = max(worst, d)
        print(f"  {name:<28} {d:9.2e}   {'ok' if d < 5e-5 else 'FAIL'}")

    print("parameter gradients (global scale):")
    # the wgpu side stores w4's gradient in w1's (G,H) layout
    for label, got, want in (("dw1", g_w1, dw1),
                             ("dw4", g_w4.T, dw4),
                             ("dw2", g_w2, dw2),
                             ("dw3", g_w3.T, dw3),
                             ("da1s", g_a1s, da1s),
                             ("da1d", g_a1d, da1d)):
        worst = max(worst, cmp(label, got, want))

    st = np.frombuffer(ep.dev.dev.queue.read_buffer(ep.dev.get("stat"), 0, 16), np.float32)
    print(f"\nloss  wgpu {st[0]:.6f}   reference {loss64:.6f}")
    print(f"grad norm {st[1]:.4f}")
    print(f"\nworst relative deviation {worst:.2e}")
    return worst


if __name__ == "__main__":
    # small shape first (fast, catches index errors), then one that forces the
    # multi-iteration loops: H > 64 threads' worth and > 64 edges per node
    worst = main()
    print("\n" + "=" * 62 + "\n")
    worst = max(worst, main(n=400, G=300, H=96, L=12, k=40))
    print(f"\nWORST OVERALL {worst:.2e}  {'PASS' if worst < BAR else 'FAIL'}")
    raise SystemExit(0 if worst < BAR else 1)
