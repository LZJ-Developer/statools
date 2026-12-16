"""Float64 forward, reverse-mode derivatives and AdamW for the conditional MLP."""

import numpy as np

from statools.kernels.core import Device
from statools.kernels.stadiffuser._mlp import MLPTrain, init_mlp


def reference(w, x0, noise, ts, spatial):
    ac = np.cumprod(1 - np.linspace(0.0001, 0.02, 1000))[ts, None]
    x = x0 * np.sqrt(ac) + noise * np.sqrt(1 - ac)
    phase = ts[:, None] * w["time_proj.weight"] * 2 * np.pi
    cond = np.column_stack((spatial, np.cos(phase), np.sin(phase)))
    grads = {}

    def linear(x, tag):
        weight = w[tag + ".weight"]

        def back(g):
            grads[tag + ".weight"] = g.T @ x
            grads[tag + ".bias"] = g.sum(0)
            return g @ weight

        return x @ weight.T + w[tag + ".bias"], back

    def norm(x, tag):
        z = x - x.mean(1, keepdims=True)
        inv = 1 / np.sqrt((z * z).mean(1, keepdims=True) + 1e-5)
        z = z * inv
        gamma = w[tag + ".weight"]

        def back(g):
            grads[tag + ".weight"] = (g * z).sum(0)
            grads[tag + ".bias"] = g.sum(0)
            d = g * gamma
            return inv * (d - d.mean(1, keepdims=True) - z * (d * z).mean(1, keepdims=True))

        return z * gamma + w[tag + ".bias"], back

    def silu(x, tag):
        y, back = linear(x, tag)
        s = 1 / (1 + np.exp(-y))
        return y * s, lambda g: back(g * s * (1 + y * (1 - s)))

    h, dc0 = silu(cond, "c0")
    c, dc1 = silu(h, "c1")
    y, din = linear(x, "inp")
    tape = []
    for i in range(4):
        n, dn = norm(y, f"n{i}")
        a, da = linear(c, f"a{i}")
        scale, shift = np.split(a, 2, 1)
        f, df = silu(n * (1 + scale) + shift, f"f{i}")
        h, dh = linear(f, f"h{i}")
        y = y + h
        tape.append((dn, da, df, dh, n, scale))
    v, dv = norm(y, "last")
    eps, dout = linear(v, "out")
    g = dv(dout(2 * (eps - noise) / eps.size))
    dc = np.zeros_like(c)
    for dn, da, df, dh, n, scale in reversed(tape):
        dm = df(dh(g))
        dc += da(np.column_stack((dm * n, dm)))
        g = g + dn(dm * (1 + scale))
    din(g)
    dc0(dc1(dc))
    return eps, grads


def main():
    rng = np.random.RandomState(56)
    w = init_mlp(rng)
    pos, x, noise = [rng.randn(5, d).astype("f") for d in (64, 32, 32)]
    ts = np.array([0, 1, 230, 500, 999])
    model = MLPTrain(Device(), 5, w, pos, max_norm=0.7)
    ref = {k: v.astype(float) for k, v in w.items()}
    eps, grads = reference(ref, x, noise, ts, pos)
    loss, norm, scale = model.train_step(x, noise, ts)
    np.testing.assert_allclose(model.read("eps", eps.shape), eps, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(loss, np.mean((eps - noise) ** 2), atol=1e-5)
    expected_norm = np.sqrt(sum((g * g).sum() for g in grads.values()))
    np.testing.assert_allclose(norm, expected_norm, rtol=1e-5)
    actual, params = model.grads(), model.params_now()
    assert grads.keys() == actual.keys() == params.keys()
    for k, g in grads.items():
        np.testing.assert_allclose(actual[k], g, atol=2e-6, rtol=1e-4, err_msg=k)
        clipped = g * min(1, 0.7 / (expected_norm + 1e-6))
        want = ref[k] * (1 - 1e-10) - 1e-4 * clipped / (np.abs(clipped) + 1e-8)
        # Adam near a zero crossing amplifies rounding. Check update RMS per tensor.
        rms = np.sqrt(np.mean((params[k] - want) ** 2))
        assert rms < 1e-6, (k, rms)
    print(f"PASS loss={loss:.5f}, clip={scale:.5f}, {len(grads)} gradients and updates")


if __name__ == "__main__":
    main()
