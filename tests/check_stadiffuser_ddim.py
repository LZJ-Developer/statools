"""Check every DDIM100 transition against an explicit clipped-epsilon oracle."""

import numpy as np

from statools.kernels.core import Device
from statools.kernels.stadiffuser import Simulate, init_weights
from statools.kernels.stadiffuser._pipeline import _sampling_plan


def main():
    rng = np.random.RandomState(608)
    net = Simulate(Device(), 3, init_weights(rng), np.arange(9).reshape(3, 3))
    x = rng.randn(3, 32).astype("f")
    net.set_x(x)
    ts, prev = _sampling_plan(100, "ddim")
    assert ts == list(range(999, 0, -10)) and prev == ts[1:] + [-1]
    zs = rng.randn(100, 3, 32).astype("f")
    ac = np.cumprod(1 - np.linspace(0.0001, 0.02, 1000))
    for row, t, p, z in zip(net.run(ts, prev, zs, sampler="ddim"), ts, prev, zs, strict=True):
        a, ap = ac[t], ac[p] if p >= 0 else 1.0
        x0 = np.clip((x - np.sqrt(1 - a) * row["eps"][:, :, 0]) / np.sqrt(a), -1.0, 1.0)
        eps = (x - np.sqrt(a) * x0) / np.sqrt(1 - a)
        var = (1 - ap) / (1 - a) * (1 - a / ap)
        want = np.sqrt(ap) * x0 + np.sqrt(1 - ap - var) * eps + np.sqrt(var) * z
        x = row["prev"][:, :, 0]
        np.testing.assert_allclose(x, want, atol=3e-6, rtol=3e-6)
    print("PASS 100 DDIM transitions")


if __name__ == "__main__":
    main()
