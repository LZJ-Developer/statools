"""Optional isolated Next oracle. Pass the Next interpreter as the sole argument."""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def oracle(path):
    import torch
    from stadiffuser_next.models.diffusion import MLP

    model = MLP().double()
    a = np.load(path)
    names = {
        "time": "time_proj",
        "inp": "inp",
        "c.0": "c0",
        "c.2": "c1",
        "out.0": "last",
        "out.1": "out",
    }
    for i in range(4):
        for component, tag in (("norm", "n"), ("cond", "a"), ("ff.0", "f"), ("ff.2", "h")):
            names[f"blocks.{i}.{component}"] = f"{tag}{i}"

    def key(name):
        prefix, suffix = name.rsplit(".", 1)
        return names[prefix] + "." + suffix

    model.load_state_dict({k: torch.tensor(a[key(k)]).double() for k in model.state_dict()})
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-6)
    x, pos, ts, noise = [torch.tensor(a[k]).double() for k in ("x", "pos", "ts", "noise")]
    alpha = torch.cumprod(1 - torch.linspace(0.0001, 0.02, 1000, dtype=torch.double), 0)[
        ts.long(), None
    ]
    xt = x * alpha.sqrt() + noise * (1 - alpha).sqrt()
    eps = model(xt[:, None, :], ts, pos)[:, 0]
    (eps - noise).square().mean().backward()
    out = {"eps": eps.detach().numpy()}
    params = {key(k): v for k, v in model.named_parameters() if v.requires_grad}
    out.update({"g." + k: v.grad.numpy().copy() for k, v in params.items()})
    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.7)
    opt.step()
    np.savez(path, **out, **{k: v.detach().numpy() for k, v in params.items()})


def check(interpreter):
    from statools.kernels.core import Device
    from statools.kernels.stadiffuser._mlp import MLPTrain, init_mlp

    rng = np.random.RandomState(56)
    w = init_mlp(rng)
    pos, x, noise = [rng.randn(5, d).astype("f") for d in (64, 32, 32)]
    ts = np.array([0, 1, 230, 500, 999])
    m = MLPTrain(Device(), 5, w, pos, max_norm=0.7)
    m.train_step(x, noise, ts)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "shared.npz"
        np.savez(path, x=x, pos=pos, noise=noise, ts=ts, **w)
        subprocess.run([interpreter, __file__, "oracle", str(path)], check=True)
        with np.load(path) as a:
            np.testing.assert_allclose(m.read("eps", x.shape), a["eps"], rtol=1e-5, atol=1e-5)
            for k, g in m.grads().items():
                np.testing.assert_allclose(g, a["g." + k], rtol=1e-4, atol=2e-6, err_msg=k)
            for k, v in m.params_now().items():
                assert np.sqrt(np.mean((v - a[k]) ** 2)) < 1e-6, k
    print("PASS Next MLP, shared weights, positions, times, latent and noise")


if __name__ == "__main__":
    if sys.argv[1] == "oracle":
        oracle(sys.argv[2])
    else:
        check(sys.argv[1])
