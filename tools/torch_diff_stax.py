"""stax: the vendored torch model against the port, from identical weights.

`tests/check_stax.py` compares the port to a float64 transcription of the
formulae. This compares it to the upstream code itself -- the same `Model`
object with the same `GATConv` passes, the same edge list, one Adam step each
-- and then compares the forward tensors and every parameter delta.

Both sides start from identical float32 bytes: the port writes its initial
parameters, graph, expression matrix and sampling noise into the `.npz`, and
the torch side copies those exact arrays into the vendored `nn.Parameters`
(the port's initialiser, not torch's xavier draw, is the common starting
point). Two things are pinned so the step is comparable at all:

* the sampling noise. Upstream calls ``Normal(mu, var.sqrt()).rsample()`` from
  torch's ambient RNG; the port keeps one resident ``eps`` array. The torch
  side patches ``STA.model.layer.reparameterize`` with ``mu + var.sqrt()*eps``
  for the port's ``eps`` bytes, which is the same function and the same
  derivative;
* the learning-rate schedule. Upstream's ``fit`` wraps the first step in
  ``get_linear_schedule_with_warmup``, whose value at step 0 is 0; the port's
  ``n_epoch=None`` yields ``lam = 1``. The schedule is a loop concern, so both
  sides step at the vendored base lr (1e-3) and the warmup itself is not
  covered here.

The bar is torch's own float32-versus-float64 gap for the same quantity, times
32, with a 2e-6 floor, so the tolerance is the backend's rounding rather than a
number chosen to pass. The f64 run is the same code in float64 from the same
float32 weights, with ``torch.set_default_dtype`` set so ``DSBatchNorm``'s
``torch.zeros`` does not downcast the decoder path.

Two interpreters, because no environment holds both stacks:

    python tools/torch_diff_stax.py --side port --out /tmp/x_port.npz
    STAX_SRC=/path/to/stax/STAX torch-env/bin/python tools/torch_diff_stax.py \\
        --side torch --out /tmp/x_torch.npz --in /tmp/x_port.npz
    python tools/torch_diff_stax.py --side compare --out /tmp/x_port.npz \\
        --b /tmp/x_torch.npz

STAX_SRC is the directory containing `STA/`.
"""
from __future__ import annotations

import argparse
import os
import sys
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# the same shape check_stax.py uses: 120 spots, 60 features, h=8, multiple=3,
# two attention heads -> D = 24, HL = 8
N, F, H, MULT, HEADS, SEED = 120, 60, 8, 3, 2, 7

FORWARD = ("h1", "h2", "mu", "mv", "var", "z", "bn_y", "t", "pre", "rec")


# ------------------------------------------------------------------- port
def side_port(out_path):
    from statools.kernels.stax import Stax
    from tools.run_stagate import graph

    src, dst = graph(N)
    x = np.random.RandomState(SEED).rand(N, F).astype(np.float32)
    st = Stax(x, src, dst, h=H, multiple=MULT, heads=HEADS, seed=SEED)
    p0 = {k: st.dev.read(k, st.shape[k]).copy() for k in st.shape}
    # the noise is pinned: both sides must see the same draw to be comparable
    st.step(update=True, eps=st.eps_np)
    p1 = {k: st.dev.read(k, st.shape[k]) for k in st.shape}
    payload = {f"p0_{k}": v for k, v in p0.items()}
    payload.update({f"p1_{k}": v for k, v in p1.items()})
    payload.update({k: st.dev.read(k, sh) for k, sh in
                    (("h1", (N, st.D)), ("h2", (N, st.D)), ("mu", (N, st.HL)),
                     ("mv", (N, st.HL)), ("var", (N, st.HL)), ("z", (N, st.HL)),
                     ("bn_y", (N, st.D)), ("t", (N, st.D)), ("pre", (N, F)),
                     ("rec", (N, F)))})
    payload.update(x=x, src=src.astype(np.int64), dst=dst.astype(np.int64),
                   eps=st.eps_np)
    payload.update({f"grad_{k}": v for k, v in st.grads_np().items()})
    np.savez(out_path, **payload)
    print(f"port: {src.size} edges, wrote {out_path}")


# ------------------------------------------------------------------ torch
def _load_gat(conv, tags, z, dtype):
    """Copy the port's per-head (in, out) weights into one GATConv."""
    import torch
    out = conv._out_feats
    with torch.no_grad():
        for i, tag in enumerate(tags):
            lo, hi = i * out, (i + 1) * out
            conv.fc.weight[lo:hi].copy_(
                torch.as_tensor(z[f"p0_{tag}_W"].T, dtype=dtype))
            conv.attn_l[0, i].copy_(
                torch.as_tensor(z[f"p0_{tag}_al"], dtype=dtype))
            conv.attn_r[0, i].copy_(
                torch.as_tensor(z[f"p0_{tag}_ar"], dtype=dtype))
            conv.bias[lo:hi].copy_(
                torch.as_tensor(z[f"p0_{tag}_b"], dtype=dtype))


def _collect(model, tags):
    """The port's parameter names, read back out of the vendored modules."""
    out = {}
    convs = [(model.encoder.conv1, tags["e1"]),
             (model.encoder.conv2, tags["e2"]),
             (model.encoder.conv_mean, tags["m"]),
             (model.encoder.conv_var, tags["v"]),
             (model.decoder.conv1, tags["d"]),
             (model.decoder.conv2, tags["o"])]
    for conv, names in convs:
        w = conv.fc.weight.detach().cpu().numpy()
        al = conv.attn_l.detach().cpu().numpy()[0]
        ar = conv.attn_r.detach().cpu().numpy()[0]
        b = conv.bias.detach().cpu().numpy()
        outdim = conv._out_feats
        for i, tag in enumerate(names):
            lo, hi = i * outdim, (i + 1) * outdim
            out[f"{tag}_W"] = np.ascontiguousarray(w[lo:hi].T)
            out[f"{tag}_al"] = al[i].copy()
            out[f"{tag}_ar"] = ar[i].copy()
            out[f"{tag}_b"] = b[lo:hi].copy()
    # .copy(): numpy() is a view into the live Parameter, and opt.step()
    # would otherwise rewrite the "before" snapshot in place
    out["gamma"] = model.decoder.norm1.bns[0].weight.detach().cpu().numpy().copy()
    out["beta"] = model.decoder.norm1.bns[0].bias.detach().cpu().numpy().copy()
    return out


def _collect_grads(model, tags):
    out = {}
    convs = [(model.encoder.conv1, tags["e1"]),
             (model.encoder.conv2, tags["e2"]),
             (model.encoder.conv_mean, tags["m"]),
             (model.encoder.conv_var, tags["v"]),
             (model.decoder.conv1, tags["d"]),
             (model.decoder.conv2, tags["o"])]
    for conv, names in convs:
        w = conv.fc.weight.grad.detach().cpu().numpy()
        al = conv.attn_l.grad.detach().cpu().numpy()[0]
        ar = conv.attn_r.grad.detach().cpu().numpy()[0]
        b = conv.bias.grad.detach().cpu().numpy()
        outdim = conv._out_feats
        for i, tag in enumerate(names):
            lo, hi = i * outdim, (i + 1) * outdim
            out[f"{tag}_W"] = np.ascontiguousarray(w[lo:hi].T)
            out[f"{tag}_al"] = al[i].copy()
            out[f"{tag}_ar"] = ar[i].copy()
            out[f"{tag}_b"] = b[lo:hi].copy()
    out["gamma"] = model.decoder.norm1.bns[0].weight.grad.cpu().numpy().copy()
    out["beta"] = model.decoder.norm1.bns[0].bias.grad.cpu().numpy().copy()
    return out


def side_torch(out_path, in_path):
    src_dir = os.environ.get("STAX_SRC")
    if not src_dir:
        raise SystemExit("set STAX_SRC to the directory containing STA/")
    # `import STA` pulls in STA/plot, whose scanpy/matplotlib/seaborn imports no
    # GPU-environment has. The diff needs the model only, so the model
    # subpackage is registered under its own name and the package __init__ --
    # which exists to re-export plot/preprocess/tools -- never runs.
    root = os.path.join(src_dir, "STA", "model")
    if not os.path.isdir(root):
        raise SystemExit(f"{root} is not a directory; STAX_SRC must hold STA/")
    pkg = types.ModuleType("STA_model")
    pkg.__path__ = [root]
    sys.modules["STA_model"] = pkg

    import torch
    from STA_model import layer
    from STA_model.graph import Graph
    from STA_model.loss import kl_div
    from STA_model.model import Model

    z = np.load(in_path)
    n, feat = z["x"].shape
    D = int(z["p0_e1_W"].shape[1])
    HL = int(z["p0_m_0_W"].shape[1])
    nh = len([k for k in z.files
              if k.startswith("p0_e2_") and k.endswith("_W")])
    tags = {
        "e1": ["e1"],
        "e2": [f"e2_{i}" for i in range(nh)],
        "m": [f"m_{i}" for i in range(nh)],
        "v": [f"v_{i}" for i in range(nh)],
        "d": [f"d_{i}" for i in range(nh)],
        "o": ["o"],
    }
    assert MULT * H == D and H == HL, (D, HL)

    def run(dtype):
        # DSBatchNorm builds its output with torch.zeros(...), which follows
        # the default dtype; it must be float64 in the f64 run or the decoder
        # path silently downcasts.
        torch.set_default_dtype(
            torch.float64 if dtype == torch.float64 else torch.float32)
        model = Model(feat, H, multiple=MULT, num_heads=nh, n_domain=1).to(dtype)
        _load_gat(model.encoder.conv1, tags["e1"], z, dtype)
        _load_gat(model.encoder.conv2, tags["e2"], z, dtype)
        _load_gat(model.encoder.conv_mean, tags["m"], z, dtype)
        _load_gat(model.encoder.conv_var, tags["v"], z, dtype)
        _load_gat(model.decoder.conv1, tags["d"], z, dtype)
        _load_gat(model.decoder.conv2, tags["o"], z, dtype)
        with torch.no_grad():
            model.decoder.norm1.bns[0].weight.copy_(
                torch.as_tensor(z["p0_gamma"], dtype=dtype))
            model.decoder.norm1.bns[0].bias.copy_(
                torch.as_tensor(z["p0_beta"], dtype=dtype))

        # the port's one resident noise draw, in place of torch's ambient RNG
        eps = torch.as_tensor(z["eps"], dtype=dtype)
        layer.reparameterize = lambda mu, var: mu + var.sqrt() * eps

        p0 = _collect(model, tags)

        x = torch.as_tensor(z["x"], dtype=dtype)
        src = torch.as_tensor(z["src"], dtype=torch.long)
        dst = torch.as_tensor(z["dst"], dtype=torch.long)
        y = torch.zeros(n, dtype=torch.long)
        graph = Graph(src, dst, n, {"feature": x, "batch": y})

        cap = {}

        def grab(name):
            def fn(_mod, _inp, out):
                # returning None keeps the real output in the graph
                cap[name] = out.detach().clone()
            return fn

        handles = [
            model.encoder.conv1.register_forward_hook(grab("e1")),
            model.encoder.conv2.register_forward_hook(grab("e2")),
            model.encoder.conv_var.register_forward_hook(grab("mv")),
            model.decoder.conv1.register_forward_hook(grab("d")),
            model.decoder.norm1.register_forward_hook(grab("bn")),
            model.decoder.act1.register_forward_hook(grab("act1")),
            model.decoder.conv2.register_forward_hook(grab("o")),
        ]
        latent, mu, var = model.encoder(x, graph)
        rec, _sig = model.decoder(latent, y, graph)
        for h in handles:
            h.remove()

        h1 = cap["e1"].mean(-2)
        fw = {"h1": h1,
              "h2": cap["e2"].mean(-2) + h1,
              "mu": mu,
              "mv": cap["mv"].mean(-2),
              "var": var,
              "z": latent,
              "bn_y": cap["bn"],
              "t": cap["act1"],
              "pre": cap["o"].mean(-2),
              "rec": rec}

        # Model.fit's loss: alpha*mse*features + beta*KL, alpha=beta=1
        mse = torch.nn.functional.mse_loss(rec, x) * x.size(-1)
        loss = mse + kl_div(mu, var)

        # Model.fit's optimizer, one group per parameter block, norm1 at 10x
        opt = torch.optim.Adam([
            {"params": list(model.encoder.parameters()),
             "lr": 1e-3, "weight_decay": 5e-4},
            {"params": list(model.decoder.conv1.parameters()),
             "lr": 1e-3, "weight_decay": 5e-4},
            {"params": list(model.decoder.conv2.parameters()),
             "lr": 1e-3, "weight_decay": 5e-4},
            {"params": list(model.decoder.norm1.parameters()),
             "lr": 1e-2, "weight_decay": 5e-4},
        ])
        opt.zero_grad()
        loss.backward()
        grads = _collect_grads(model, tags)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()

        p1 = _collect(model, tags)
        out = {f"p0_{k}": v for k, v in p0.items()}
        out.update({f"p1_{k}": v for k, v in p1.items()})
        out.update({f"grad_{k}": v for k, v in grads.items()})
        out.update({k: v.detach().cpu().numpy() for k, v in fw.items()})
        out["loss"] = np.array(float(loss.detach()))
        return out

    out32 = run(torch.float32)
    out64 = run(torch.float64)
    np.savez(out_path, **out32, **{f"f64_{k}": v for k, v in out64.items()})
    print(f"torch: loss {float(out32['loss']):.6f} "
          f"(f64 {float(out64['loss']):.6f})")


# ---------------------------------------------------------------- compare
def rel(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    scale = np.abs(b).max()
    return float(np.abs(a - b).max() / (scale if scale > 0 else 1.0))


def side_compare(port_path, torch_path):
    p = np.load(port_path)
    t = np.load(torch_path)

    p0 = {k[3:]: p[k] for k in p.files if k.startswith("p0_")}
    mismatch = [k for k in p0 if not np.array_equal(p0[k], t["p0_" + k])]
    if mismatch:
        print("weights differ before the step:", ", ".join(sorted(mismatch)))
        print("WORST OVERALL infx its bar  FAIL  (p0 mismatch)")
        return 1

    rows = [(f"forward {q}", q) for q in FORWARD]
    rows += [(f"delta {k}", k) for k in sorted(p0)]

    print(f"{'quantity':<22}{'port vs torch':>14}{'bar':>11}   verdict")
    bad, worst = 0, (0.0, "")
    for label, key in rows:
        if key in FORWARD:
            got, ref, ref64 = p[key], t[key], t["f64_" + key]
        else:
            # one number per parameter covering forward + backward + optimizer
            got = p["p1_" + key].astype(np.float64) - p0[key]
            ref = t["p1_" + key].astype(np.float64) - p0[key]
            ref64 = t["f64_p1_" + key].astype(np.float64) - p0[key]
        err = rel(got, ref64)
        # torch's own f32-vs-f64 disagreement for this quantity, times 32
        floor = rel(ref, ref64)
        bar = max(32.0 * floor, 2e-6)
        ok = err <= bar
        bad += not ok
        ratio = err / bar
        worst = max(worst, (ratio, label))
        print(f"{label:<22}{err:>14.3e}{bar:>11.3e}   "
              f"{'ok' if ok else 'FAIL'}   (torch f32 vs f64 {floor:.1e})")

    edges, n = int(p["src"].size), int(p["x"].shape[0])
    print(f"\ngraph {edges} directed edges over {n} spots; "
          f"loss port-vs-torch {float(t['loss']):.6f}")
    print(f"WORST OVERALL {worst[0]:.3g}x its bar  "
          f"{'PASS' if not bad else 'FAIL'}  ({worst[1]})")
    return 0 if not bad else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", choices=("port", "torch", "compare"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--in", dest="inp")
    ap.add_argument("--b", help="the torch side's npz, for --side compare")
    args = ap.parse_args()
    if args.side == "port":
        side_port(args.out)
        return 0
    if args.side == "torch":
        side_torch(args.out, args.inp)
        return 0
    return side_compare(args.out, args.b)


if __name__ == "__main__":
    raise SystemExit(main())
