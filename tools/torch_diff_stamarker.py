"""STAMarker: torch's vendored model against the port, from identical weights.

`tests/check_stamarker.py` compares the port to a float64 transcription of the
formulae. This compares it to the upstream code itself, in three stages, all
started from one set of weights:

1. the autoencoder step -- `STAGATEModule.forward` (stamarker/modules.py:203),
   `F.mse_loss` + `clip_grad_norm_(..., 5.0)` (stamarker/models.py:95-98), one
   Adam step, then `h2` (the embedding) and `h4` (the reconstruction) at the
   stepped weights;
2. the classifier step -- `StackMLPModule.forward` (stamarker/modules.py:279)
   with its softmax along the batch axis, `F.cross_entropy(score, y)`
   (stamarker/models.py:209), Adam at lr=1e-2 with no decay and no clipping,
   which is what `Classifier` (kernels/stamarker.py:63) does;
3. the saliency map -- `STAGATEClsModule.get_saliency_map`
   (stamarker/modules.py:242), which sums the gathered argmax class score and
   backpropagates it to `x` in **one** backward through encoder and MLP. The
   port walks the same derivative in two pieces (`Classifier.grad_input` then
   `Epoch.input_grad`); this stage is the check that the two compose to the
   single graph upstream differentiates.

The starting weights are the port's own numpy initialisation, copied into torch
as float32, so both sides start bit-identical: the autoencoder from
`Epoch(..., seed=5)` (kernels/stagate_epoch.py:67) and the MLP from
`Classifier(..., seed=3)` (kernels/stamarker.py:32). Nothing is drawn on the
torch side. With identical p0, comparing p1 is comparing the step's delta.

The bar is torch's own float32-versus-float64 gap for the same quantity, times
32, with a 2e-6 floor: the tolerance is the backend's rounding rather than a
number chosen to pass.

Two interpreters, because no environment holds both stacks: the port needs
`wgpu` (python >= 3.11), upstream needs torch + torch_geometric. Only raw
float32 arrays in an `.npz` cross between them.

    python -m tools.torch_diff_stamarker --side port  --out /tmp/m_port.npz
    STAMARKER_SRC=/path/to/STAMarker torch-env/bin/python \\
        tools/torch_diff_stamarker.py --side torch --out /tmp/m_torch.npz \\
        --in /tmp/m_port.npz
    python -m tools.torch_diff_stamarker --side compare --out /tmp/m_port.npz \\
        --b /tmp/m_torch.npz

STAMARKER_SRC is the directory containing `stamarker/`.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def synthetic(seed=11, n=600, G=500, n_class=5):
    """Counts on a Poisson background, three sized domains for the labels."""
    rng = np.random.RandomState(seed)
    x = rng.poisson(2.0, size=(n, G)).astype(np.float32)
    x[:, :40] += np.repeat(np.arange(3), n // 3 + 1)[:n, None] * 2.0
    x = np.log1p(x / x.sum(1, keepdims=True) * 1e4).astype(np.float32)
    y = rng.randint(0, n_class, n).astype(np.uint32)
    return x, y


H, L = 128, 12
HIDDEN = (30, 40, 30)
N_CLASS = 5


def read_mlp(dev, clf):
    out = {}
    for i in range(clf.k):
        out[f"w{i}"] = dev.read(f"w{i}", (clf.dims[i], clf.dims[i + 1]), clf.b)
        out[f"b{i}"] = dev.read(f"b{i}", (clf.dims[i + 1],), clf.b)
    return out


# ------------------------------------------------------------------- port
def side_port(out_path):
    from statools.kernels.stagate_epoch import Epoch
    from statools.kernels.stamarker import Classifier, saliency
    from tools.run_stagate import graph

    x, y = synthetic()
    n, G = x.shape
    src, dst = graph(n)
    print(f"{n} spots, {G} genes, H={H}, L={L}, {src.size} edges, "
          f"MLP {list(HIDDEN)} -> {N_CLASS}")

    ep = Epoch(x, src.astype(np.int32), dst.astype(np.int32), H=H, L=L,
               seed=5, activation="leaky")
    print("adapter:", ep.dev.adapter.info.get("device"))
    p0 = {k: ep.dev.read(k, sh).copy() for k, sh in ep.shape.items()}

    ep.epoch(stop="forward")                      # outputs at p0, before any step
    z0 = ep.dev.read("z", (n, L))
    rec0 = ep.dev.read("rec", (n, G))
    ep.epoch()                                    # one full encoder step
    stat = ep.dev.read("stat", (4,))
    enc_loss = float(stat[0])
    print(f"port: |grad| {stat[1]:.3f}, clip factor {stat[2]:.3f}")
    ep.epoch(stop="forward")                      # outputs at the stepped weights
    z = ep.dev.read("z", (n, L))
    rec = ep.dev.read("rec", (n, G))
    p1 = {k: ep.dev.read(k, sh) for k, sh in ep.shape.items()}

    clf = Classifier(ep.dev, z, y, hidden=HIDDEN, n_class=N_CLASS, seed=3,
                     lr=1e-2)
    c0 = read_mlp(ep.dev, clf)
    clf_loss = clf.step(z)                        # forward, backward, Adam from c0
    logits0 = clf.logits()                        # pre-softmax output at c0
    c1 = read_mlp(ep.dev, clf)
    clf.forward_only(z)                           # the forward saliency differentiates
    logits1 = clf.logits()
    dx, _ = saliency(ep, clf)                     # c1 MLP on p1's own activations

    payload = {f"p0_{k}": v for k, v in p0.items()}
    payload.update({f"p1_{k}": v for k, v in p1.items()})
    payload.update({f"c0_{k}": v for k, v in c0.items()})
    payload.update({f"c1_{k}": v for k, v in c1.items()})
    payload.update({"x": x, "y": y, "src": src, "dst": dst, "z": z, "rec": rec,
                    "z_p0": z0, "rec_p0": rec0,
                    "enc_loss": np.array(enc_loss, np.float32),
                    "clf_loss": np.array(clf_loss, np.float32),
                    "logits0": logits0, "logits1": logits1, "dx": dx,
                    "H": np.array(H), "L": np.array(L),
                    "hidden": np.array(HIDDEN), "n_class": np.array(N_CLASS)})
    np.savez(out_path, **payload)
    print(f"port: enc loss {enc_loss:.6f}, clf loss {clf_loss:.6f}, "
          f"wrote {out_path}")


# ------------------------------------------------------------------ torch
def side_torch(out_path, in_path):
    src_dir = os.environ.get("STAMARKER_SRC")
    if not src_dir:
        raise SystemExit("set STAMARKER_SRC to the directory containing stamarker/")
    sys.path.insert(0, src_dir)
    import torch
    import torch.nn.functional as F
    from stamarker.modules import StackMLPModule, STAGATEClsModule, STAGATEModule

    npz = np.load(in_path)
    x = npz["x"]
    src, dst = npz["src"], npz["dst"]
    y = npz["y"].astype(np.int64)
    H, L = int(npz["H"]), int(npz["L"])
    hidden = tuple(int(v) for v in npz["hidden"])
    n_class = int(npz["n_class"])
    G = x.shape[1]
    edge_index = torch.as_tensor(np.stack([src, dst]), dtype=torch.long)
    yt = torch.as_tensor(y, dtype=torch.long)

    def run(dtype):
        # 1. the autoencoder step -------------------------------------
        model = STAGATEModule(G, [H, L]).to(dtype)
        with torch.no_grad():
            model.conv1.lin_src.copy_(torch.as_tensor(npz["p0_w1"], dtype=dtype))
            model.conv1.att_src.copy_(
                torch.as_tensor(npz["p0_a1s"], dtype=dtype).view(1, 1, H))
            model.conv1.att_dst.copy_(
                torch.as_tensor(npz["p0_a1d"], dtype=dtype).view(1, 1, H))
            model.conv2.lin_src.copy_(torch.as_tensor(npz["p0_w2"], dtype=dtype))
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        xt = torch.as_tensor(x, dtype=dtype)
        with torch.no_grad():
            z0, rec0 = model(xt, edge_index)      # the forward at p0
            z0 = z0.detach().cpu().numpy()
            rec0 = rec0.detach().cpu().numpy()
        opt.zero_grad()
        _z, rec = model(xt, edge_index)
        enc_loss = F.mse_loss(xt, rec)
        enc_loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        print(f"torch: |grad| {float(gnorm):.3f} ({dtype})")
        opt.step()
        with torch.no_grad():
            # conv3/conv4's linears are transposed views of conv2's/conv1's
            # (modules.py:206-209), so the master storage is conv1/conv2.
            z, rec = model(xt, edge_index)
            p1 = {"w1": model.conv1.lin_src.detach().cpu().numpy(),
                  "a1s": model.conv1.att_src.detach().reshape(H).cpu().numpy(),
                  "a1d": model.conv1.att_dst.detach().reshape(H).cpu().numpy(),
                  "w2": model.conv2.lin_src.detach().cpu().numpy()}
            z = z.detach().cpu().numpy()
            rec = rec.detach().cpu().numpy()

        # 2. the classifier step --------------------------------------
        clf = StackMLPModule(L, n_class, hidden_dims=list(hidden)).to(dtype)
        with torch.no_grad():
            for i, layer in enumerate(clf.classifier):
                # nn.Linear stores (out, in); the port's w_i is (in, out)
                layer.weight.copy_(torch.as_tensor(npz[f"c0_w{i}"],
                                                   dtype=dtype).T)
                layer.bias.copy_(torch.as_tensor(npz[f"c0_b{i}"], dtype=dtype))
        z_in = torch.as_tensor(npz["z"], dtype=dtype)
        opt2 = torch.optim.Adam(clf.parameters(), lr=1e-2)
        out = clf(z_in)
        clf_loss = F.cross_entropy(out["score"], yt)
        opt2.zero_grad()
        clf_loss.backward()
        opt2.step()
        logits0 = out["last_layer"].detach().cpu().numpy()
        with torch.no_grad():
            out1 = clf(z_in)
            c1 = {}
            for i, layer in enumerate(clf.classifier):
                c1[f"w{i}"] = layer.weight.detach().cpu().numpy().T
                c1[f"b{i}"] = layer.bias.detach().cpu().numpy()
            logits1 = out1["last_layer"].detach().cpu().numpy()

        # 3. the saliency map, in one backward ------------------------
        cls = STAGATEClsModule(model, clf)
        for p in cls.parameters():
            p.grad = None
        x_in = torch.as_tensor(x, dtype=dtype).clone()
        dx, scores = cls.get_saliency_map(x_in, edge_index)
        dx = dx.detach().cpu().numpy()
        scores = scores.detach().cpu().numpy()

        return {"z": z, "rec": rec, "z_p0": z0, "rec_p0": rec0,
                "enc_loss": np.array(enc_loss.detach().item()),
                "clf_loss": np.array(clf_loss.detach().item()),
                "logits0": logits0, "logits1": logits1, "saliency_logits": scores,
                "dx": dx,
                **{f"p1_{k}": v for k, v in p1.items()},
                **{f"c1_{k}": v for k, v in c1.items()}}

    out32 = run(torch.float32)
    out64 = run(torch.float64)
    np.savez(out_path, **out32, **{f"f64_{k}": v for k, v in out64.items()})
    print(f"torch: enc loss {float(out32['enc_loss']):.6f} "
          f"(f64 {float(out64['enc_loss']):.6f}), "
          f"clf loss {float(out32['clf_loss']):.6f} "
          f"(f64 {float(out64['clf_loss']):.6f})")


# ---------------------------------------------------------------- compare
def rel(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    scale = np.abs(b).max()
    return float(np.abs(a - b).max() / (scale if scale > 0 else 1.0))


def side_compare(port_path, torch_path):
    p = np.load(port_path)
    t = np.load(torch_path)
    rows = [("encoder loss", "enc_loss"),
            ("embedding z (p0)", "z_p0"), ("reconstruction (p0)", "rec_p0"),
            ("embedding z", "z"), ("reconstruction", "rec"),
            ("param w1", "p1_w1"), ("param a1s", "p1_a1s"),
            ("param a1d", "p1_a1d"), ("param w2", "p1_w2"),
            ("classifier loss", "clf_loss"),
            ("logits (c0)", "logits0"), ("logits (c1)", "logits1")]
    rows += [(f"param mlp w{i}", f"c1_w{i}") for i in range(4)]
    rows += [(f"param mlp b{i}", f"c1_b{i}") for i in range(4)]
    rows += [("saliency dx", "dx")]

    print(f"{'quantity':<18}{'port vs torch':>14}{'bar':>11}   verdict")
    bad, worst = 0, (0.0, "")
    for label, key in rows:
        err = rel(p[key], t[key])
        # torch's own f32-vs-f64 disagreement for this quantity, times 32
        floor = rel(t[key], t["f64_" + key])
        bar = max(32.0 * floor, 2e-6)
        ok = err <= bar
        bad += not ok
        ratio = err / bar
        worst = max(worst, (ratio, label))
        print(f"{label:<18}{err:>14.3e}{bar:>11.3e}   {'ok' if ok else 'FAIL'}"
              f"   (torch f32 vs f64 {floor:.1e})")

    # the two paths to the same logits: the saliency forward (encoder's own z)
    # and the classifier's forward on the exported z
    print(f"\nsaliency-side logits vs c1 logits "
          f"{rel(t['saliency_logits'], t['logits1']):.1e} (torch, both at c1)")
    print(f"{p['x'].shape[0]} spots, {int(p['src'].size)} edges; "
          f"encoder step p0->p1 moved w1 by {rel(p['p0_w1'], p['p1_w1']):.2e} "
          "of its own scale")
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
