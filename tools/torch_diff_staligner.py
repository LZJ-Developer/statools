"""STAligner: upstream's torch model against the port, from identical weights.

`tests/check_staligner.py` compares the port to a float64 transcription of the
triplet term. This compares it to the vendored code itself -- the same GATConv
parameters a torch optimizer holds, the same edge list, the same triplet index
arrays, one joint step each -- and then compares the embedding, the
reconstruction, the two loss terms, the joint clip and every parameter delta.

The bar is torch's own float32-versus-float64 gap for the same quantity, so the
tolerance is the backend's rounding rather than a number chosen to pass.

Two interpreters, because no environment holds both stacks: the port needs
`wgpu` (python >= 3.11), upstream needs torch + torch_geometric. Only raw
float32 in an `.npz` crosses; neither side imports the other's stack.

    python -m tools.torch_diff_staligner --side port    --out /tmp/a_port.npz
    STALIGNER_SRC=/path/to/algorithms/packages/staligner/STAligner \\
        torch-env/bin/python tools/torch_diff_staligner.py \\
        --side torch --out /tmp/a_torch.npz --in /tmp/a_port.npz
    python -m tools.torch_diff_staligner --side compare --out /tmp/a_port.npz \\
        --b /tmp/a_torch.npz

STALIGNER_SRC is the directory containing the `STAligner` package directory.

Starting weights are the **port's** initialisation, read off the device and
copied into torch: the port's `Epoch.__init__` draws its xavier-normal weights
from a numpy RandomState the torch side cannot reproduce, and a diff test needs
one starting point, not two.

What upstream does in one epoch of the joint phase (``train_STAligner.py``,
train_STAligner lines 220-236)::

    z, out = model(data.x, data.edge_index)
    mse = F.mse_loss(data.x, out)
    tri = TripletMarginLoss(margin=1.0, p=2, reduction='mean')(z[a], z[p], z[n])
    loss = mse + tri
    loss.backward()
    clip_grad_norm_(model.parameters(), gradient_clipping=5.)
    optimizer.step()                       # Adam(lr=1e-3, weight_decay=1e-4)

The pretraining phase that precedes it in upstream (``train_STAGATE``) is the
same reconstruction step without the triplet, and the port's `Epoch` covers it
under `tools/torch_diff_stagate.py`; this tool starts from given weights and
takes the joint step only. The triplet indices are data: upstream builds them
with `create_dictionary_mnn` + `acquire_pairs`, which neither side implements
here, so this tool draws them once and hands the same arrays to both sides.

The port's objective lives on the embedding (``Epoch.backward(dz_extra=...)``),
upstream's lives on the loss graph; both are the same derivative, which is what
the "triplet dz" row checks on its own, before the encoder.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

N, G, H, L, T = 200, 80, 16, 6, 48


def graph(n=N, dim=3, k=6, seed=1):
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


def make_data(seed=21):
    rng = np.random.RandomState(seed)
    src, dst = graph()
    x = rng.rand(N, G).astype(np.float32)
    # a third of the triples are already past the margin (the reference draws
    # random rows at margin 1.0), so the clamp sends no gradient for them
    anchor = rng.randint(0, N, T)
    positive = rng.randint(0, N, T)
    negative = rng.randint(0, N, T)
    return x, src, dst, anchor, positive, negative


# ------------------------------------------------------------------- port
def side_port(out_path):
    from statools.kernels.stagate_epoch import Epoch
    from statools.kernels.staligner import Triplets

    x, src, dst, anchor, positive, negative = make_data()
    ep = Epoch(x, src.astype(np.int32), dst.astype(np.int32), H=H, L=L, seed=7,
               lr=1e-3, wd=1e-4, max_norm=5.0)
    print("adapter:", ep.dev.adapter.info.get("device"))
    blank = np.zeros((N, L), np.float32)
    trip = Triplets(ep.dev, blank, anchor, positive, negative, margin=1.0,
                    tag="tri")
    p0 = {k: ep.dev.read(k, ep.shape[k], ep.p) for k in ep.shape}

    ep.forward()
    z = ep.dev.read("z", (N, L))
    tri_loss = trip.grad(z)
    ep.backward(dz_extra="tri_dz")
    ep.update()
    stat = ep.dev.read("stat", (4,))

    payload = {f"p0_{k}": v for k, v in p0.items()}
    payload.update({f"p1_{k}": ep.dev.read(k, ep.shape[k], ep.p)
                    for k in ep.shape})
    payload["z"] = z
    payload["rec"] = ep.dev.read("rec", (N, G), ep.b)
    payload["tri"] = np.array(tri_loss)
    payload["mse"] = np.array(float(stat[0]))
    payload["total"] = np.array(float(stat[0]) + tri_loss)
    payload["norm"] = np.array(float(stat[1]))
    payload["scale"] = np.array(float(stat[2]))
    payload["dz"] = trip.dz()
    payload["x"] = x
    payload["src"], payload["dst"] = src, dst
    for k, v in (("a", anchor), ("p", positive), ("n", negative)):
        payload["tri_" + k] = v
    np.savez(out_path, **payload)
    print(f"port: {src.size} edges, {T} triplets, wrote {out_path}")


# ------------------------------------------------------------------ torch
def side_torch(out_path, in_path):
    src_dir = os.environ.get("STALIGNER_SRC")
    if not src_dir:
        raise SystemExit("set STALIGNER_SRC to the directory containing "
                         "the STAligner package directory")
    sys.path.insert(0, src_dir)
    import torch
    import torch.nn.functional as F
    from STAligner.STALIGNER import STAligner
    from torch.nn.utils import clip_grad_norm_

    d = np.load(in_path)
    x = d["x"]
    src, dst = d["src"], d["dst"]
    idx = [torch.as_tensor(d["tri_" + k].astype(np.int64)) for k in "apn"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def run(dtype):
        xT = torch.as_tensor(x, dtype=dtype, device=dev)
        edge = torch.as_tensor(np.stack([src, dst]), dtype=torch.long).to(dev)
        model = STAligner([G, H, L]).to(dev, dtype)
        with torch.no_grad():
            # conv1.lin_dst is lin_src (gat_conv.py:99) and conv3/conv4 take
            # theirs from conv2/conv1 inside forward (STALIGNER.py:29-32)
            model.conv1.lin_src.copy_(torch.as_tensor(d["p0_w1"], dtype=dtype))
            model.conv1.att_src.copy_(
                torch.as_tensor(d["p0_a1s"], dtype=dtype).view(1, 1, -1))
            model.conv1.att_dst.copy_(
                torch.as_tensor(d["p0_a1d"], dtype=dtype).view(1, 1, -1))
            model.conv2.lin_src.copy_(torch.as_tensor(d["p0_w2"], dtype=dtype))
        # train_STAligner.py:160 -- Adam(lr, weight_decay) over the model
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4,
                               foreach=False)
        opt.zero_grad()
        z, out = model(xT, edge)
        mse = F.mse_loss(xT, out)
        tri = torch.nn.TripletMarginLoss(margin=1.0, p=2, reduction="mean")(
            z[idx[0]], z[idx[1]], z[idx[2]])
        # d(triplet)/dz on its own: the port builds this gradient from its own
        # buffers, upstream from the loss graph, and it is the one term where
        # the two can disagree without the loss value showing it
        dz, = torch.autograd.grad(tri, z, retain_graph=True)
        loss = mse + tri
        loss.backward()
        params = list(model.parameters())
        nrm = float(torch.sqrt(sum((p.grad.detach() ** 2).sum()
                                   for p in params if p.grad is not None)))
        clip_grad_norm_(params, 5.0)
        opt.step()

        with torch.no_grad():
            return {
                "z": z.detach().cpu().numpy(),
                "rec": out.detach().cpu().numpy(),
                "mse": np.array(float(mse)),
                "tri": np.array(float(tri)),
                "total": np.array(float(loss)),
                "norm": np.array(nrm),
                # clip_grad_norm_'s coefficient: min(1, max_norm / (norm+1e-6))
                "scale": np.array(min(1.0, 5.0 / (nrm + 1e-6))),
                "dz": dz.cpu().numpy(),
                "p1_w1": model.conv1.lin_src.detach().cpu().numpy(),
                "p1_a1s": model.conv1.att_src.detach().cpu().numpy().reshape(-1),
                "p1_a1d": model.conv1.att_dst.detach().cpu().numpy().reshape(-1),
                "p1_w2": model.conv2.lin_src.detach().cpu().numpy(),
            }

    out32 = run(torch.float32)
    out64 = run(torch.float64)
    np.savez(out_path, **out32, **{f"f64_{k}": v for k, v in out64.items()})
    print(f"torch ({dev}): loss {float(out32['total']):.6f} "
          f"(f64 {float(out64['total']):.6f}), "
          f"grad norm {float(out32['norm']):.4f}")


# ---------------------------------------------------------------- compare
def rel(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    scale = np.abs(b).max() if b.size else 0.0
    return float(np.abs(a - b).max() / (scale if scale > 0 else 1.0))


def side_compare(port_path, torch_path):
    p = np.load(port_path)
    t = np.load(torch_path)
    rows = [("embedding z", "z"), ("reconstruction", "rec"),
            ("loss mse", "mse"), ("loss triplet", "tri"), ("loss total", "total"),
            ("clip norm", "norm"), ("clip scale", "scale"),
            ("triplet dz", "dz")]
    params = ("w1", "a1s", "a1d", "w2")
    rows += [(f"delta {k}", f"p1_{k}") for k in params]
    print(f"{'quantity':<16}{'port vs torch':>14}{'bar':>11}   verdict")
    bad, worst = 0, (0.0, "")
    for label, key in rows:
        if key.startswith("p1_"):
            # the step the optimiser took, not its endpoint: a first Adam step
            # is sign-like, so the weight itself would hide it under a ~40x
            # larger number
            p0 = key.replace("p1_", "p0_")
            a, b, b64 = (p[key] - p[p0], t[key] - p[p0], t["f64_" + key] - p[p0])
        else:
            a, b, b64 = p[key], t[key], t["f64_" + key]
        err = rel(a, b)
        # torch's own f32-vs-f64 disagreement for this quantity, times 32 below
        floor = rel(b, b64)
        bar = max(32.0 * floor, 2e-6)
        ok = err <= bar
        bad += not ok
        worst = max(worst, (err / bar, label))
        print(f"{label:<16}{err:>14.3e}{bar:>11.3e}   "
              f"{'ok' if ok else 'FAIL'}   (torch f32 vs f64 {floor:.1e})")
    print(f"\ngraph {int(p['src'].size)} edges over {N} spots, {T} triplets; "
          f"loss triplet port-vs-torch {float(t['tri']):.6f}, "
          f"mse {float(t['mse']):.6f}")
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
