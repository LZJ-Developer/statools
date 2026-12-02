"""STAGATE: torch's own model against the port, from identical weights.

`tests/check_epoch.py` compares the port to a float64 transcription of the
formulae. This compares it to the upstream code itself -- the same Parameter
objects torch optimises, the same edge list, one Adam step each -- and then
compares the embedding, the reconstruction and every parameter delta.

The bar is torch's own float32-versus-float64 gap for the same quantity, so the
tolerance is the backend's rounding rather than a number chosen to pass.

Two interpreters, because no environment holds both stacks: the port needs
`wgpu` (python >= 3.11), upstream needs torch + torch_geometric. They exchange
the parameters and the results as raw float32 in an `.npz`, so neither side
sees the other's arithmetic.

    python -m tools.torch_diff_stagate --side port    --out /tmp/s_port.npz
    STAGATE_SRC=/path/to/src torch-env/bin/python tools/torch_diff_stagate.py \\
        --side torch --out /tmp/s_torch.npz --in /tmp/s_port.npz
    python -m tools.torch_diff_stagate --side compare --out /tmp/s_port.npz \\
        --b /tmp/s_torch.npz

STAGATE_SRC is the directory containing `STAGATE_pyG/`.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def synthetic(seed=11, n=900, G=800, H=256, L=16):
    """A jittered grid and three expression blobs, at the model's own shape."""
    rng = np.random.RandomState(seed)
    side = int(np.ceil(np.sqrt(n)))
    gy, gx = np.meshgrid(np.arange(side), np.arange(side))
    coords = np.stack([gx.ravel(), gy.ravel()], -1)[:n].astype(np.float64)
    coords += rng.normal(scale=0.02, size=coords.shape)
    blob = np.repeat(np.arange(3), n // 3 + 1)[:n]
    x = rng.poisson(2.0, size=(n, G)).astype(np.float32)
    x[:, :60] += blob[:, None] * 3.0
    x = np.log1p(x / x.sum(1, keepdims=True) * 1e4).astype(np.float32)
    return x, coords, H, L


def graph(coords, radius=1.5):
    from statools.stagate import _radius_graph

    src, dst, _degree, _median = _radius_graph(coords, radius)
    return src.astype(np.int64), dst.astype(np.int64)


# ------------------------------------------------------------------- port
def side_port(out_path, seed=11):
    from statools.kernels.stagate_epoch import Epoch

    x, coords, H, L = synthetic(seed=seed)
    src, dst = graph(coords)
    ep = Epoch(x, src.astype(np.int32), dst.astype(np.int32), H=H, L=L, seed=5)
    p0 = {k: ep.dev.read(k, shape).copy() for k, shape in ep.shape.items()}
    ep.epoch()
    payload = {f"p0_{k}": v for k, v in p0.items()}
    payload.update({f"p1_{k}": ep.dev.read(k, shape)
                    for k, shape in ep.shape.items()})
    payload["z"] = ep.dev.read("z", (ep.n, L))
    payload["rec"] = ep.dev.read("rec", (ep.n, ep.G))
    payload["x"] = x
    payload["src"] = src
    payload["dst"] = dst
    np.savez(out_path, **payload)
    print(f"port: {len(src)} edges, wrote {out_path}")


# ------------------------------------------------------------------ torch
def side_torch(out_path, in_path):
    src_ = os.environ.get("STAGATE_SRC")
    if not src_:
        raise SystemExit("set STAGATE_SRC to the directory containing STAGATE_pyG/")
    sys.path.insert(0, src_)
    import torch
    import torch.nn.functional as F
    from STAGATE_pyG.STAGATE import STAGATE

    z = np.load(in_path)
    x = z["x"]
    src, dst = z["src"], z["dst"]
    H, L = int(z["p0_w1"].shape[1]), int(z["p0_w2"].shape[1])
    G = int(z["p0_w1"].shape[0])

    def run(dtype):
        model = STAGATE([G, H, L]).to(dtype)
        with torch.no_grad():
            model.conv1.lin_src.copy_(torch.as_tensor(z["p0_w1"], dtype=dtype))
            model.conv1.att_src.copy_(
                torch.as_tensor(z["p0_a1s"], dtype=dtype).view(1, 1, H))
            model.conv1.att_dst.copy_(
                torch.as_tensor(z["p0_a1d"], dtype=dtype).view(1, 1, H))
            model.conv2.lin_src.copy_(torch.as_tensor(z["p0_w2"], dtype=dtype))
            # conv2/conv4 run with attention=False and conv3 is tied to conv1's
            # vectors (STAGATE.py:29-33), so there is one attention pair.
            for conv in (model.conv2, model.conv3, model.conv4):
                conv.att_src.zero_()
                conv.att_dst.zero_()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        edge_index = torch.as_tensor(np.stack([src, dst]), dtype=torch.long)
        xt = torch.as_tensor(x, dtype=dtype)
        opt.zero_grad()
        h2, h4 = model(xt, edge_index)
        loss = F.mse_loss(xt, h4)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        with torch.no_grad():
            return {
                "z": h2.detach().cpu().numpy(),
                "rec": h4.detach().cpu().numpy(),
                # `lin_dst` is `lin_src` (STAGATE.py:99): four tensors
                "p1_w1": model.conv1.lin_src.detach().cpu().numpy(),
                "p1_a1s": model.conv1.att_src.detach().cpu().numpy().reshape(H),
                "p1_a1d": model.conv1.att_dst.detach().cpu().numpy().reshape(H),
                "p1_w2": model.conv2.lin_src.detach().cpu().numpy(),
                "loss": np.array(float(loss)),
            }

    out32 = run(torch.float32)
    out64 = run(torch.float64)
    np.savez(out_path, **out32, **{f"f64_{k}": v for k, v in out64.items()})
    print(f"torch: loss {float(out32['loss']):.6f} (f64 {float(out64['loss']):.6f})")


# ---------------------------------------------------------------- compare
def rel(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    scale = np.abs(b).max()
    return float(np.abs(a - b).max() / (scale if scale > 0 else 1.0))


def side_compare(port_path, torch_path):
    p = np.load(port_path)
    t = np.load(torch_path)
    rows = [("embedding z", "z"), ("reconstruction", "rec"),
            ("param w1", "p1_w1"), ("param a1s", "p1_a1s"),
            ("param a1d", "p1_a1d"), ("param w2", "p1_w2")]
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
    edges, n = int(p["src"].size), int(p["x"].shape[0])
    print(f"\ngraph {edges} edges = {edges - n} radius + {n} self-loops; "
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
    ap.add_argument("--seed", type=int, default=11,
                    help="the port side's data draw; one seed is one anecdote")
    args = ap.parse_args()
    if args.side == "port":
        side_port(args.out, args.seed)
        return 0
    if args.side == "torch":
        side_torch(args.out, args.inp)
        return 0
    return side_compare(args.out, args.b)


if __name__ == "__main__":
    raise SystemExit(main())
