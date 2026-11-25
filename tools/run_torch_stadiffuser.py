"""STADiffuser's autoencoder on the torch side, on the port's own matrix.

``run_l2_stadiffuser.py`` reports a per-gene reconstruction Pearson of 0.111
after 30 epochs, and the acceptance row records that as undistinguished: either
the port is wrong, or a 32-d latent does not reconstruct this matrix and the
bar was never reachable. The two readings have different consequences -- one is
a kernel to fix, the other is a readout to re-derive -- and only a run of the
authors' own model on the same numbers tells them apart.

So this file runs ``vae.SpaAE`` + ``pipeline.train_autoencoder`` unchanged,
with the matrix and edge set chosen explicitly:

``--x prep``   the port's ``stagate._prepare`` output (log-normalized, 3,000
               HVG) -- what ``run_l2_stadiffuser.py`` trains on;
``--x tut``    the tutorial h5ad's own ``X`` -- what ``cli.py`` trains on, which
               for this file is raw counts (89% zeros, max 260).

``--edges port`` uses ``stagate._graph(coords, 150)`` (radius graph + self
loops); ``--edges tut`` uses the h5ad's ``uns['spatial_net']`` plus the identity,
which is what ``pipeline.prepare_dataset`` does.

It also prints two ceilings for the same matrix, because "0.111" means nothing
without them: PCA(32) (the best rank-32 linear reconstruction in MSE) and the
least-squares decoder for the latent the model itself learned. A per-gene
Pearson at or near both is the bottleneck, not the training.

The inputs come from ``tools/stadiffuser_inputs.py`` (run once in the statools
environment): the pair shares a file instead of importing across environments,
which is how every torch/port comparison here is wired -- one side writes the
tensors both must agree on, and neither has to be importable from the other.
Runs in whatever torch environment the machine has, next to the torch-free one:

    python tools/stadiffuser_inputs.py --out /tmp/stadiffuser_inputs.npz
    torch-env/bin/python tools/run_torch_stadiffuser.py --epochs 30
    torch-env/bin/python tools/run_torch_stadiffuser.py --epochs 30 --x tut
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream" / "stadiffuser" / "STADiffuser"
if str(UPSTREAM) not in sys.path:
    sys.path.append(str(UPSTREAM))

import torch  # noqa: E402  (after the path setup, deliberately)
from stadiffuser import cli as up_cli  # noqa: E402
from stadiffuser import pipeline as up_pipeline  # noqa: E402
from torch_geometric.data import Data  # noqa: E402


def pearson_cols(a, b):
    """The same metric the port's driver prints: one Pearson per column."""
    a = a - a.mean(0, keepdims=True)
    b = b - b.mean(0, keepdims=True)
    den = np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))
    den[den == 0] = np.nan
    return (a * b).sum(0) / den


def report(name, x, rec):
    r = pearson_cols(rec, x)
    q = np.nanpercentile(r, [25, 50, 75])
    print(f"  {name:<24s} per-gene Pearson median {q[1]:.3f} "
          f"[IQR {q[0]:.3f}-{q[2]:.3f}]")
    return float(q[1])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--x", choices=["prep", "tut"], default="prep")
    ap.add_argument("--edges", choices=["port", "tut"], default="port")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--npz", default="/tmp/stadiffuser_inputs.npz",
                    help="written by tools/stadiffuser_inputs.py")
    ap.add_argument("--out", default=None, help="write the numbers as JSON")
    args = ap.parse_args(argv)

    packed = np.load(args.npz)
    matrix = np.asarray(packed[f"x_{args.x}"], np.float32)
    edge_index = np.stack([packed[f"edge_{args.edges}_src"],
                           packed[f"edge_{args.edges}_dst"]]).astype(np.int64)

    n, G = matrix.shape
    n_edges = int(edge_index.shape[1])

    print(f"{n} spots x {G} genes from X[{args.x}], {n_edges} directed edges "
          f"from {args.edges}; median degree "
          f"{np.median(np.bincount(edge_index[0], minlength=n)):g}")
    print(f"  matrix: max {matrix.max():.3f}, zero fraction "
          f"{float((matrix == 0).mean()):.3f}, mean {matrix.mean():.3f}")

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    data_obj = Data(x=torch.FloatTensor(matrix),
                    edge_index=torch.LongTensor(edge_index))
    model = up_cli.build_autoencoder(input_dim=G, gat_dim=[512, 32],
                                     block_out_dims=[32, 32]).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"  SpaAE gat_dim [512, 32], blocks [32, 32]: {n_par:,} parameters")

    t0 = time.perf_counter()
    _, losses = up_pipeline.train_autoencoder(
        [data_obj.to(device)], model, n_epochs=args.epochs, device=device,
        save_dir=None)
    elapsed = time.perf_counter() - t0
    if losses:
        step = max(1, len(losses) // 4)
        trace = [round(float(np.mean(losses[i:i + step])), 4)
                 for i in range(0, len(losses), step)]
        print(f"  trained {args.epochs} epochs in {elapsed:.1f} s, MSE per "
              f"quarter {trace[:4]}")

    model.eval()
    with torch.no_grad():
        latent, recon = model(data_obj.x.to(device),
                              data_obj.edge_index.to(device))
    z = latent.detach().cpu().numpy()
    rec = recon.detach().cpu().numpy()
    print(f"\n  recon {rec.shape}, latent {z.shape}")
    out = {"x": args.x, "edges": args.edges, "epochs": args.epochs,
           "n": int(n), "genes": int(G), "edges_n": n_edges,
           "seconds": round(elapsed, 1), "latent": list(z.shape),
           "mse_first": float(losses[0]) if losses else None,
           "mse_last": float(losses[-1]) if losses else None}

    out["pearson_recon"] = report("model recon", matrix, rec)

    # The latent is 32-d whatever the decoder does: if a least-squares map from
    # it to the genes also lands here, the information is not in the latent.
    A = np.hstack([z, np.ones((n, 1))]).astype(np.float64)
    coef, *_ = np.linalg.lstsq(A, matrix.astype(np.float64), rcond=None)
    out["pearson_latent_lstsq"] = report("best decoder of latent",
                                         matrix, (A @ coef).astype(np.float32))

    from sklearn.decomposition import PCA
    pca = PCA(n_components=min(32, n - 1, G), random_state=0)
    rec_pca = pca.inverse_transform(pca.fit_transform(matrix))
    out["pearson_pca32"] = report("PCA(32) ceiling", matrix, rec_pca)
    out["pca_explained"] = float(np.sum(pca.explained_variance_ratio_))

    print(f"\n  {args.epochs} epochs of the authors' model on this matrix give "
          f"per-gene Pearson {out['pearson_recon']:.3f}; a 32-d linear "
          f"bottleneck tops out at {out['pearson_pca32']:.3f}")
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
