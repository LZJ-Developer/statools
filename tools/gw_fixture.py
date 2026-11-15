"""Generate the POT fixture ``check_gw.py`` cross-checks against.

Run this with an interpreter that has POT -- the wgpu interpreter does not,
and that is the point: the plan in the fixture was produced by
``ot.gromov.semirelaxed_fused_gromov_wasserstein`` itself, not by this port's
transcription of it::

    <pot-python> -m tools.gw_fixture

Writes ``C1.npy``, ``C2.npy``, ``M.npy``, ``p.npy``, ``plan.npy``,
``loss.npy`` and ``meta.json`` to ``--out`` (default ``/tmp/gw_fixture``).
The inputs are the same generator and seed as ``check_gw.py``'s small case, so
the device can be run on exactly what POT saw rather than on a lookalike.
"""
import argparse
import json
import os

import numpy as np
import ot


def dist(A, B):
    """Euclidean distances, the mm form (as ot.dist computes them)."""
    A = np.asarray(A, np.float64)
    B = np.asarray(B, np.float64)
    d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * (A @ B.T)
    np.maximum(d2, 0.0, out=d2)
    return np.sqrt(d2)


def make(n1, n2, dlat=30, seed=0):
    """The check's generator: 2D tissue positions, 30-d latents, uniform p."""
    rng = np.random.RandomState(seed)
    lat1 = rng.normal(size=(n1, dlat))
    lat2 = rng.normal(size=(n2, dlat)) * 0.9 + 0.1
    xy1 = rng.uniform(0, 100, (n1, 2))
    xy2 = rng.uniform(0, 100, (n2, 2))
    M = dist(lat1, lat2)
    D1 = dist(xy1, xy1)
    D2 = dist(xy2, xy2)
    D1 = D1 / D1[D1 > 0].max() * M.max()
    D2 = D2 / D2[D2 > 0].max() * M.max()
    return D1, D2, M, np.ones(n1) / n1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/gw_fixture")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--m", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--alpha", type=float, default=0.5)
    args = ap.parse_args()
    m = args.n if args.m is None else args.m
    os.makedirs(args.out, exist_ok=True)
    C1, C2, M, p = make(args.n, m, seed=args.seed)
    G, log = ot.gromov.semirelaxed_fused_gromov_wasserstein(
        M, C1, C2, p=p, alpha=args.alpha, log=True)
    for name, arr in (("C1", C1), ("C2", C2), ("M", M), ("p", p),
                      ("plan", G), ("loss", np.array(log["loss"]))):
        np.save(os.path.join(args.out, name + ".npy"), arr)
    meta = {"n1": args.n, "m": int(m), "seed": args.seed, "alpha": args.alpha,
            "iters": len(log["loss"]) - 1, "cost": float(log["loss"][-1]),
            "ot_version": ot.__version__, "numpy_version": np.__version__}
    with open(os.path.join(args.out, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta, indent=2))
    print(f"wrote {args.out}/{C1.shape}/{C2.shape}/{M.shape}")


if __name__ == "__main__":
    main()
