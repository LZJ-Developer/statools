"""Model-level diff test: the port and upstream pyG STAGATE, same data.

Not part of acceptance -- it needs the CUDA-era stack (torch + torch_geometric)
that the port exists to avoid -- but it is the check that answers "does this
port compute the same model", as opposed to `check_epoch.py`, which answers
"does this port compute the function it says it computes".

No environment has both stacks (the port needs wgpu, upstream needs torch), so
the two sides are run separately and compared by a third call:

    python -m tools.upstream_diff_stagate --side port --out /tmp/p.json
    STAGATE_SRC=/path/to/src torch-env/bin/python tools/upstream_diff_stagate.py \
        --side upstream --out /tmp/u.json
    python -m tools.upstream_diff_stagate --side compare --out /tmp/p.json --b /tmp/u.json

STAGATE_SRC is the upstream project directory (the one containing the
`STAGATE_pyG` package directory). The
interesting outcome is not bit agreement (the initialisations differ) but
whether the two implementations reach the same conclusion, including the same
*absence* of structure when the data has none.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np


def synthetic(seed=7):
    rng = np.random.RandomState(seed)
    centres = np.array([[0.0, 0.0], [260.0, 0.0], [130.0, 220.0]])
    truth = np.repeat(np.arange(3), 150)
    coords = centres[truth] + rng.normal(scale=9.0, size=(450, 2))
    x = rng.poisson(2.0, size=(450, 400)).astype(np.float32)
    x[:, :90] += truth[:, None] * 4.0
    xn = np.log1p(x / x.sum(1, keepdims=True) * 1e4).astype(np.float32)
    return xn, coords, truth


def structure(z, truth):
    cs = np.stack([z[truth == k].mean(0) for k in range(3)])
    return {
        "centroid_dist": np.linalg.norm(cs[:, None] - cs[None], axis=-1).round(2).tolist(),
        "within_spread": [round(float(np.linalg.norm(z[truth == k] - cs[k], axis=1).mean()), 2)
                          for k in range(3)],
    }


def mclust_counts(z):
    from mclust_py import Mclust
    fit = Mclust(np.asarray(z), G=[3], model_names=("EEE",), control=None)
    lab = np.asarray(fit.classification).astype(int)
    return np.bincount(lab, minlength=4)[1:].tolist()


def upstream(xn, coords):
    src = os.environ.get("STAGATE_SRC")
    if not src:
        raise SystemExit("set STAGATE_SRC to the directory containing STAGATE_pyG/")
    sys.path.insert(0, src)
    import anndata as ad
    from STAGATE_pyG import train_STAGATE
    from STAGATE_pyG.utils import Cal_Spatial_Net

    a = ad.AnnData(xn)
    a.obsm["spatial"] = coords
    Cal_Spatial_Net(a, rad_cutoff=3, verbose=False)
    edges = len(a.uns["Spatial_Net"])
    train_STAGATE(a, hidden_dims=[512, 30], n_epochs=150, lr=1e-3,
                  random_seed=7, verbose=False, device="cpu")
    return np.asarray(a.obsm["STAGATE"]), edges


def port(xn, coords):
    """The model only: both sides get the same normalised matrix, so the
    comparison is not confounded by two different preprocessing orders."""
    from statools.kernels.stagate_epoch import Epoch
    from statools.stagate import _radius_graph as _graph  # the entry's builder

    # Reuse it rather than rebuild: the port's graph is G + I (a spot attends to
    # itself, exactly as the upstream Data object is), and a hand-built radius
    # mask that omits the self-loops halves the embedding's within-blob spread.
    src, dst, _degree, _median = _graph(coords, 3)
    ep = Epoch(xn, src.astype(np.int32), dst.astype(np.int32), H=512, L=30, seed=7)
    for _ in range(150):
        ep.epoch()
    return np.asarray(ep.dev.read("z", (len(xn), 30))), len(src)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", choices=("port", "upstream", "compare"), required=True)
    ap.add_argument("--out", required=True, help="where this side writes / reads its JSON")
    ap.add_argument("--b", help="the other side's JSON, for --side compare")
    args = ap.parse_args()

    if args.side == "compare":
        with open(args.out) as fh:
            a = json.load(fh)["port"]
        with open(args.b) as fh:
            b = json.load(fh)["upstream"]
        worst = max(abs(a["centroid_dist"][p][q] - b["centroid_dist"][p][q])
                    for p in range(3) for q in range(3))
        # Upstream stores G; PyG adds the self-loops inside message passing, and
        # the port's builder adds them up front. So the correct relation is
        # "port edges == stored edges + one loop per spot", not equality.
        same_edge = a["edges"] == b["edges"] + 450
        print(json.dumps({"port": a, "upstream": b}, indent=2))
        print(f"\ncentroid distances agree within {worst:.2f} of upstream; graph edges "
              f"{'G + I as expected' if same_edge else 'DIFFER'} "
              f"(port {a['edges']} = upstream {b['edges']} + {a['edges'] - b['edges']} loops; "
              f"450 spots)")
        return 0 if (worst < 1.5 and same_edge) else 1

    xn, coords, truth = synthetic()
    z, edges = (port if args.side == "port" else upstream)(xn, coords)
    payload = {args.side: {"edges": edges, **structure(z, truth), "mclust": mclust_counts(z)}}
    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
