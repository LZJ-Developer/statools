"""The two input tensors STADiffuser's L2 pair needs, written once.

The torch reference environment is Python 3.10 and ``statools`` requires 3.11
(``tomllib``), so the port's preprocessing cannot be imported from the torch
side. This writes what both sides must agree on into one ``.npz`` -- the matrix
in both preparations, and both edge sets -- so the pair runs on identical
numbers without either environment importing the other.

    python tools/stadiffuser_inputs.py --out /tmp/stadiffuser_inputs.npz

``x_prep`` is ``stagate._prepare`` (log-normalized, 3,000 HVG: what the port's
driver trains on); ``x_tut`` is the h5ad's own ``X`` (what ``cli.py`` trains
on, raw counts for this file). ``edge_*_src``/``edge_*_dst`` are the port's
radius graph (self-loops included) and the h5ad's ``uns['spatial_net']`` (self
loops added, as ``pipeline.prepare_dataset`` does).
"""
import argparse
from pathlib import Path

import anndata as ad
import numpy as np
from _data import data

from statools.stagate import _prepare
from statools.stagate import _radius_graph as _graph

H5 = "tutorial/stadiffuser/adata_raw.h5ad"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/stadiffuser_inputs.npz")
    args = ap.parse_args(argv)

    adata = ad.read_h5ad(data(H5))
    raw = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    coords = np.asarray(adata.obsm["spatial"], np.float64)
    prep, _ = _prepare(np.asarray(raw, np.float32), 3000, "seurat")

    src, dst, _deg, _med = _graph(coords, 150.0)

    net = adata.uns["spatial_net"]
    ids = {name: i for i, name in enumerate(adata.obs_names)}
    a = np.array([ids[c] for c in net["Cell1"]], np.int64)
    b = np.array([ids[c] for c in net["Cell2"]], np.int64)
    loops = np.arange(coords.shape[0], dtype=np.int64)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        x_prep=np.asarray(prep, np.float32),
        x_tut=np.asarray(raw, np.float32),
        edge_port_src=src.astype(np.int64), edge_port_dst=dst.astype(np.int64),
        edge_tut_src=np.concatenate([a, loops]),
        edge_tut_dst=np.concatenate([b, loops]),
        coords=coords,
    )
    print(f"wrote {args.out}: x_prep {np.shape(prep)}, x_tut {np.shape(raw)}, "
          f"port edges {src.size}, tutorial edges {a.size + loops.size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
