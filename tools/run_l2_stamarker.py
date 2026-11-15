"""L2 for stamarker on the tutorial's own data: Human DLPFC 151507.

Tutorial 1 reports ARI 0.5282 for 151507 (42, the autoencoder ensemble the
tutorial uses is 5 members; the paper's is 20). This runs **one** member -- the
leaky attention autoencoder, its 30-d embedding clustered at 7 with mclust --
and scores it against the authors' layer annotation, so the number says whether
the model itself is right, not whether the ensemble is.

    python tools/run_l2_stamarker.py [n_epochs]

Deviations from the tutorial, in order of how much they move the number:
ensemble size (1 here vs 5), member seed, and the clustering call (mclust EEE
at exactly 7 here; the tutorial uses its own consensus).
"""
import sys
import time

import anndata as ad
import numpy as np
from _data import data
from sklearn.metrics import adjusted_rand_score

from statools.kernels.stagate_epoch import Epoch
from statools.stagate import _cluster, _graph, _prepare, _resolve_radius

SPOTS = data("dlpfc/DLPFC_151507.h5ad")
TRUTH = (data("tutorial/stagate/Data/DLPFC_annotations/151507_truth.txt"))
TUTORIAL_ARI = 0.5282       # STAMarker tutorial, Human-DLPFC-10x-Visum
N_DOMAINS = 7


def truth_labels(path, obs_names):
    raw = {}
    with open(path) as fh:
        for line in fh:
            barcode, layer = line.rstrip("\n").split("\t")
            if layer:
                raw[barcode] = layer
    return np.array([raw.get(b, "") for b in obs_names])


def main(argv):
    epochs = int(argv[1]) if len(argv) > 1 else 400
    adata = ad.read_h5ad(SPOTS)
    x = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    coords = np.asarray(adata.obsm["spatial"])
    truth = truth_labels(TRUTH, list(adata.obs_names))
    keep = truth != ""
    print(f"{x.shape[0]} spots x {x.shape[1]} genes, {keep.sum()} labelled, "
          f"{len(set(truth[keep]))} layers")

    matrix, _ = _prepare(np.asarray(x, np.float32), 3000, "seurat")
    radius, _ = _resolve_radius(coords, None)
    src, dst, _degree, median_degree = _graph(coords, radius)
    print(f"graph: radius {radius}, {src.size} directed edges, "
          f"median degree {median_degree}")

    t0 = time.perf_counter()
    ep = Epoch(matrix, src, dst, H=512, L=30, activation="leaky",
               lr=1e-3, wd=0.0, max_norm=5.0, seed=42)
    for _ in range(epochs):
        ep.epoch()
    ep.bind()
    z = ep.dev.read("z", (matrix.shape[0], 30), ep.b)
    labels, _summary = _cluster(z, N_DOMAINS, None)
    seconds = time.perf_counter() - t0

    ari = adjusted_rand_score(truth[keep], np.asarray(labels)[keep])
    print(f"\n{'tutorial (5 members)':>22s}  ARI {TUTORIAL_ARI:.4f}")
    print(f"{'port (1 member)':>22s}  ARI {ari:.4f}   "
          f"{epochs} epochs, {seconds:.1f} s")
    print(f"{'domain sizes':>22s}  {np.bincount(np.asarray(labels)).tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
