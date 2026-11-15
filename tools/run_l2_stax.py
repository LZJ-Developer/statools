"""L2 for stax on one tutorial slice: the DLPFC single-slice tutorial.

STAX tutorial 1 reports per-slice ARI on twelve DLPFC sections (mean 0.5763);
this runs **one** section through the port -- the vendored VAE step, its latent
mean clustered at 7 -- and scores against the authors' layer annotation.

    python tools/run_l2_stax.py [slice] [n_epochs]

A single section is not the tutorial's twelve-section mean and must not be
compared as if it were; the number here answers "does the step produce the same
kind of partition", with the tutorial's per-slice spread as context.
"""
import sys
import time

import anndata as ad
import numpy as np
from _data import root
from sklearn.metrics import adjusted_rand_score

from statools.kernels.stax import Stax
from statools.stagate import _cluster, _graph, _prepare, _resolve_radius

ROOT = str(root())
SECTIONS = {"151507": 0.5763}          # stax tutorial 1, twelve-slice mean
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
    section = argv[1] if len(argv) > 1 else "151507"
    epochs = int(argv[2]) if len(argv) > 2 else 400
    seed = int(argv[3]) if len(argv) > 3 else 42
    adata = ad.read_h5ad(f"{ROOT}/dlpfc/DLPFC_{section}.h5ad")
    x = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    coords = np.asarray(adata.obsm["spatial"])
    truth = truth_labels(f"{ROOT}/tutorial/stagate/Data/DLPFC_annotations/"
                         f"{section}_truth.txt", list(adata.obs_names))
    keep = truth != ""
    print(f"{section}: {x.shape[0]} spots x {x.shape[1]} genes, "
          f"{keep.sum()} labelled")

    matrix, _ = _prepare(np.asarray(x, np.float32), 3000, "seurat")
    radius, _ = _resolve_radius(coords, None)
    src, dst, _degree, median_degree = _graph(coords, radius)
    print(f"graph: radius {radius}, {src.size} edges, median degree {median_degree}")

    t0 = time.perf_counter()
    # n_epoch drives the upstream warm-up/decay schedule; left unset it is 1,
    # every learning rate below it collapses to 0, and the model never trains.
    model = Stax(matrix, src, dst, n_epoch=epochs, seed=seed)
    for _ in range(epochs):
        model.step()
    z = model.dev.read("mu", (matrix.shape[0], model.HL)).astype(np.float64)
    labels, _ = _cluster(z, N_DOMAINS, None)
    seconds = time.perf_counter() - t0

    ari = adjusted_rand_score(truth[keep], np.asarray(labels)[keep])
    print(f"\n{'tutorial (12-slice mean)':>24s}  ARI {SECTIONS[section]:.4f}")
    print(f"{'port (this slice)':>24s}  ARI {ari:.4f}   "
          f"{epochs} steps, seed {seed}, {seconds:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
