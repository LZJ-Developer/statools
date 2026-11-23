"""L2 for stax on one tutorial slice: the DLPFC single-slice tutorial.

STAX tutorial 1 reports per-slice ARI on twelve DLPFC sections (mean 0.5763);
this runs **one** section through the port -- the vendored VAE step, its latent
mean clustered at 7 -- and scores against the authors' layer annotation.

    python tools/run_l2_stax.py [slice|all] [n_epochs] [seed]

A single section is not the tutorial's twelve-section mean and must not be
compared as if it were; the number here answers "does the step produce the same
kind of partition", with the tutorial's per-slice spread as context. `all` runs
every section whose annotation file is present and prints the mean, which is
the quantity the tutorial reports (0.5763 over twelve).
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
TUTORIAL_MEAN = 0.5763                 # stax tutorial 1, twelve-section mean
ALL_SECTIONS = ("151507", "151508", "151509", "151510", "151669", "151670",
                "151671", "151672", "151673", "151674", "151675", "151676")
N_DOMAINS = 7


def truth_labels(path, obs_names):
    raw = {}
    with open(path) as fh:
        for line in fh:
            barcode, layer = line.rstrip("\n").split("\t")
            if layer:
                raw[barcode] = layer
    return np.array([raw.get(b, "") for b in obs_names])


def one_section(section, epochs, seed):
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
    print(f"  {section}: ARI {ari:.4f}   {epochs} steps, seed {seed}, "
          f"{seconds:.1f} s")
    return ari


def main(argv):
    which = argv[1] if len(argv) > 1 else "151507"
    epochs = int(argv[2]) if len(argv) > 2 else 400
    seed = int(argv[3]) if len(argv) > 3 else 42
    sections = ALL_SECTIONS if which == "all" else (which,)
    aris = [one_section(s, epochs, seed) for s in sections]
    print(f"\n{'tutorial (12-slice mean)':>24s}  ARI {TUTORIAL_MEAN:.4f}")
    if len(aris) > 1:
        print(f"{'port (mean of ' + str(len(aris)) + ')':>24s}  "
              f"mean ARI {np.mean(aris):.4f}, "
              f"spread {min(aris):.4f}-{max(aris):.4f}")
    else:
        print(f"{'port (this slice)':>24s}  ARI {aris[0]:.4f}   "
              f"{epochs} steps, seed {seed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
