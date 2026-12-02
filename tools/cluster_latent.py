"""Score one saved latent under both clusterers, side by side.

The tutorials cluster with mclust's EEE model; the drivers that ran inside a
torch environment could not, because mclust_py lives here. A k-means number
from such a driver is therefore not comparable to the tutorial's -- on one and
the same upstream stax embedding the two engines differ by ~0.11 ARI
(0.5300 mclust vs 0.4207 k-means). This reads the latent a driver saved and
prints both, so the comparison uses the tutorial's engine and the k-means
column stays visible only as the engine's own spread.

    python tools/cluster_latent.py latent.npz [k] [--n=None]

The npz must hold ``z`` (n x d) and ``truth``; ``keep`` (a mask of the rows
that carry a label) and ``slices`` are optional.
"""
import sys

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from statools._clustering import DEFAULT_ENGINE
from statools._clustering import cluster as _cluster


def main(argv):
    path = argv[1]
    k = int(argv[2]) if len(argv) > 2 and not argv[2].startswith("--") else 7
    lim = None
    for a in argv[1:]:
        if a.startswith("--n="):
            lim = int(a.split("=", 1)[1])
    d = np.load(path)
    z = np.asarray(d["z"], np.float64)
    truth = np.asarray(d["truth"]).astype(str)
    keep = np.asarray(d["keep"]) if "keep" in d else np.ones(z.shape[0], bool)
    if lim:
        keep = keep & (np.arange(z.shape[0]) < lim)
    # mclust's agglomerative start is the cost; the closed-form one is exact.
    mclust, info = _cluster(z[keep], k, DEFAULT_ENGINE)
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(z[keep])
    print(f"{path}: {keep.sum()} scored rows of {z.shape[0]}, latent dim {z.shape[1]}")
    print(f"{'mclust_eee':>12s}  ARI {adjusted_rand_score(truth[keep], mclust):.4f}  "
          f"{info.get('method')} converged={info.get('converged')} "
          f"iters={info.get('iterations')}")
    print(f"{'k-means':>12s}  ARI {adjusted_rand_score(truth[keep], km):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
