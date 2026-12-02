"""L2 for stamarker on the tutorial's own data: Human DLPFC 151507.

Tutorial 1 reports ARI 0.5282 for 151507 (the autoencoder ensemble the
tutorial uses is 5 members; the paper's is 20). Each member is the leaky
attention autoencoder -- its 30-d embedding clustered at 7 with mclust -- and
the members are combined the way the tutorial combines them: a co-association
matrix (the share of members that put a pair of spots together) clustered by
average linkage into 7 domains. The score is against the authors' layer
annotation.

    python tools/run_l2_stamarker.py [n_epochs] [members]

`members=1` prints the single-model readout (all members share the first
member's embedding distribution, so the consensus of one is that member).
Deviations from the tutorial, in order of how much they move the number:
ensemble size (5 here vs the paper's 20), member seeds, and the clustering call
(mclust EEE per member at exactly 7; the tutorial's own consensus build is the
co-association above, reached by hierarchical average linkage).
"""
import sys
import time

import anndata as ad
import numpy as np
from _data import data
from sklearn.metrics import adjusted_rand_score

from statools._clustering import DEFAULT_ENGINE
from statools._clustering import cluster as _cluster
from statools._graph import require_radius as _resolve_radius
from statools.kernels.stagate_epoch import Epoch
from statools.stagate import _prepare
from statools.stagate import _radius_graph as _graph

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


def consensus(labels_list, n_domains):
    """The tutorial's combination: co-association, then average linkage.

    A pair's agreement is the share of members that clustered it together; the
    matrix of those shares is clustered into ``n_domains`` by average linkage
    on ``1 - agreement`` -- the same construction the authors' consensus step
    uses, with sklearn instead of R.
    """
    from sklearn.cluster import AgglomerativeClustering

    labels = np.asarray(labels_list)                       # (members, spots)
    m, n = labels.shape
    agree = np.zeros((n, n), dtype=np.float64)
    for row in labels:
        agree += (row[:, None] == row[None, :])
    agree /= m
    model = AgglomerativeClustering(n_clusters=n_domains, metric="precomputed",
                                    linkage="average")
    return model.fit_predict(1.0 - agree), agree


def main(argv):
    epochs = int(argv[1]) if len(argv) > 1 else 400
    members = int(argv[2]) if len(argv) > 2 else 5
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
    dev = None
    member_labels = []
    for m in range(members):
        # One device for every member: the epoch object owns its buffers, and
        # a device per member would hold five sets of weights at once.
        ep = Epoch(matrix, src, dst, H=512, L=30, activation="leaky",
                   lr=1e-3, wd=0.0, max_norm=5.0, seed=42 + m, dev=dev)
        dev = ep.dev
        for _ in range(epochs):
            ep.epoch()
        ep.bind()
        z = ep.dev.read("z", (matrix.shape[0], 30), ep.b)
        labels, _summary = _cluster(z, N_DOMAINS, DEFAULT_ENGINE)
        member_labels.append(np.asarray(labels))
        ari_m = adjusted_rand_score(truth[keep], np.asarray(labels)[keep])
        print(f"member {m} (seed {42 + m}): ARI {ari_m:.4f}")
    seconds = time.perf_counter() - t0

    if members == 1:
        labels = member_labels[0]
    else:
        labels, _agree = consensus(member_labels, N_DOMAINS)
        # What the consensus bought over the members it was built from.
        member_aris = [adjusted_rand_score(truth[keep], lab[keep])
                       for lab in member_labels]
        print(f"members: mean ARI {np.mean(member_aris):.4f}, "
              f"spread {min(member_aris):.4f}-{max(member_aris):.4f}")

    keep_labels = np.asarray(labels)[keep] if np.ndim(labels) else labels
    ari = adjusted_rand_score(truth[keep], keep_labels)
    print(f"\n{'tutorial (5 members)':>22s}  ARI {TUTORIAL_ARI:.4f}")
    print(f"{f'port ({members} member' + ('s)' if members > 1 else ')'):>22s}  "
          f"ARI {ari:.4f}   {epochs} epochs, {seconds:.1f} s")
    print(f"{'domain sizes':>22s}  {np.bincount(np.asarray(labels)).tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
