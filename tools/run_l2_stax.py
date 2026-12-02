"""L2 for stax: tutorial 1's twelve DLPFC sections, on the tutorial's protocol.

The tutorial
(``Github_Tutorials/1_STAX_single_slice.ipynb`` at
zhanglabtools/STAX, cells 38-39; read 2026-11-23) is
explicit, and none of it is the port's defaults. Per section::

    adata = sta.pp.process_adata(data_list, n_top_features=5000, norm=True,
                                 scale='log', target_sum=1e4)   # seurat_v3 HVG
    adata, g = sta.pp.process_graph(adata, data_list, cutoff_list=[150])  # Radius
    adata_STAX = sta.model.STAX(adata, n_epoch=300, batch_size=len(adata),
                                random_seed=0)
    sta.tl.mclust_R(adata_STAX, used_embedding='X_STAX', n_clusters=...)
    ari = ari_score(Region, mclust)

with ``n_clusters`` **5 for 151669-151672** and 7 for the other eight, and
``mclust_R``'s default ``smooth=True, radius=50``: every spot takes the
majority label among its 50 nearest spots. Both the raw and the smoothed ARI
are printed -- the tutorial reports the smoothed one.

The input is ``prep.prepare``'s: HVGs by ``seurat_v3`` on the counts, then the
whole matrix normalised and subset (upstream's order), not the STAGATE helper's
normalise-the-subset. Features are expression, not an LSI embedding: LSI is
upstream's *epigenomics* input (cells 13-15) and never reaches this model.

    python tools/run_l2_stax.py [slice|all] [n_epochs] [seed] [dump_dir]

``dump_dir`` writes one ``stax_<section>.npz`` per section with the matrix,
graph and truth, which is what ``tools/run_torch_stax.py --data`` consumes --
so the reference trains on the same matrix and edges.
"""
import sys
import time

import anndata as ad
import numpy as np
from _data import root
from sklearn.metrics import adjusted_rand_score

from statools._clustering import DEFAULT_ENGINE
from statools._clustering import cluster as _cluster
from statools.kernels.stax import Stax
from statools.prep import prepare
from statools.stagate import _radius_graph as _graph

ROOT = str(root())
TUTORIAL_MEAN = 0.5763                 # stax tutorial 1, twelve-section mean
ALL_SECTIONS = ("151507", "151508", "151509", "151510", "151669", "151670",
                "151671", "151672", "151673", "151674", "151675", "151676")
# the tutorial's own list: the four middle layers of the 669-672 block are five
# domains, not seven
N_DOMAINS = {s: 7 for s in ALL_SECTIONS}
N_DOMAINS.update({s: 5 for s in ("151669", "151670", "151671", "151672")})
N_HVG, RADIUS, SMOOTH_RADIUS = 5000, 150, 50


def truth_labels(path, obs_names):
    raw = {}
    with open(path) as fh:
        for line in fh:
            barcode, layer = line.rstrip("\n").split("\t")
            if layer:
                raw[barcode] = layer
    return np.array([raw.get(b, "") for b in obs_names])


def smooth(labels, coords, radius=SMOOTH_RADIUS):
    """Upstream's ``refine_label``: majority of the ``radius`` nearest spots.

    Ties go to the nearer neighbour, which is what upstream's
    ``max(neigh, key=neigh.count)`` does -- first label to reach the maximum in
    neighbour order.
    """
    from sklearn.neighbors import NearestNeighbors

    labels = np.asarray(labels)
    n = labels.size
    k = min(int(radius) + 1, n)
    idx = NearestNeighbors(n_neighbors=k).fit(coords).kneighbors(
        coords, return_distance=False)
    codes, inv = np.unique(labels, return_inverse=True)
    neigh = inv[idx[:, 1:]]
    counts = np.zeros((n, codes.size), dtype=np.int32)
    np.add.at(counts, (np.repeat(np.arange(n), neigh.shape[1]), neigh.ravel()), 1)
    rows = np.arange(n)
    best = counts[rows[:, None], neigh] == counts.max(axis=1)[:, None]
    return codes[neigh[rows, best.argmax(axis=1)]]


def one_section(section, epochs, seed, dump_dir=None):
    adata = ad.read_h5ad(f"{ROOT}/dlpfc/DLPFC_{section}.h5ad")
    counts = adata.X if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    coords = np.asarray(adata.obsm["spatial"])
    truth = truth_labels(f"{ROOT}/tutorial/stagate/Data/DLPFC_annotations/"
                         f"{section}_truth.txt", list(adata.obs_names))
    keep = truth != ""
    print(f"{section}: {adata.n_obs} spots x {adata.n_vars} genes, "
          f"{keep.sum()} labelled, {N_DOMAINS[section]} domains")

    matrix = prepare({"x": counts, "coords": coords}, n_hvg=N_HVG,
                     hvg_flavor="seurat_v3").x
    src, dst, _degree, median_degree = _graph(coords, RADIUS)
    print(f"graph: radius {RADIUS}, {src.size} edges, median degree {median_degree}")

    t0 = time.perf_counter()
    # n_epoch drives the upstream warm-up/decay schedule; left unset it is 1,
    # every learning rate below it collapses to 0, and the model never trains.
    model = Stax(matrix, src, dst, n_epoch=epochs, seed=seed)
    for _ in range(epochs):
        model.step()
    z = model.dev.read("mu", (matrix.shape[0], model.HL)).astype(np.float64)
    labels, _ = _cluster(z, N_DOMAINS[section], DEFAULT_ENGINE)
    labels = np.asarray(labels)
    seconds = time.perf_counter() - t0

    smoothed_labels = smooth(labels, coords)
    raw = adjusted_rand_score(truth[keep], labels[keep])
    smoothed = adjusted_rand_score(truth[keep], smoothed_labels[keep])
    print(f"  {section}: ARI {raw:.4f} raw, {smoothed:.4f} smoothed"
          f"   {epochs} steps, seed {seed}, {seconds:.1f} s")

    if dump_dir:
        import os
        os.makedirs(dump_dir, exist_ok=True)
        # the labels travel so the reference run can be scored *against the
        # port's partition*, which is the L2 bar -- not only against truth
        np.savez(f"{dump_dir}/stax_{section}.npz", x=matrix, src=src, dst=dst,
                 truth=truth, coords=coords, mu=z, labels=labels,
                 smoothed=smoothed_labels)
    return raw, smoothed


def main(argv):
    which = argv[1] if len(argv) > 1 else "151507"
    epochs = int(argv[2]) if len(argv) > 2 else 300        # the tutorial's
    seed = int(argv[3]) if len(argv) > 3 else 0            # the tutorial's
    dump_dir = argv[4] if len(argv) > 4 else None
    sections = ALL_SECTIONS if which == "all" else (which,)
    aris = [one_section(s, epochs, seed, dump_dir) for s in sections]
    print(f"\n{'tutorial (12-slice mean)':>24s}  ARI {TUTORIAL_MEAN:.4f}")
    for i, name in enumerate(("raw", "smoothed")):
        vals = [a[i] for a in aris]
        if len(vals) > 1:
            print(f"{'port ' + name + ' (mean of ' + str(len(vals)) + ')':>24s}"
                  f"  mean ARI {np.mean(vals):.4f}, "
                  f"spread {min(vals):.4f}-{max(vals):.4f}")
        else:
            print(f"{'port ' + name + ' (this slice)':>24s}  ARI {vals[0]:.4f}"
                  f"   {epochs} steps, seed {seed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
