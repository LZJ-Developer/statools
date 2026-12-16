"""L2 for staligner on the tutorial's four adjacent DLPFC sections.

Tutorial 1 reports ARI 0.626 on 151673-151676 (14,364 spots, 1,125 HVG). This
trains the port's epoch plus the cross-section triplet term on the same four
sections and scores the 7-cluster partition against the authors' layer
annotation.

    python tools/run_l2_staligner.py [n_epochs] [k_mnn] [pretrain_epochs]
                                     [--prep=port|upstream] [--kmeans-only]

The loop is upstream's (``train_STAligner.py:170-232``): ``pretrain_epochs``
of MSE alone, then MSE + the triplet term, with the triplet set rebuilt every
100 epochs **from the model's own current embedding**. An earlier version of
this driver built the triplets once from a fixed PCA and skipped the
pretrain; that is what made the ARI fall with more training (0.3513 at 100 ->
0.3375 at 1000) -- the triplet term pulled toward a stale structure while the
encoder drifted away from it.

Scoring is the tutorial's engine, mclust EEE. This matters more here than
anywhere else in the port: on one and the same latent, k-means lands at 0.236
while mclust lands at 0.532, so a k-means column reads as "the model is broken"
when it is the clusterer that is. ``_hcvvv``'s closed-form initialiser makes
mclust cheap at 14,364 spots (about a second); the 9 GB figure this driver used
to cite was the agglomerative start, not the EM.

The default prep reproduces the tutorial's feature block exactly: seurat_v3 on
each section's **raw counts** (top 5,000), intersect across the four sections,
then ``normalize_total(1e4)`` + ``log1p`` on that intersection. It lands on
**1,125 genes and a (14364, 1125) matrix**, which is the shape the tutorial
itself prints -- that is the evidence this is the same data and the same
feature block. ``--prep=port`` instead ranks the concatenated matrix by
variance after normalising, which is the tool's own API; the two sets share
only **277 of 1,125** genes, so an ARI from one is not the other's.
"""
import sys
import time

import anndata as ad
import numpy as np
from _data import root
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

from statools.kernels.mnn import aligner_triplets
from statools.kernels.stagate_epoch import Epoch
from statools.kernels.staligner import Triplets
from statools.stagate import _prepare
from statools.stagate import _radius_graph as _graph

ROOT = str(root())
SLICES_T1 = ["151673", "151674", "151675", "151676"]
# T2's order is the notebook's, and it decides which slice a triplet's anchor
# comes from: all pairs are visited, but the anchor list is built in this order.
SLICES_T2 = ["151673", "151674", "151675", "151676",
             "151507", "151508", "151509", "151510",
             "151669", "151670", "151671", "151672"]
# (anchor ARI, the knn_neigh the tutorial passes): T1 passes 50 explicitly,
# T2 leaves the default 100.
TUTORIAL = {"t1": (0.626, 50), "t2": (0.439, 100)}
N_DOMAINS = 7


def truth_for(names, slices, slice_ids):
    """barcode_<slice> -> layer, joining the per-slice published annotations."""
    tables = {}
    for s in slice_ids:
        with open(f"{ROOT}/tutorial/stagate/Data/DLPFC_annotations/{s}_truth.txt") as fh:
            tables[s] = dict(line.rstrip("\n").split("\t") for line in fh)
    out = []
    for name, s in zip(names, slices):
        barcode = name[: -len(s) - 1] if name.endswith("_" + s) else name
        out.append(tables[s].get(barcode, ""))
    return np.array(out)


def load_t2():
    """The twelve sections, one file each, concatenated in the notebook's order."""
    xs, cs, var = [], [], None
    slices, names = [], []
    for s in SLICES_T2:
        a = ad.read_h5ad(f"{ROOT}/dlpfc/DLPFC_{s}.h5ad")
        x = a.X.toarray() if hasattr(a.X, "toarray") else np.asarray(a.X)
        # the tutorial concatenates the twelve on their shared var_names; a
        # silent column mismatch would make the block-diagonal graph lie about
        # which gene a column means
        if var is None:
            var = np.asarray(a.var_names)
        elif not np.array_equal(var, np.asarray(a.var_names)):
            raise SystemExit(f"slice {s} has different var_names")
        xs.append(np.asarray(x, np.float32))
        cs.append(np.asarray(a.obsm["spatial"], np.float64))
        slices.extend([s] * a.n_obs)
        names.extend(f"{b}_{s}" for b in a.obs_names)
    return (np.concatenate(xs), np.concatenate(cs),
            np.asarray(slices), names)


def prep_upstream(x, slices, slice_ids, n_per_section=5000):
    """The tutorial's shared columns: per-section seurat_v3 on raw counts, then
    the intersection, then ``normalize_total`` and ``log1p``.

    Order is load-bearing. Upstream picks HVGs on raw counts *before*
    normalising, and normalises *after* subsetting -- so the size factor is the
    sum over the shared genes, not over all 33,538. Doing it the other way
    round selects and scales a different matrix, and the overlap between the two
    gene sets is what the ``--prep`` switch is for.
    """
    import scanpy as sc

    per = []
    for s in slice_ids:
        ad = sc.AnnData(X=np.asarray(x[slices == s], np.float32))
        sc.pp.highly_variable_genes(ad, flavor="seurat_v3",
                                    n_top_genes=n_per_section)
        per.append(np.flatnonzero(np.asarray(ad.var["highly_variable"], bool)))
    idx = per[0]
    for p in per[1:]:
        idx = np.intersect1d(idx, p)
    sub = np.asarray(x[:, idx], np.float64)
    sub = np.log1p(sub / sub.sum(axis=1, keepdims=True) * 1e4)
    return np.ascontiguousarray(sub, np.float32), idx, [len(p) for p in per]


def main(argv):
    data = "t2" if "--data=t2" in argv else "t1"
    slice_ids = SLICES_T2 if data == "t2" else SLICES_T1
    tutorial_ari, default_knn = TUTORIAL[data]
    epochs = int(argv[1]) if len(argv) > 1 else 1000
    k_mnn = int(argv[2]) if len(argv) > 2 else default_knn
    pretrain = int(argv[3]) if len(argv) > 3 else 500
    # an L2 reproduction is like-for-like or it is not one: the tutorial's
    # feature block is the default, and the tool's own API is the opt-in A/B
    prep = "port" if "--prep=port" in argv else "upstream"
    kmeans_only = "--kmeans-only" in argv
    no_triplet = "--no-triplet" in argv
    if no_triplet:
        pretrain = epochs
    if data == "t2":
        x, coords, slices, names = load_t2()
    else:
        adata = ad.read_h5ad(f"{ROOT}/c3/h5ad/four_slices.h5ad")
        x = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
        coords = np.asarray(adata.obsm["spatial"])
        slices = np.asarray(adata.obs["slice"].astype(str))
        names = list(adata.obs_names)
    truth = truth_for(names, slices, slice_ids)
    keep = truth != ""
    print(f"{len(names)} spots in {len(slice_ids)} sections, "
          f"{keep.sum()} labelled")

    if prep == "upstream":
        per_section = 10000 if data == "t2" else 5000
        matrix, idx, sizes = prep_upstream(x, slices, slice_ids, per_section)
        print(f"prep upstream: seurat_v3 {sizes} per section -> "
              f"{idx.size} shared genes")
    else:
        matrix, idx = _prepare(np.asarray(x, np.float32), 1125, "seurat")
        print(f"prep port: {idx.size} genes by normalised variance")
    # per-section graph, then one edge list with offsets. The cutoff is the
    # tutorial's own number (`Cal_Spatial_Net(rad_cutoff=150)` both pages), not
    # measured from the data: an L2 reproduction fixes what the tutorial fixes.
    srcs, dsts, offset = [], [], 0
    for s in slice_ids:
        m = slices == s
        src, dst, _deg, _med = _graph(coords[m], 150.0)
        srcs.append(src + offset)
        dsts.append(dst + offset)
        offset += int(m.sum())
    src_all = np.concatenate(srcs).astype(np.uint32)
    dst_all = np.concatenate(dsts).astype(np.uint32)
    print(f"graph: {src_all.size} directed edges over {len(slice_ids)} "
          f"sections, radius 150")

    t0 = time.perf_counter()
    ep = Epoch(matrix, src_all, dst_all, H=512, L=30, seed=42)
    rng = np.random.RandomState(0)
    # a warm start for the very first triplet set, before there is a latent
    pcs = (PCA(n_components=50, random_state=0).fit_transform(matrix)
           if pretrain == 0 else None)
    trip = None
    for epoch in range(epochs):
        ep.forward()
        rebuild = epoch >= pretrain and (trip is None or (epoch - pretrain) % 100 == 0)
        if rebuild or epoch == epochs - 1:
            z = ep.dev.read("z", (len(names), 30), ep.b)
        if epoch < pretrain:
            # upstream's first 500 epochs: reconstruction only
            ep.backward()
        else:
            if rebuild:
                # MNN on the model's own embedding, not on a stale projection
                a, p, n = aligner_triplets(z if epoch else pcs, names, slices,
                                           k_mnn, rng=rng)
                if trip is not None:
                    trip.release()
                trip = Triplets(ep.dev, z, a, p, n, margin=1.0, z_buffer=ep.b["z"])
            trip.grad_resident(report=False)
            ep.backward(dz_extra="tri_dz")
        ep.update()
    # the tutorial's engine. k-means is printed beside it because the gap
    # between the two (0.24 vs 0.53 on one latent) is the size of the mistake
    # a driver makes when it scores its own clustering instead of the tutorial's.
    from sklearn.cluster import KMeans

    from statools._clustering import DEFAULT_ENGINE
    from statools._clustering import cluster as _cluster

    z = np.asarray(z, np.float64)
    out = f"/tmp/staligner_z_{data}_{epochs}_{pretrain}_{prep}.npz"
    np.savez(out, z=z, truth=truth, keep=keep, slices=slices)
    print(f"latent -> {out}")
    labels, info = _cluster(z[keep], N_DOMAINS, DEFAULT_ENGINE)
    km = KMeans(n_clusters=N_DOMAINS, n_init=10, random_state=0).fit_predict(z[keep])
    seconds = time.perf_counter() - t0

    ari = adjusted_rand_score(truth[keep], labels)
    print(f"\n{'tutorial':>22s}  ARI {tutorial_ari:.4f}")
    print(f"{'port (mclust_eee)':>22s}  ARI {ari:.4f}   {epochs} epochs "
          f"({pretrain} plain + {epochs - pretrain} triplet), {seconds:.1f} s")
    if not kmeans_only:
        print(f"{'  same latent, k-means':>22s}  ARI "
              f"{adjusted_rand_score(truth[keep], km):.4f}   "
              f"{info.get('method')} converged={info.get('converged')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
