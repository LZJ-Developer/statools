"""SEAREG's own domain readout, on a ported embedding and on the shipped one.

Transcribed from ``seareg/domains.py``: row-L2, PCA20 (``covariance_eigh``), a
15-neighbour graph on the principal components, then Louvain inside a bisection
on the resolution until the partition has exactly K communities. The readout is
*knowledge*, not *fit*: the same procedure on the shipped embedding must return
the shipped labels (K=16, ARI 1.0000). Run that control before reading any
comparison -- otherwise the clusterer is the variable, not the embeddings.

Three comparisons, in increasing order of how much they can tell you:

* **ARI against the shipped labels** -- what everyone quotes, and the least
  stable: on T6 it is 0.55-0.60 between *any* two runs of this recipe,
  including two of the port's own.
* **15-NN Jaccard** -- local structure, rotation-invariant.
* **Gram correlation** -- the correlation of pairwise similarities. A LightGCN
  latent basis is arbitrary (a rotation changes every coordinate and no score),
  so a per-coordinate cosine between two runs is ~0 while the geometry is
  identical; this is the number that says whether the runs learned the same
  thing.

    python tools/seareg_domains.py --embedding /tmp/embryo.npz \\
        --shipped /path/to/the/shipped/result/dir
    python tools/seareg_domains.py --shipped <dir> --control

Needs scanpy, sklearn and the ``louvain`` module that ``sc.tl.louvain``
imports; no environment here ships it, so a target directory works::

    pip install --no-deps --target /tmp/louvain_pkg "louvain==0.8.2"
    PYTHONPATH=/tmp/louvain_pkg .venv/bin/python tools/seareg_domains.py ...
"""
import argparse
import gzip

import numpy as np
import pandas as pd


def row_l2(values):
    norm = np.sqrt((values ** 2).sum(1, keepdims=True))
    return values / np.maximum(norm, 1e-12)


def readout(emb, target=16, seed=1234, pca=20, neighbors=15, res_max=3.0,
            steps=20, verbose=False):
    import anndata as ad
    import scanpy as sc
    from sklearn.decomposition import PCA

    values = row_l2(np.asarray(emb, np.float64))
    pca_model = PCA(n_components=pca, random_state=seed, svd_solver="covariance_eigh")
    features = pca_model.fit_transform(values)
    graph = ad.AnnData(values)
    graph.obsm["X_pca"] = features
    sc.pp.neighbors(graph, n_neighbors=neighbors, n_pcs=pca, use_rep="X_pca",
                    metric="euclidean", method="umap", random_state=seed)
    low, high, trace = 0.0, float(res_max), []
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        for step in range(steps):
            resolution = (low + high) / 2
            sc.tl.louvain(graph, resolution=resolution, key_added="modular_domain")
            labels = graph.obs["modular_domain"].astype(str).to_numpy()
            count = len(np.unique(labels))
            trace.append({"iteration": step + 1, "resolution": resolution, "observed_k": count})
            if verbose:
                print(f"  iter {step + 1} resolution {resolution:.6f} K {count}")
            if count == target:
                return labels, trace
            if count > target:
                high = resolution
            else:
                low = resolution
        # no exact K: report the last partition and its count
        sc.tl.louvain(graph, resolution=trace[-1]["resolution"],
                      key_added="modular_domain")
        return graph.obs["modular_domain"].astype(str).to_numpy(), trace
    finally:
        np.random.set_state(state)


def nn_overlap(mine, theirs, k=15):
    """Mean Jaccard overlap of each spot's k nearest neighbours."""
    a = nearest_sets(mine, k)
    b = nearest_sets(theirs, k)
    return float(np.mean([len(x & y) / len(x | y) for x, y in zip(a, b)]))


def nearest_sets(values, k):
    from sklearn.neighbors import NearestNeighbors
    idx = NearestNeighbors(n_neighbors=k + 1).fit(values).kneighbors(
        values, return_distance=False)[:, 1:]
    return [set(row.tolist()) for row in idx]


def gram_corr(a, b, sample=1200, seed=0):
    """Correlation of pairwise similarities; the basis-free comparison."""
    def unit(x):
        x = np.asarray(x, np.float64)
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    a, b = unit(a), unit(b)
    idx = np.random.default_rng(seed).choice(len(a), min(sample, len(a)), replace=False)
    ga = a[idx] @ a[idx].T
    gb = b[idx] @ b[idx].T
    iu = np.triu_indices(len(idx), 1)
    return float(np.corrcoef(ga[iu], gb[iu])[0, 1])


def ari(a, b):
    from sklearn.metrics import adjusted_rand_score
    return float(adjusted_rand_score(a, b))


def shipped_embedding(directory):
    with gzip.open(f"{directory}/500_epoch/spot_propagated.tsv.gz", "rt") as fh:
        frame = pd.read_csv(fh, sep="\t")
    ids = frame.iloc[:, 0].astype(str).to_numpy()
    return ids, frame.iloc[:, 1:].to_numpy(np.float64)


def shipped_domains(directory):
    table = pd.read_csv(f"{directory}/analysis/spatial_domains_K16.tsv", sep="\t")
    return (table["spot_id"].astype(str).to_numpy(),
            table["domain"].astype(str).to_numpy())


def align(ids, reference):
    pos = {s: i for i, s in enumerate(reference)}
    return np.array([pos[s] for s in ids])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedding", help="npz from run_l2_seareg.py --export")
    ap.add_argument("--shipped", help="the shipped result directory for this case")
    ap.add_argument("--control", action="store_true",
                    help="run the readout on the shipped embedding (must return "
                         "the shipped labels)")
    ap.add_argument("--case", help="read the spot axis from this case's graph")
    ap.add_argument("--target-k", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args(argv)
    if not a.embedding and not a.control:
        raise SystemExit("give --embedding, --control, or both")

    def spots_of(z):
        if "spots" in z.files:
            return np.array([str(v) for v in z["spots"]])
        return None

    shipped = None
    if a.shipped:
        ids, values = shipped_embedding(a.shipped)
        ref_ids, ref = shipped_domains(a.shipped)
        shipped = (ids, values, ref_ids, ref)

    if a.control:
        if shipped is None:
            raise SystemExit("--control needs --shipped")
        ids, values, ref_ids, ref = shipped
        labels, _ = readout(values, target=a.target_k, seed=a.seed, verbose=True)
        print(f"control (shipped embedding): K={len(np.unique(labels))} "
              f"ARI vs shipped labels {ari(labels, ref[align(ref_ids, ids)]):.4f}")

    if a.embedding:
        z = np.load(a.embedding, allow_pickle=True)
        emb = z["spot"].astype(np.float64)
        spots = spots_of(z)
        if spots is None and a.case:
            import seareg_case
            spots = seareg_case.load(a.case)["spots"]
        if spots is None:
            raise SystemExit("the embedding npz has no spot ids; pass --case")
        labels, trace = readout(emb, target=a.target_k, seed=a.seed, verbose=True)
        k = len(np.unique(labels))
        line = f"ported run: K={k}"
        out = {"labels": labels, "spots": spots, "trace": np.array(trace, dtype=object),
                   "k": k}
        if shipped is not None:
            ids, values, ref_ids, ref = shipped
            order = align(ids, spots)
            values = values[order]
            ref = ref[align(ref_ids, spots)]
            out["ref"] = ref
            line += (f" ARI vs shipped labels {ari(labels, ref):.4f}"
                     f" 15-NN overlap {nn_overlap(emb, values):.4f}"
                     f" Gram correlation {gram_corr(emb, values):.4f}")
        print(line)
        np.savez(a.embedding.replace(".npz", "_domains.npz"), **out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
