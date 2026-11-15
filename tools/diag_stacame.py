"""Where stacame loses the human layers: the input, or the joint step?

The port's joint run gives human ARI 0.11 against the tutorial's 0.644 while
the mouse half matches (0.418 vs 0.423). Two very different causes produce
that pattern, and they are cheap to tell apart: cluster each species on its
**own** expression. If the human matrix is already inseparable alone, the joint
step is not the suspect -- the input (the homolog block, the HVG block, or the
annotation it is scored against) is. If the human matrix clusters well alone
and only collapses after integration, the joint step is.

    python tools/diag_stacame.py [n_hvg] [n_homo]

prints, per species, the class count, its sizes, and the ARI of a k-means at 7
on (a) that species' own PCA, (b) the joint PCA the joint step starts from.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from statools.stagate import _prepare
from tools.run_l2_stacame import ROOT, load

N_DOMAINS = 7


def ari_at(x, truth, k=N_DOMAINS):
    p = PCA(n_components=min(50, x.shape[1]), random_state=0).fit_transform(x)
    labels = KMeans(k, n_init=10, random_state=0).fit_predict(p)
    return adjusted_rand_score(truth, labels)


def ari_leiden(x, truth):
    """Upstream's metric (`metrics.py:74-92`): leiden over 20 resolutions, best ARI.

    Not k-means at a fixed 7. The annotation has nine classes, and the score the
    tutorial prints is this max -- so a k=7 k-means against nine labels is
    capped well below it for reasons that have nothing to do with the model.
    """
    import anndata as ad
    import scanpy as sc

    p = PCA(n_components=min(50, x.shape[1]), random_state=0).fit_transform(x)
    a = ad.AnnData(X=np.ascontiguousarray(p, np.float32))
    sc.pp.neighbors(a, n_pcs=0, use_rep="X")
    best, at = -1.0, None
    for res in (np.arange(20) + 1) / 10:
        sc.tl.leiden(a, resolution=float(res), key_added="lei",
                     flavor="igraph", n_iterations=2, directed=False)
        score = adjusted_rand_score(truth, np.asarray(a.obs["lei"]))
        if score > best:
            best, at = float(score), (float(res), int(a.obs["lei"].nunique()))
    return best, at


def main(argv):
    n_hvg = int(argv[1]) if len(argv) > 1 else 500
    n_homo = int(argv[2]) if len(argv) > 2 else 5000

    homo = pd.read_csv(f"{ROOT}/Mouse_Human.tsv", sep="\t")
    pairs = list(zip(homo["Gene name"].astype(str),
                     homo["Human gene name"].astype(str)))
    data = {s: load(s) for s in ("human", "mouse")}
    for s, (x, _c, genes, truth) in data.items():
        uniq, cnt = np.unique(truth, return_counts=True)
        print(f"{s}: {x.shape[0]} spots x {x.shape[1]} genes, "
              f"{len(uniq)} annotations {dict(zip(uniq.tolist(), cnt.tolist()))}")
        print(f"  own PCA-50, k-means at 7: ARI {ari_at(x, truth):.4f}")
        best, at = ari_leiden(x, truth)
        print(f"  own PCA-50, leiden max (NMI's scan; not the tutorial's ARI): "
              f"ARI {best:.4f} at resolution {at[0]:.1f} ({at[1]} clusters)")

    human_at = {g: i for i, g in enumerate(data["human"][2])}
    mouse_at = {g: i for i, g in enumerate(data["mouse"][2])}
    shared = [(m, h) for m, h in pairs if m in mouse_at and h in human_at][:n_homo]
    print(f"\nshared homolog genes present in both: {len(shared)}")

    spec = {s: _prepare(data[s][0], n_hvg, "seurat")[0] for s in data}
    max_spec = max(v.shape[1] for v in spec.values())
    total = len(shared) + max_spec * 2
    rows = {}
    for si, s in enumerate(("human", "mouse")):
        x, _c, _g, truth = data[s]
        at = human_at if s == "human" else mouse_at
        merged = np.zeros((x.shape[0], total), np.float32)
        merged[:, :len(shared)] = x[:, [at[p[0] if s == "mouse" else p[1]]
                                       for p in shared]]
        start = len(shared) + si * max_spec
        merged[:, start:start + spec[s].shape[1]] = spec[s]
        rows[s] = merged

    joint = PCA(n_components=50, random_state=0).fit_transform(
        np.concatenate([rows["human"], rows["mouse"]])).astype(np.float32)
    n_h = rows["human"].shape[0]
    for s, sl in (("human", slice(0, n_h)), ("mouse", slice(n_h, None))):
        truth = data[s][3]
        labels = KMeans(N_DOMAINS, n_init=10, random_state=0).fit_predict(joint[sl])
        print(f"{s}: merge_X PCA-50 alone, k-means at 7: "
              f"ARI {adjusted_rand_score(truth, labels):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
