"""L2 for stagate on Tutorial 9 (STARmap), the substitute for the blocked T3/T7/T8.

T3/T7/T8 need `Slide-seqV2_MoB` / `Stereo-seq_MoB` expression matrices, which
live behind the Broad SCP815 account and are not on this machine. T9 ships its
data in the tutorial repo, prints its own network statistics, and prints the
ARI it reaches, so it can be reproduced the same way T1 was.

The tutorial's chain, as printed in T9_STARmap.md:

    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=3000)
    sc.pp.normalize_total(adata, target_sum=1e4); sc.pp.log1p(adata)
    STAGATE.Cal_Spatial_Net(adata, rad_cutoff=400)   # 7838 edges, 1207 cells
                                                     # 6.4938 neighbours/cell
    STAGATE.train_STAGATE(adata, alpha=0)            # 500 epochs
    STAGATE.mclust_R(adata, used_obsm='STAGATE', num_cluster=7)
    adjusted_rand_score(adata.obs['label'], adata.obs['mclust'])
    -> 0.5441835384954468

`highly_variable_genes(n_top_genes=3000)` is a no-op here (1,020 genes), which
is why the tutorial's printed input size is (1207, 1020) rather than (1207,
3000); the port's n_hvg is clamped the same way.

    python tools/run_l2_stagate_starmap.py [n_epochs] [seed]
"""
import sys
import time

import anndata as ad
import numpy as np
from _data import data
from sklearn.metrics import adjusted_rand_score

from statools import stagate

DATA = (data("tutorial/stagate/Data/STARmap/STARmap_20180505_BY3_1k.h5ad"))
TUTORIAL_ARI = 0.5441835384954468
TUTORIAL_EDGES, TUTORIAL_CELLS, TUTORIAL_DEGREE = 7838, 1207, 6.4938


def main(argv):
    n_epochs = int(argv[1]) if len(argv) > 1 else 500
    seed = int(argv[2]) if len(argv) > 2 else 42
    adata = ad.read_h5ad(DATA)
    truth = adata.obs["label"].astype(str).values
    print(f"{adata.n_obs} cells x {adata.n_vars} genes, "
          f"{len(set(truth))} labels: {sorted(set(truth))}")

    counts = adata.X.copy()
    t0 = time.perf_counter()
    stagate(adata, n_domains=7, radius=400, n_hvg=3000,
            hvg_flavor="seurat_v3", n_epochs=n_epochs, seed=seed)
    seconds = time.perf_counter() - t0

    prov = adata.uns["statools"]
    # The port reports G + I (upstream's Data object adds the loops), so the
    # radius-graph edge count is what is left after the n self-loops.
    n_edges = prov["graph"]["edges"] - adata.n_obs
    degree = prov["graph"]["median_degree"]
    pred = np.asarray(adata.obs["domain"])
    ari = adjusted_rand_score(truth, pred)

    print(f"\n{'':>20s}  {'tutorial':>10s}  {'port':>10s}")
    print(f"{'edges':>20s}  {TUTORIAL_EDGES:10d}  {n_edges:10d}")
    print(f"{'cells':>20s}  {TUTORIAL_CELLS:10d}  {adata.n_obs:10d}")
    print(f"{'neighbours/cell':>20s}  {TUTORIAL_DEGREE:10.4f}  {degree:10.4f}")
    print(f"{'ARI':>20s}  {TUTORIAL_ARI:10.4f}  {ari:10.4f}")
    print(f"\n{n_epochs} epochs, seed {seed}, {seconds:.1f} s "
          f"({seconds / max(n_epochs, 1) * 1000:.1f} ms/epoch), "
          f"input {adata.n_obs}x{int(counts.shape[1])}")
    print(f"{'domain sizes':>20s}  {np.bincount(pred, minlength=7).tolist()}")
    print(f"{'truth sizes':>20s}  "
          f"{np.bincount(np.unique(truth, return_inverse=True)[1]).tolist()}")
    print(f"provenance: {prov['tool']} {prov.get('version')} "
          f"engine={prov['params']['cluster']} device={prov['device']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
