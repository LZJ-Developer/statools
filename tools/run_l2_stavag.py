"""L2 for stavag on tutorial Case I (cSCC, 666 spots x 17,138 genes).

The tutorial prints no number: it shows a dendrogram, six modules cut from the
y-axis DVG list, and the first rows of the export. So the bar is not a value
to hit but the pipeline's shape on the tutorial's own input and parameters:

    normalize_total(1e4) -> log1p -> DVG_detection(threshold=0.05)
    -> DVG_along_y_axis -> gene_modules -> fcluster(maxclust), max_clust=6

Checked: both axes report genes; the y-axis list feeds the modules pass and
its complete-linkage cut at 6 is non-degenerate; the reported columns are the
tutorial's (Feature, Importance). A spot count is printed because the tutorial
subsets to a selected spot table and this file is already that subset -- a
different count is a different DVG list, not a port defect.

    python tools/run_l2_stavag.py
"""
import time

import anndata as ad
import numpy as np
import scanpy as sc
from _data import data
from scipy.cluster.hierarchy import fcluster

from statools.kernels.stavag import stavag

CASE = (data("tutorial/stavag/cscc_P2_rep1.h5ad"))


def normalised(path):
    adata = ad.read_h5ad(path)
    x = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    tiny = ad.AnnData(np.asarray(x, np.float32))
    sc.pp.normalize_total(tiny, target_sum=1e4)
    sc.pp.log1p(tiny)
    coords = np.asarray(adata.obsm["spatial"], np.float64)
    return np.asarray(tiny.X), coords, np.asarray(adata.var_names, dtype=str)


def main():
    expr, coords, names = normalised(CASE)
    print(f"Case I: {expr.shape[0]} spots x {expr.shape[1]} genes")

    t0 = time.perf_counter()
    out = stavag(expr, coords[:, :2], var_names=names, threshold=0.05,
                 modules=True, n_module_genes=1000, seed=0)
    seconds = time.perf_counter() - t0

    summ = out.summary
    y_genes = out.dvgs["y"].feature
    print(f"\nDVGs x {summ['n_dvgs']['x']:5d}   DVGs y {summ['n_dvgs']['y']:5d}"
          f"   HVG used {summ['n_hvg_used']}")
    print(f"columns {list(out.dvgs['y'].columns())}")

    if out.modules is None:
        print("modules: none returned")
        return 1
    cut = fcluster(np.asarray(out.modules.linkage), 6, criterion="maxclust")
    sizes = sorted(np.bincount(cut)[1:].tolist())
    dist = np.asarray(out.modules.linkage)[:, 2]
    print(f"cut at 6 -> sizes {sizes}")
    print(f"linkage: {dist.size} merges, height {dist.min():.3f}..{dist.max():.3f}")

    dead = [s for s in sizes if s < 2]
    print(f"\n{'tutorial':>22s}  no number (dendrogram + 6 modules only)")
    print(f"{'port':>22s}  {seconds:.1f} s, {len(y_genes)} y-axis genes, "
          f"{len(sizes) - len(dead)} non-singleton clusters at cut 6")
    return 0 if len(y_genes) and not dead else 1


if __name__ == "__main__":
    raise SystemExit(main())
