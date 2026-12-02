"""L2 for stamapper on tutorial T1's spatial half (MERFISH hypothalamus, 18,586
spots x 161 genes, annotated with the section's own cell types).

The tutorial's reported number is **Accuracy 0.869 / Macro F1 0.596** for
transferring a single-cell reference's labels onto these spots. The 30,370-cell
scRNA reference is on this machine
(`viewer-datasets/tutorial/stamapper/hypothalamic_sc.h5ad`, 30,370 x 20,320,
`obs['celltype']` with 12 types); what is missing is the port of upstream's
heterogeneous-graph pipeline that consumes it. Until that port exists this runs
the graph half the reference feeds: the same heterogeneous graph (five
relations: express, expressed_by, similar_to, the two self loops), the same
three modules, and this section's own annotation standing in for the
reference's labels.

Two deviations, both visible in the number:

* the reference is replaced by the section's own annotation, so what is
  measured is not cross-platform transfer;
* there is no held-out split: every spot's label enters the loss. The head can
  narrow the loss to a row set (``set_rows``), but a held-out split is a
  different experiment than the transductive fit the tutorial runs; the score
  is therefore a fit on labels the model saw, and the driver says so where it
  prints.

    python tools/run_l2_stamapper.py [steps]
"""
import sys
import time

import anndata as ad
import numpy as np
from _data import data
from sklearn.metrics import accuracy_score, f1_score

from statools.kernels.core import Device
from statools.kernels.stamapper import CGGC
from statools.stagate import _prepare
from statools.stagate import _radius_graph as _graph

H5 = (data("tutorial/stamapper/MERFISH_hypothalamic_15.h5ad"))
TUTORIAL = ("Accuracy 0.869 / Macro F1 0.596 (cross-platform transfer; "
            "upstream's pipeline over the sc reference)")
RAD = 28.0          # `_resolve_radius` on this section's coordinates
PER_CELL = 20       # expressed genes kept as edges per spot


def build_edges(X, coords, rng):
    """The five relations `datapair/aligned.py:443-467` builds."""
    n_cell, n_gene = X.shape
    c, g = [], []
    for i in range(n_cell):
        nz = np.flatnonzero(X[i] > 0)
        if nz.size > PER_CELL:
            nz = rng.choice(nz, PER_CELL, replace=False)
        c.append(np.full(nz.size, i, np.int64))
        g.append(nz.astype(np.int64))
    c, g = np.concatenate(c), np.concatenate(g)
    src, dst, _d, _m = _graph(coords, RAD)
    loop_c = np.arange(n_cell, dtype=np.int64)
    loop_g = np.arange(n_gene, dtype=np.int64)
    edges = {
        "express": ("cell", "gene", c, g),
        "self_loop_cell": ("cell", "cell", loop_c, loop_c),
        "expressed_by": ("gene", "cell", g, c),
        "similar_to": ("cell", "cell", src.astype(np.int64),
                       dst.astype(np.int64)),
        "self_loop_gene": ("gene", "gene", loop_g, loop_g),
    }
    return edges, c.size, src.size


def main(argv):
    steps = int(argv[1]) if len(argv) > 1 else 100
    adata = ad.read_h5ad(H5)
    x = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    coords = np.asarray(adata.obsm["spatial"], np.float64)
    labels_raw = np.asarray(adata.obs["celltype"].astype(str))
    classes, y = np.unique(labels_raw, return_inverse=True)
    matrix, _ = _prepare(np.asarray(x, np.float32), x.shape[1], "seurat")
    # a dense small matrix, scaled to the unit variance the graph expects
    matrix = (matrix - matrix.mean(0)) / np.maximum(matrix.std(0), 1e-6)
    matrix = matrix.astype(np.float32)
    n_cell, n_gene = matrix.shape
    print(f"{n_cell} spots x {n_gene} genes, {len(classes)} cell types")

    rng = np.random.RandomState(1234)
    edges, n_expr, n_sim = build_edges(x, coords, rng)
    print(f"graph: express {n_expr}, similar_to {n_sim}, "
          f"self loops {n_cell}/{n_gene}")

    # No row mask: every spot is labelled and the graph is transductive, so
    # the loss covers every row. `set_rows` could narrow it, but a held-out
    # split is a different experiment; this reports the fit, and says so.
    counts = np.bincount(y, minlength=len(classes)).astype(np.float64)
    cw = 1.0 / np.sqrt(np.maximum(counts, 1.0))
    weights = (cw / cw.sum()).astype(np.float32)

    dev = Device()
    t0 = time.perf_counter()
    model = CGGC(dev, n_cell, n_gene, n_gene, 256, 12, len(classes), edges,
                 seed=1234, eps=0.1, slope=0.05, lr=3e-4, wd=1e-2)
    model.set_inputs(matrix, y.astype(np.uint32), weights)
    losses = []
    for step in range(steps):
        model.run()
        losses.append(float(model.loss()))
        if step in (0, 9, steps - 1):
            print(f"  step {step + 1:4d}  loss {losses[-1]:.4f}")
    pred = np.asarray(model.logits()).argmax(1)
    seconds = time.perf_counter() - t0

    acc = accuracy_score(y, pred)
    f1 = f1_score(y, pred, average="macro")
    print(f"\n{steps} whole-graph steps in {seconds:.1f} s")
    print(f"transductive accuracy {acc:.4f}  macro F1 {f1:.4f}")
    print(f"\n{'tutorial':>22s}  {TUTORIAL}")
    print(f"{'port':>22s}  transductive accuracy {acc:.4f} on the section's "
          f"own annotation; the sc reference is present on this machine but "
          f"the reference path is in run_l2_stamapper_xfer.py; this run is a fit on "
          f"labels the model saw, not cross-platform transfer")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
