"""L2 for stavelo on tutorial T1 (DLPFC 151676, spliced/unspliced).

The tutorial prints no accuracy: it plots the velocity field and a
`velocity_graph`. So the bar is the tutorial's own input and parameters on the
port's kernel, plus the numbers the tutorial *does* pin down structurally:
3,430 of 3,455 spots sit in the annotated set its loom is intersected with,
19,954 spatial edges at `rad_cutoff=150` (that count excludes the self-loops
`Cal_Spatial_Net` drops), 1,000 genes, 5.82 neighbours per cell, 1,000 epochs.
The run prints all four; they match.

    python tools/run_l2_stavelo.py [n_epochs] [n_genes]

What the run reports is what the loss optimises (mean cosine of the predicted
`ds`/`du` against the observed moments) and one property the loss does not
ask for (spatial smoothness of the velocity field). Neither is an independent
accuracy: no anchor exists, and upstream's own `Veloc.step` draws its noise
from torch's ambient RNG, so a step-by-step diff needs both sides pinned to
the same noise first (see ``tools/diag_stax_trace.py`` for that pattern).
"""
import sys
import time

import anndata as ad
import numpy as np
from _data import data
from scipy import sparse

from statools.kernels.stavelo import Veloc
from statools.stagate import _graph

CASE =(data("tutorial/stavelo/DLPFC_151676_velo_in_tissue.h5ad"))
ANNOT = data("tutorial/stagate/Data/DLPFC_annotations/151676_truth.txt")
RAD = 150.0


def _annotated():
    """Barcodes whose layer field is not empty, ``-1`` suffix and all.

    The file lists all 3,455 barcodes; the 25 with nothing in the second
    column are the ones the tutorial's ``isna() == False`` drops.
    """
    names = set()
    with open(ANNOT) as fh:
        for line in fh:
            barcode, _, layer = line.rstrip("\n").partition("\t")
            if layer.strip():
                names.add(barcode)
    return names


def pick_genes(s, u, n_genes):
    """scvelo's min_shared_counts=2, then n_top_genes on spliced after log."""
    shared = np.minimum(np.asarray(s.sum(0)).ravel(),
                        np.asarray(u.sum(0)).ravel())
    keep = np.flatnonzero(shared >= 2)
    s, u = s[:, keep], u[:, keep]
    # per-cell median scaling, then log1p on both layers (scvelo's order)
    for m in (s, u):
        per = np.asarray(m.sum(1)).ravel()
        m.data *= np.repeat(1e4 / np.maximum(per, 1e-9), np.diff(m.indptr))
    s.data = np.log1p(s.data)
    u.data = np.log1p(u.data)
    mean = np.asarray(s.mean(0)).ravel()
    var = np.asarray(s.multiply(s).mean(0)).ravel() - mean ** 2
    disp = np.where(var > 0, var / np.maximum(mean, 1e-9), 0)
    top = np.argsort(-disp)[:n_genes]
    return s[:, top], u[:, top], keep.size


def main(argv):
    epochs = int(argv[1]) if len(argv) > 1 else 1000
    n_genes = int(argv[2]) if len(argv) > 2 else 1000
    dump = None
    for a in argv[1:]:
        if a.startswith("--dump="):
            dump = a.split("=", 1)[1]
    adata = ad.read_h5ad(CASE)
    # the tutorial's spot set is its loom intersected with the *annotated*
    # Visium spots (cells 4-5: drop the layer-less, then keep those in the
    # loom). That is 3,430 of the file's 3,455; the 25 without a layer are in
    # the file but not in the tutorial's run, and keeping them is what moved
    # the graph from 19,954 edges to 23,495
    annot = _annotated()
    keep = np.array([str(n) + "-1" in annot for n in adata.obs_names])
    print(f"{keep.sum()} of {adata.n_obs} spots carry a layer annotation "
          "(the tutorial's spot set)")
    adata = adata[keep].copy()
    coords = np.asarray(adata.obsm["spatial"], np.float64)
    n0 = adata.n_obs
    s = sparse.csr_matrix(adata.layers["spliced"], dtype=np.float64)
    u = sparse.csr_matrix(adata.layers["unspliced"], dtype=np.float64)
    s, u, n_after_filter = pick_genes(s, u, n_genes)
    n = s.shape[0]
    print(f"{n0} spots -> {n} after filter ({n_after_filter} genes pass "
          f"min_shared_counts=2) -> {s.shape[1]} genes")

    # spatial graph at the tutorial's cutoff, with self-loops as upstream adds.
    # `Cal_Spatial_Net` drops `Distance > 0` rows from what it prints, so the
    # tutorial's 19,954 counts the directed edges without the 3,430 loops;
    # `_graph` carries both, and the two numbers below are the same graph.
    src, dst, _deg, _med = _graph(coords, RAD)
    loops = int((src == dst).sum())
    print(f"graph: radius {RAD:.0f}, {src.size - loops} directed edges + "
          f"{loops} self-loops, {(src.size - loops) / n:.2f} per cell "
          f"(tutorial: 19954 edges, 3430 cells, 5.82/cell)")
    # The observed moments come from the Spatial_Net rows alone. `_graph` also
    # appends the identity -- `Data`'s G + I, for message passing -- and feeding
    # those loops into W inverts the target: a self-loop's distance is 0, so its
    # weight is 1/max(0, 1e-9) = 1e9, row normalisation leaves W ~ I, and
    # `W @ s - s` is then cancellation noise (measured |ds| 1.9e-10 against
    # |s| 4.3, every row). Upstream's `utils._obs_deriv` builds W from the
    # Cell1/Cell2 rows only, and its edge list is the same graph without the
    # loops: 20,040 edges on 3,455 cells = 5.80/cell, exactly this list minus
    # the 3,455 loops.
    nl = src != dst
    dist = np.linalg.norm(coords[dst] - coords[src], axis=1)
    w = sparse.csr_matrix((1.0 / np.maximum(dist[nl], 1e-9), (src[nl], dst[nl])),
                          shape=(n, n))
    rs = np.asarray(w.sum(1)).ravel()
    w = sparse.diags(np.where(rs > 0, 1.0 / np.maximum(rs, 1e-12), 0.0)) @ w
    s_dense = np.asarray(s.todense(), np.float32)
    u_dense = np.asarray(u.todense(), np.float32)
    ds = np.asarray(w @ s_dense - s_dense, np.float32)
    du = np.asarray(w @ u_dense - u_dense, np.float32)
    # A target that is cancellation noise trains nothing and scores nothing,
    # and every symptom looks like a broken model. The ratio against the input
    # is the cheap test: both are sums over the same spots, so a factor of
    # 1e-10 means the neighbour mean collapsed onto the spot itself.
    ratio = (np.median(np.linalg.norm(ds, axis=1))
             / np.median(np.linalg.norm(s_dense, axis=1)))
    if ratio < 1e-3:
        raise SystemExit(
            f"observed moments are cancellation noise: |ds|/|s| = {ratio:.1e}. "
            f"The weight matrix has collapsed onto the identity -- check that "
            f"the graph's self-loops stay out of it.")
    x = np.concatenate([u_dense, s_dense], axis=1)

    if dump:
        # the input the torch-side second column trains on, plus the target it
        # will be scored against: upstream's own `utils._obs_deriv` is
        # `W @ X - X` with this same row-normalised inverse-distance W, so the
        # cosine numbers on the two sides are one quantity, not two conventions
        np.savez(dump, s=s_dense, u=u_dense, ds=ds, du=du, coords=coords,
                 src=src, dst=dst)
        print(f"input -> {dump}")

    t0 = time.perf_counter()
    model = Veloc(x, src, dst, {"s": s_dense, "u": u_dense, "ds": ds, "du": du},
                  dims=(s.shape[1], 512, 30, 512), seed=1234)
    hist = []
    for epoch in range(epochs):
        hist.append(model.step())
        if epoch in (0, 9, 99, epochs - 1):
            print(f"  epoch {epoch + 1:5d}  loss {hist[-1]:.4f}")
    seconds = time.perf_counter() - t0
    model.forward()
    v = np.asarray(model.dev.read("ds", (n, s.shape[1])))
    F = s.shape[1]

    def cos_rows(a, b):
        # torch.nn.functional.cosine_similarity, which is what the kernel's
        # COSG computes: every row contributes, the denominator is clamped at
        # 1e-8, and a zero vector scores 0 against nothing in particular. An
        # earlier version of this helper skipped zero rows instead, and the
        # 0.86 it printed was not the quantity the loss optimises.
        na = np.maximum(np.linalg.norm(a, axis=1), 1e-8)
        nb = np.maximum(np.linalg.norm(b, axis=1), 1e-8)
        return (a * b).sum(1) / (na * nb)

    fit_ds = cos_rows(v, ds)
    fit_du = cos_rows(np.asarray(model.dev.read("du", (n, F))), du)
    # neighbours' mean velocity -- smoothness is not in the objective
    acc = np.zeros_like(v)
    np.add.at(acc, src, v[dst])
    cnt = np.bincount(src, minlength=n)
    smooth = cos_rows(v, acc / np.maximum(cnt, 1)[:, None])

    print(f"\n{epochs} epochs in {seconds:.1f} s")
    print(f"fit   mean cos(ds, obs) {fit_ds.mean():.3f}   "
          f"mean cos(du, obs) {fit_du.mean():.3f}")
    print(f"smooth mean cos(v, neighbour-mean v) {smooth.mean():.3f}")
    print(f"\n{'tutorial':>22s}  no number (velocity field + velocity_graph)")
    print(f"{'port':>22s}  3430/19954/1000 structural bar: "
          f"{n}/{src.size - loops}/{F}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
