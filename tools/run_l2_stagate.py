"""L2 for stagate on Tutorial 1's own data: what ARI does the port reach?

The tutorial reports ARI 0.60 for DLPFC 151676 (tf1 implementation, 1000 epochs,
3000 HVG, 7 mclust clusters). This runs the *port* on the same file with the
same knobs and scores it against the authors' own layer annotation
(``151676_truth.txt``), which is the first time an L2 number here is measured
against the published labels rather than against ``obs['cluster']``.

    python tools/run_l2_stagate.py [n_epochs]

Writes nothing; prints the three numbers the L2 bar asks for.
"""
import sys
import time

import anndata as ad
import numpy as np
from _data import data
from sklearn.metrics import adjusted_rand_score

from statools import stagate

SPOTS = data("dlpfc/DLPFC_151676.h5ad")
TRUTH = (data("tutorial/stagate/Data/DLPFC_annotations/151676_truth.txt"))
TUTORIAL_ARI = 0.60          # stagate.readthedocs.io T1_DLPFC, tf1


def labels(path, obs_names):
    """barcode -> layer, as the authors published it (some spots are blank)."""
    raw = {}
    with open(path) as fh:
        for line in fh:
            barcode, layer = line.rstrip("\n").split("\t")
            if layer:
                raw[barcode] = layer
    return np.array([raw.get(b, "") for b in obs_names])


def main(argv):
    n_epochs = int(argv[1]) if len(argv) > 1 else 1000
    # `auto` leaves the count to the engine's BIC sweep over 4..12 -- the
    # product's default path -- so the L2 number can be read against what the
    # tool would do on its own, not only against a count we passed in.
    auto = len(argv) > 2 and argv[2] == "auto"
    adata = ad.read_h5ad(SPOTS)
    truth = labels(TRUTH, list(adata.obs_names))
    keep = truth != ""
    print(f"{adata.n_obs} spots x {adata.n_vars} genes, "
          f"{keep.sum()} with a published layer label, {len(set(truth[keep]))} layers")

    t0 = time.perf_counter()
    stagate(adata, n_domains=None if auto else 7, n_epochs=n_epochs,
            n_hvg=3000, seed=42)
    seconds = time.perf_counter() - t0

    pred = np.asarray(adata.obs["domain"])
    ari_all = adjusted_rand_score(truth[keep], pred[keep])
    provenance = adata.uns.get("statools", {}) if hasattr(adata, "uns") else {}
    clustering = (provenance.get("record", {}).get("params", {})
                  .get("n_domains", {}))
    print(f"\n{'tutorial (tf1)':>22s}  ARI {TUTORIAL_ARI:.4f}")
    print(f"{'port (this run)':>22s}  ARI {ari_all:.4f}   "
          f"{adata.n_obs} spots, {n_epochs} epochs, {seconds:.1f} s")
    print(f"{'domain count':>22s}  {clustering.get('value')} "
          f"({clustering.get('rule')})")
    if clustering.get("evidence", {}).get("bic"):
        evidence = clustering["evidence"]
        print(f"{'BIC curve':>22s}  {evidence['bic']}")
        print(f"{'resolved':>22s}  {evidence['resolved']} "
              f"margin {evidence['bic_margin']} ambiguous "
              f"{evidence['ambiguous_frac']}")
    print(f"{'domain sizes':>22s}  {np.bincount(pred).tolist()}")
    print(f"{'truth sizes':>22s}  "
          f"{np.bincount(np.unique(truth[keep], return_inverse=True)[1]).tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
