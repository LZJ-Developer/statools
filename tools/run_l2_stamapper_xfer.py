"""L2 for stamapper's cross-platform half: the tutorial's own task.

The tutorial transfers a 30,370-cell scRNA-seq reference's cell types onto
18,586 MERFISH hypothalamus spots (154 shared genes, 12 reference classes) and
reports **Accuracy 0.869 / Macro F1 0.596**. Both files are on this machine
(`viewer-datasets/tutorial/stamapper/`), and this driver runs the port on that
pair: the reference is the training signal, the section's spots are what is
scored, and the section's own `celltype` column scores them.

The port's line is the port's own number. The two upstream lines are not: the
paper's 0.869 / 0.596, and the number the tracer measured on 2026-11-25 by
running the authors' own pipeline at 500 epochs (0.86495 / 0.59467). They are
printed as provenance for the comparison, never as this port's result.

This is not a like-for-like budget. The tutorial trains at minibatch 8192 for
1000 epochs (``pipeline.training``), which this port cannot do -- its head has
one loss over all rows, no sampler -- so this runs whole-graph at the 500 steps
of the tracer's upstream measurement. The remaining structural differences are
listed in ``statools.stamapper``'s module docstring; the short list is h_dim
256 vs 512, no dropout, per-gene z-scored features instead of the raw
log-normalised block, and the cross-entropy's smoothing term over every row
instead of the reference's rows alone.

    python tools/run_l2_stamapper_xfer.py [steps]
"""
import sys
import time

import anndata as ad
import numpy as np
from _data import data

from statools.stamapper import stamapper

SECTION = data("tutorial/stamapper/MERFISH_hypothalamic_15.h5ad")
REFERENCE = data("tutorial/stamapper/hypothalamic_sc.h5ad")
TUTORIAL = "Accuracy 0.869 / Macro F1 0.596"
UPSTREAM_MEASURED = ("Accuracy 0.86495 / Macro F1 0.59467 at 500 epochs -- "
                     "measured 2026-11-25 by the tracer, on the authors' own "
                     "pipeline")
STEPS = 500


def main(argv):
    steps = int(argv[1]) if len(argv) > 1 else STEPS
    section = ad.read_h5ad(SECTION)
    reference = ad.read_h5ad(REFERENCE)
    labels = np.asarray(section.obs["celltype"].astype(str))
    print(f"section {section.shape[0]} spots x {section.shape[1]} genes, "
          f"{np.unique(labels).size} cell types; reference "
          f"{reference.shape[0]} cells x {reference.shape[1]} genes")

    t0 = time.perf_counter()
    stamapper(section, reference=reference, labels_key="celltype",
              n_epochs=steps)
    seconds = time.perf_counter() - t0
    summary = section.uns["STAMAPPER_summary"]
    provenance = section.uns["statools"]

    graph = summary["graph"]
    print(f"\ngraph: {graph['n_cells']:,d} cell nodes, "
          f"{graph['n_genes']} gene nodes")
    for name in ("express", "expressed_by", "similar_to", "self_loop_cell",
                 "self_loop_gene"):
        print(f"  {name:<15s} {graph[name + '_edges']:>10,d}")
    print(f"  similar_to      reference {graph['similar_to_reference_edges']:,d}"
          f" / section {graph['similar_to_section_edges']:,d}")
    print(f"  rule: {graph['similar_to_rule']}")

    score = summary["score"] or {}
    training = summary["training"]
    print(f"\n{steps} whole-graph steps in {seconds:.1f} s "
          f"(loss {training['first_loss']:.4f} -> "
          f"{training['last_loss']:.4f})")
    print(f"  scored {score.get('n_scored')} spots; "
          f"{score.get('n_unscored_absent_class', 0)} carry a class the "
          f"reference does not have")
    print(f"\n{'upstream (paper)':>28s}  {TUTORIAL}")
    print(f"{'upstream (measured)':>28s}  {UPSTREAM_MEASURED}")
    print(f"{'port':>28s}  accuracy {score.get('accuracy'):.4f} / macro F1 "
          f"{score.get('macro_f1'):.4f} -- this port's own whole-graph run at "
          f"{steps} steps, seed {provenance['seed']}")
    print("  no early stopping: upstream's calc_scores keeps the best epoch by "
          "AMI, and the port's accuracy oscillates with the step budget "
          "(0.5201 / 0.4002 / 0.6349 / 0.4362 at 50 / 100 / 200 / 500 steps), "
          "so the final step is this driver's readout, not the best one")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
