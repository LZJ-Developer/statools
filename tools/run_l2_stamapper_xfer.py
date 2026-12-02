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

The tutorial trains at minibatch 8192 for 1000 epochs
(``pipeline.training``). ``--batch-size 8192`` runs that schedule -- one
permutation of the reference's cells per epoch, consumed 8,192 at a time with
a shorter tail batch (``drop_last=False``), both normalisers taken over the
batch, the best epoch's logits kept -- and ``--patience=N`` adds upstream's
early stop: N epochs without a new best, and only after epoch 500
(``train_minibatch``). An epoch here is 4 steps (30,370 rows / 8,192). Without
the flag the driver runs whole-graph at the
500 steps of the tracer's upstream measurement, the port's original path. The
remaining structural differences are listed in ``statools.stamapper``'s module
docstring; the short list is h_dim 256 vs 512, no ``num>1`` ensemble, and a
best-step readout by the section's accuracy unless ``cluster_key`` supplies the
AMI rule. Dropout is upstream's by default -- 0.2 on each layer's activation,
0.6 on the head's coefficients -- and the numbers recorded in
``docs/acceptance.md`` were measured before it existed, at 0.

    python tools/run_l2_stamapper_xfer.py [steps] [--batch-size=8192]
                                          [--patience=100] [--hidden=512]--hidden=512]
                                          [--seed=1234]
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
    steps = int(argv[1]) if len(argv) > 1 and argv[1].isdigit() else STEPS
    batch = next((int(a.split("=", 1)[1]) for a in argv[1:]
                  if a.startswith("--batch-size=")), None)
    patience = next((int(a.split("=", 1)[1]) for a in argv[1:]
                     if a.startswith("--patience=")), None)
    hidden = next((int(a.split("=", 1)[1]) for a in argv[1:]
                   if a.startswith("--hidden=")), 256)
    seed = next((int(a.split("=", 1)[1]) for a in argv[1:]
                 if a.startswith("--seed=")), 1234)
    section = ad.read_h5ad(SECTION)
    reference = ad.read_h5ad(REFERENCE)
    labels = np.asarray(section.obs["celltype"].astype(str))
    print(f"section {section.shape[0]} spots x {section.shape[1]} genes, "
          f"{np.unique(labels).size} cell types; reference "
          f"{reference.shape[0]} cells x {reference.shape[1]} genes")

    t0 = time.perf_counter()
    stamapper(section, reference=reference, labels_key="celltype",
              n_epochs=steps, batch_size=batch, patience=patience,
              hidden=hidden, seed=seed)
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
    mode = ("whole-graph" if batch is None
            else f"minibatch {batch} ({training['steps_per_epoch']} steps/epoch)")
    mode += f", hidden {hidden}"
    print(f"\n{training['steps']} {mode} steps in {seconds:.1f} s "
          f"(loss {training['first_loss']:.4f} -> "
          f"{training['last_loss']:.4f})")
    if training.get("best_step"):
        print(f"  best step {training['best_step']} (epoch "
              f"{training['best_epoch']}) on the section's labels "
              f"(accuracy {training['best_accuracy']:.4f}); "
              f"stopped_early={training['stopped_early']}")
    print(f"  scored {score.get('n_scored')} spots; "
          f"{score.get('n_unscored_absent_class', 0)} carry a class the "
          f"reference does not have")
    print(f"\n{'upstream (paper)':>28s}  {TUTORIAL}")
    print(f"{'upstream (measured)':>28s}  {UPSTREAM_MEASURED}")
    print(f"{'port':>28s}  accuracy {score.get('accuracy'):.4f} / macro F1 "
          f"{score.get('macro_f1'):.4f} -- this port's own run at "
          f"{training['steps']} {mode} steps, seed {provenance['seed']}")
    if batch is None:
        print("  the best step's logits are returned (upstream keeps its best "
              "epoch by AMI; the port selects by the section's accuracy); "
              "with batch_size=None one step is one epoch, so a 500-step run "
              "is 500 epochs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
