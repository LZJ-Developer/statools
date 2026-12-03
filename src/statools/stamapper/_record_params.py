"""Host-side helpers for :mod:`statools.stamapper` (moved verbatim).

The entry point lives in the package ``__init__``; each module here owns one
stage of the pipeline so no file has to carry the whole tool: input contract,
feature/graph construction, the training driver and the write-back.
"""
from __future__ import annotations

from statools import _runrecord as _record
from statools.stamapper._notes import (
    HEADS,
    HIDDEN,
    LABEL_SMOOTHING,
    LR,
    SIM_NEIGHBORS,
    SIM_PCS,
    SLOPE,
    STOP_FLOOR_EPOCH,
    WEIGHT_DECAY,
)


def _params_record(spatial_key, reference_key, labels_key, n_genes, per_cell,
                   n_epochs, batch_size, patience, first_loss, last_loss,
                   train_info, hidden, max_reference, seed,
                   n_reference, n_target, selected, classes, counts,
                   sim_counts, classes_rule, cluster_key=None,
                   best_rule=("held-out section accuracy; the last step when "
                              "the section has no labels (upstream: AMI "
                              "against a section clustering)")) -> dict:
    """The params half of the record: every value next to its rule and evidence.

    A default that the L2 driver's protocol sets says so; the evidence is this
    run's measurement (the graph's per-relation edge counts, the selected gene
    count, the reference's cell count), never the acceptance row's number.
    """
    # Deferred: the entry point imports this module, so the registered function
    # (whose signature the rules read) is looked up at call time.
    from statools.stamapper import stamapper

    return {
        "spatial_key": _record.param(
            spatial_key,
            _record.rule_for(stamapper, "spatial_key", spatial_key)),
        "reference_key": _record.param(
            reference_key,
            _record.rule_for(stamapper, "reference_key", reference_key)),
        "labels_key": _record.param(
            labels_key,
            _record.rule_for(stamapper, "labels_key", labels_key)),
        "cluster_key": _record.param(
            cluster_key, best_rule,
            {"best_ami": train_info["best_ami"],
             "selector": train_info["selector"]}),
        "n_genes": _record.param(
            None if n_genes is None else int(n_genes),
            ("the shared panel: every gene both inputs carry, which is the "
             "tutorial's branch for a panel under 2,000 genes"
             if n_genes is None else
             _record.rule_for(stamapper, "n_genes", n_genes)),
            {"selected": int(selected)}),
        "per_cell": _record.param(
            None if per_cell is None else int(per_cell),
            ("every non-zero entry is an 'express' edge (upstream's ov_adj is "
             "the count matrix itself)"
             if _record.rule_for(stamapper, "per_cell", per_cell)
             == "tool default (unchanged)" else "caller"),
            {"express_edges": int(counts["express"])}),
        "similar_to": _record.param(
            {"n_pcs": SIM_PCS, "neighbors": SIM_NEIGHBORS,
             "reference": "same-label edges only",
             "blocks": "block diagonal: no reference-cell-to-spot edge"},
            "expression 5-NN on 30 PCs, the reference restricted to same-label "
            "edges (preprocess_aligned -> quick_preprocess -> get_scnet, then "
            "filter_celltype_KNN)",
            {"edges": int(counts["similar_to"]),
             "reference_edges": int(sim_counts.get("reference", 0)),
             "section_edges": int(sim_counts.get("section", 0))}),
        "n_epochs": _record.param(
            int(n_epochs),
            ("the L2 driver's 100 steps (tools/run_l2_stamapper.py)"
             if _record.rule_for(stamapper, "n_epochs", n_epochs)
             == "tool default (unchanged)" else "caller"),
            {"steps_run": int(train_info["steps"]),
             "first_loss": first_loss, "last_loss": last_loss}),
        "batch_size": _record.param(
            None if batch_size is None else int(batch_size),
            ("whole-graph steps: every training row is in every loss"
             if batch_size is None else
             "upstream's minibatch protocol (utils/train.py:train_minibatch, "
             "batch_size=8192)" if int(batch_size) == 8192 else "caller"),
            {"steps_per_epoch": train_info["steps_per_epoch"],
             "loss_rows": int(train_info["loss_rows"])}),
        "patience": _record.param(
            None if patience is None else int(patience),
            ("every step runs; the best step's logits are returned"
             if patience is None else
             "stop after this many steps without a new best held-out "
             "accuracy (upstream: 100 without AMI gain after epoch 500)"),
            {"best_step": train_info["best_step"],
             "best_epoch": train_info["best_epoch"],
             "best_accuracy": train_info["best_accuracy"],
             "stopped_early": bool(train_info["stopped_early"]),
             "stop_floor_epoch": STOP_FLOOR_EPOCH}),
        "hidden": _record.param(
            int(hidden),
            ("the L2 driver's width; PARAMETERS.py sets h_dim=512"
             if hidden == HIDDEN else
             _record.rule_for(stamapper, "hidden", hidden))),
        "max_reference": _record.param(
            None if max_reference is None else int(max_reference),
            ("all reference cells (the tutorial's reference)"
             if max_reference is None else
             _record.rule_for(stamapper, "max_reference", max_reference)),
            {"reference_cells": int(n_reference)}),
        "seed": _record.param(
            int(seed),
            ("the L2 driver's seed (tools/run_l2_stamapper.py); the product "
             "card and the tutorial use 42"
             if _record.rule_for(stamapper, "seed", seed)
             == "tool default (unchanged)" else "caller")),
        "n_reference": _record.param(int(n_reference), "measured on this call"),
        "n_target": _record.param(int(n_target), "measured on this call"),
        "selected_genes": _record.param(int(selected),
                                        "measured on this call"),
        "classes": _record.param([str(c) for c in classes], classes_rule),
        "graph": _record.param(
            {f"{name}_edges": int(n) for name, n in counts.items()},
            "measured on this call, from the graph that trained"),
        "model": _record.param(
            {"hidden": int(hidden), "heads": HEADS,
             "label_smoothing": LABEL_SMOOTHING, "negative_slope": SLOPE,
             "lr": LR, "weight_decay": WEIGHT_DECAY,
             "relations": ["express", "expressed_by", "similar_to",
                           "self_loop_cell", "self_loop_gene"]},
            "the L2 driver's CGGC (tools/run_l2_stamapper.py) over the "
            "aligned graph's five relations"),
    }
