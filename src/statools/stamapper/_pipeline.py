"""The two record-shaped outputs of :mod:`statools.stamapper`.

``_summary`` builds what the caller reads (classes, graph, training, score,
what is model-inferred) and ``_provenance`` the run record. Both are pure
dictionaries over values the entry point already computed -- keeping them here
is what lets the entry point stay a sequence of decisions.
"""
from __future__ import annotations

import time

import numpy as np

from statools import _runrecord as _record
from statools._version import __version__
from statools.stamapper._notes import (
    HEADS,
    LABEL_SMOOTHING,
    LR,
    SIM_NEIGHBORS,
    SIM_PCS,
    SLOPE,
    UPSTREAM_COMMIT,
    WEIGHT_DECAY,
)


def _summary(
    classes,
    cluster_key,
    clusters,
    counts,
    device,
    first_loss,
    hidden,
    k,
    labels_key,
    last_loss,
    n_epochs,
    n_ref,
    n_target,
    names_t,
    predicted,
    probabilities,
    reference,
    reference_key,
    score,
    sim_counts,
    subsampled,
    train_info,
) -> tuple:
    """The run's summary, and the graph statistics inside it."""
    graph_stats = {
        f"{name}_edges": int(n) for name, n in counts.items()
    }
    graph_stats["similar_to_reference_edges"] = int(sim_counts.get("reference", 0))
    graph_stats["similar_to_section_edges"] = int(sim_counts.get("section", 0))
    graph_stats["similar_to_rule"] = (
        f"expression {SIM_NEIGHBORS}-NN on {SIM_PCS} PCs, block diagonal; the "
        "reference's edges are restricted to same-label pairs")
    graph_stats["n_cells"] = int(n_ref + n_target)
    graph_stats["n_genes"] = int(k)
    max_prob = probabilities.max(axis=1)
    summary = {
        "classes": [str(c) for c in classes],
        "reference": {
            "present": reference is not None,
            "cells": int(n_ref),
            "labels_key": reference_key if reference is not None else None,
            "subsampled": bool(subsampled),
        },
        "target": {"spots": n_target, "labels_key": labels_key,
                   "cluster_key": cluster_key},
        "genes": {"selected": k, "input_named": names_t is not None},
        "graph": graph_stats,
        "training": {
            "epochs": int(n_epochs),
            **train_info,
            "hidden": int(hidden),
            "heads": HEADS,
            "first_loss": first_loss,
            "last_loss": last_loss,
            "device": device,
        },
        "prediction": {
            "counts": {str(c): int((predicted == c).sum()) for c in classes},
            "mean_max_prob": float(max_prob.mean()),
            "min_max_prob": float(max_prob.min()),
        },
        "score": score,
        "evidence": {
            "predicted": "model-inferred (the classifier's argmax per spot)",
            "probabilities": "model-inferred (softmax over the classifier's "
                             "logits, one column per class)",
            "score": ("model-inferred (computed from the model's predictions; "
                      "a fit on labels the model saw, not a held-out estimate)"
                      if score is not None else
                      "model-inferred (no section labels supplied, so no score)"),
            "prediction_counts": "model-inferred (counts of the predicted "
                                 "argmax per class)",
            "training_loss": "model-inferred (the label-smoothed "
                             "class-weighted cross-entropy)",
        },
        "l2": {
            "xfer": {
                "port": {"driver": "tools/run_l2_stamapper_xfer.py",
                         "protocol": "30,370-cell scRNA reference + 18,586 "
                                     "MERFISH spots, 154 shared genes, seed "
                                     "1234; whole-graph or --batch-size=8192 "
                                     "(upstream's minibatch protocol)"},
                "upstream": {
                    "paper": {"accuracy": 0.869, "macro_f1": 0.596},
                    "measured": {"accuracy": 0.86495, "macro_f1": 0.59467,
                                 "epochs": 500, "on": "2026-11-25",
                                 "source": "the authors' pipeline, run by the "
                                           "tracer: not this port's number"},
                },
            },
            "transductive": {
                "driver": "tools/run_l2_stamapper.py",
                "protocol": "18,586 spots x 161 genes, no reference, 100 "
                            "whole-graph steps, seed 1234",
            },
            "caveat": "the port's numbers are its own runs; the tutorial's "
                      "0.869 / 0.596 is the authors' pipeline, and the "
                      "transductive fit is scored on labels the model saw",
        },
        "not_claimed": [
            "the authors' 0.869 / 0.596 as this port's score",
            ("a held-out estimate, an embedding, unknown detection or gene "
             "modules"),
            ("upstream's ensemble of heads per cell type, or its approximate "
             "kNN above 4,096 points"),
        ],
    }

    return summary, graph_stats


def _provenance(
    best_rule,
    coords,
    device,
    dropout_attn,
    dropout_hidden,
    graph_stats,
    hidden,
    inferred,
    predicted,
    probabilities,
    record_params,
    seed,
    t0,
    x_r_al,
    x_t,
    y_r,
    y_t,
) -> dict:
    """The run record: parameters, inputs, outputs and the model's provenance."""
    provenance = {
        "tool": "stamapper",
        "version": __version__,
        "seed": int(seed),
        "params": _record.flat(record_params),
        "model": {"graph": "heterogeneous cell-gene, five relations",
                  "hidden": int(hidden), "heads": HEADS,
                  "label_smoothing": LABEL_SMOOTHING,
                  "negative_slope": SLOPE, "lr": LR,
                  "weight_decay": WEIGHT_DECAY,
                  "best_epoch_rule": best_rule,
                  "dropout": {"hidden": float(dropout_hidden),
                              "attention": float(dropout_attn),
                              "mode": ("training steps draw it; the scored "
                                       "logits are read in eval mode "
                                       "(infer_for_nodes)"
                                       if dropout_hidden or dropout_attn else
                                       "off; upstream trains with 0.2 / 0.6")}},
        "device": device,
        "upstream_commit": UPSTREAM_COMMIT,
        "graph": graph_stats,
        "runtime_s": round(time.perf_counter() - t0, 3),
    }
    provenance["record"] = _record.build(
        tool="stamapper",
        params=record_params,
        inputs={
            "x": _record.digest(x_t),
            "coords": _record.digest(coords),
            "reference_x": (None if x_r_al is None
                            else _record.digest(x_r_al)),
            "reference_labels": (None if y_r is None
                                 else _record.digest(np.asarray(y_r))),
            "section_labels": (None if y_t is None
                               else _record.digest(np.asarray(y_t))),
        },
        outputs={"probabilities": _record.digest(probabilities),
                 "predicted": _record.digest(np.asarray(predicted))},
        device=device,
        model_inferred=inferred,
        determinism={
            "class": "seed_sensitive",
            "note": "edge sampling and the module weights both come from the "
                    "seed; the L2 driver measured 0.7277 accuracy / 0.6056 "
                    "macro F1 at seed 1234 on 18,586 spots x 161 genes, and no "
                    "run-to-run envelope beyond that has been measured",
        },
        upstream_commit=UPSTREAM_COMMIT,
    )
    return provenance
