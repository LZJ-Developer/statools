"""STAMapper as a public entry point: a reference's cell types, transferred onto
a section by one heterogeneous cell-gene graph.

The authors' tutorial (``pipeline.training`` -> ``main_for_aligned``) does four
things, and this entry keeps the same split:

1. **preprocess** (``preprocess_aligned``): align the reference and the section
   on a shared same-symbol gene panel, normalise each block, pick cell features;
2. **graph** (``AlignedDataPair.make_whole_net``): one graph over cell and gene
   nodes -- ``express`` cell->gene, ``expressed_by`` gene->cell, ``similar_to``
   cell->cell, and a self loop on each node type;
3. **train** (``CGGCNet.forward``, which ``CGCNet`` inherits): the embedding
   layer over ``express``/``self_loop_cell``, two applications of a shared
   five-relation hidden block, then a 12-head GAT over ``expressed_by`` with
   LayerNorm and label-smoothed, class-weighted cross-entropy. Upstream computes
   the loss on the reference cells only (``logits[train_idx]``) and predicts
   every cell;
4. **readout**: the argmax class per section spot, with the class vocabulary
   coming only from the reference's label column.

The port is the graph half: ``statools.kernels.stamapper.CGGC`` runs those
three modules as one wgpu step, and this file is the host layer the package did
not have -- the input contract, the gene join, the graph, the label encoding,
the score and the evidence record.

Measured facts. Runs on tutorial T1 (MERFISH hypothalamus, 18,586 spots x 161
genes, 154 shared genes; reference 30,370 cells, 12 classes). C is the
reference's class count, and the section rows carry no training label: a device
row mask keeps them out of the loss, so only the reference cells train. A
minibatch epoch is one permutation of the 30,370 training rows, consumed 8,192
at a time with a shorter tail (``DataLoader(shuffle=True, drop_last=False)``),
which is 4 optimizer steps; ``batch_size=None`` is one whole-graph step per
epoch.

* **Transfer** (``tools/run_l2_stamapper_xfer.py``, the tutorial's own task):
  the reference trains, the section is scored. Graph -- express 1,451,057
  edges, similar_to 392,090 directed (reference 234,990 restricted to
  same-label pairs / section 157,100). Seed 1234, h_dim 256: 500 whole-graph
  steps score **0.8642 / 0.6153**; 500 minibatch-8192 steps (125 epochs) score
  **0.8589 / 0.5374**. At 2,000 minibatch-8192 steps with h_dim 512 -- 500
  epochs, the budget of the upstream measurement -- seed 1234 scores
  **0.8765 / 0.6096**, and seeds 1/2/3 score 0.8756 / 0.6518,
  0.8757 / 0.5757 and 0.8742 / 0.6034. The authors' pipeline on the same pair
  scores 0.86495 / 0.59467 at 500 epochs (measured 2026-11-25 on their own
  code); the paper reports 0.869 / 0.596. The four 2,000-step runs are
  0.005-0.008 above the paper's 0.869 and 0.009-0.012 above the measured
  accuracy, and, except seed 2 (0.5757), 0.009-0.057 above the measured macro
  F1; the whole-graph run matches the measured accuracy to 0.0008 and beats
  the measured macro F1 by 0.021; the 125-epoch minibatch run is below both.
  ``patience=100`` with the epoch-500 floor never fires in the four 500-epoch
  runs (their best epochs are 162-364). Features are upstream's
  ``normalize_default(target_sum=None)``: scale each block to its median
  library size, then log1p, then a per-gene z-score. The 1e4 scaling the port
  used before was ablated **under the earlier sentinel-class protocol** (0.043
  accuracy / 0.022 macro F1 at 2,000 steps, seed 1234; 0.8316 vs 0.8746 and
  0.5839 vs 0.6058 in ``tools/ablate_stamapper_norm.py``); that ablation has
  not been re-run after the row-mask and epoch-traversal fixes, so its gap is
  not a current number. The port's earlier 0.4362 whole-graph score was the
  same 1e4 scaling.
* **Transductive** (``tools/run_l2_stamapper.py``, no reference): the section's
  own ``celltype`` column is the training signal, so every scored label
  entered the loss. 100 steps take 2.9 s and score **0.7277 / 0.6056**. This
  is a fit on labels the model saw, not a held-out estimate and not the
  tutorial's task.

Deviations from the authors' configuration that the defaults carry:

* ``n_epochs=100`` is the transductive driver's budget; the transfer driver
  passes 500 and ``pipeline.training`` defaults to 1000. A measured number
  belongs to the steps that produced it, and the record carries them.
* ``hidden=256`` is the driver's width; ``PARAMETERS.py`` sets ``h_dim=512``.
* **Minibatching is the loss, not the graph.** ``batch_size`` is upstream's
  epoch traversal: one permutation of the training rows per epoch, consumed
  batch by batch, the tail batch shorter (``DataLoader(shuffle=True,
  drop_last=False)``); both loss normalisers are taken over the batch, as
  ``train_minibatch`` does. Propagation still runs over the whole graph,
  which is the value of upstream's fanout-50 sampler here because its average
  degree is far below 50. The default ``batch_size=None`` is one whole-graph
  step per epoch, so a number measured before this parameter stays
  reproducible by leaving it out.
* Features are per-gene z-scores within each block (upstream's
  ``scale_within``/``unit_var``) of ``normalize_default(target_sum=None)``'s
  output: library-size scaling to the block's **median**, then log1p.
* The loss is sliced to the training rows by a device row mask: with a
  reference those are its cells, transductively the section's labelled spots.
  The classifier is ``len(classes)``-way; a row outside the mask carries a
  dummy label index that the mask excludes, so it neither trains nor is
  scored.
* ``n_genes=None`` keeps every shared gene (154 here). Setting it selects by
  ``seurat`` variance on the concatenated matrix; upstream's
  ``preprocess_aligned`` instead unions per-dataset DEG/HVG lists.
* A class absent from the reference can never be predicted, as upstream.
* ``unknown_detection``, ``gene_modules``, the per-class probability file and
  the ``num>1`` ensemble are not built here. No embedding is written.
"""
from __future__ import annotations

import inspect
import math
import time
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Annotated, Any

import numpy as np

from statools import _runrecord as _record
from statools import _state
from statools import prep as _prep
from statools._registry import tool
from statools._schema import Param
from statools.errors import ToolError
from statools.kernels import mnn as _mnn

# The vendored source the modules reproduce (upstream/MANIFEST.json). ``CGCNet``
# is ``CGGCNet`` with the aligned graph's relation set; the layers this port runs
# are cggc.py/base_layers.py/hidden.py, and utils/train.py is the optimiser.
UPSTREAM_COMMIT = "28e06050e18340235dbd46929f8155411c2982a6"

# The L2 driver's constants (tools/run_l2_stamapper.py). The model width is the
# driver's 256, not PARAMETERS.py's 512; the tutorial's configuration is named
# in the deviations above. The attention head count, the smoothing and the
# optimiser are PARAMETERS.py / utils/train.py's own values, unchanged by the
# driver.
HIDDEN = 256
# Upstream's train-mode dropout (PARAMETERS.py: feat_drop=0, dropout=0.2 on the
# hidden applications, attn_drop=0.6 on the attention coefficients). It is on
# during `train_minibatch`'s optimisation steps and off for the scored logits:
# that loop reads the section's predictions from `infer_for_nodes`, which calls
# `model.train(False)`. Scoring the training forward's logits drops 60% of the
# head's attention coefficients and reports ~0.48 instead of ~0.86
# (measured 2026-12-02 on the tutorial pair).
DROPOUT_HIDDEN = 0.2
DROPOUT_ATTN = 0.6
HEADS = 12
LABEL_SMOOTHING = 0.1          # PARAMETERS.py _params_lossfunc smooth_eps
SLOPE = 0.05                   # PARAMETERS.py negative_slope
LR = 3e-4                      # utils/train.py:312
WEIGHT_DECAY = 1e-2            # utils/train.py:313
# train_minibatch's early-stop guard: ``if (cur_stable_epoch > 100) and
# (self._cur_epoch > 500): break``. Before epoch 500 the loop always runs on,
# however long the best epoch has stood.
STOP_FLOOR_EPOCH = 500
# train_minibatch only starts saving a checkpoint once ``_cur_epoch >=
# n_pass - 1``, and ``pipeline.training`` passes ``n_pass=100``.
AMI_FLOOR_EPOCH = 100
# ``similar_to``'s construction: ``preprocess_aligned(use_scnets=True,
# n_pcs=30, nneigh_scnet=5)`` -> ``quick_preprocess``' PCA(30) ->
# ``sc.pp.neighbors(n_pcs=30, n_neighbors=5)`` -> ``get_scnet``'s
# ``connectivities``. The two numbers are the tutorial's, not the driver's.
SIM_PCS = 30
SIM_NEIGHBORS = 5
# Every non-zero entry is an ``express`` edge, which is upstream's ``ov_adj``:
# the count matrix itself, not a sample of it. An int here bounds the graph.
PER_CELL = None
TARGET_SUM = 1e4
MIN_SHARED_GENES = 100         # the product card's precondition

# Labels the upstream loader treats as missing rather than as a class.
_BLANK_LABELS = ("", "nan", "NaN", "None", "none", "NA", "N/A")


@dataclass
class StamapperResult:
    """What the array form returns: the section's spots, classified.

    ``predicted`` is one class name per section spot, ``classes`` is the
    vocabulary (the reference's label column, or the section's own labels when
    no reference was given), and ``probabilities`` is ``(n_spots, n_classes)``
    from the classifier's softmax. The reference's own cells are not returned:
    they are training evidence, not the answer.
    """

    predicted: np.ndarray
    classes: np.ndarray
    probabilities: np.ndarray
    summary: dict
    provenance: dict


def _package_version() -> str:
    try:
        return version("statools")
    except PackageNotFoundError:  # a checkout that was never installed
        return "0+unknown"


def _rule(name, value) -> str:
    """Whether ``value`` is the signature's default, carried through unchanged."""
    dflt = inspect.signature(stamapper).parameters[name].default
    return "tool default (unchanged)" if value == dflt else "caller"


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
    return {
        "spatial_key": _record.param(spatial_key,
                                     _rule("spatial_key", spatial_key)),
        "reference_key": _record.param(reference_key,
                                       _rule("reference_key", reference_key)),
        "labels_key": _record.param(labels_key,
                                    _rule("labels_key", labels_key)),
        "cluster_key": _record.param(
            cluster_key, best_rule,
            {"best_ami": train_info["best_ami"],
             "selector": train_info["selector"]}),
        "n_genes": _record.param(
            None if n_genes is None else int(n_genes),
            ("the shared panel: every gene both inputs carry, which is the "
             "tutorial's branch for a panel under 2,000 genes"
             if n_genes is None else _rule("n_genes", n_genes)),
            {"selected": int(selected)}),
        "per_cell": _record.param(
            None if per_cell is None else int(per_cell),
            ("every non-zero entry is an 'express' edge (upstream's ov_adj is "
             "the count matrix itself)"
             if per_cell == inspect.signature(stamapper)
             .parameters["per_cell"].default else "caller"),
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
             if n_epochs == inspect.signature(stamapper)
             .parameters["n_epochs"].default else "caller"),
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
             if hidden == HIDDEN else _rule("hidden", hidden))),
        "max_reference": _record.param(
            None if max_reference is None else int(max_reference),
            ("all reference cells (the tutorial's reference)"
             if max_reference is None else _rule("max_reference",
                                                 max_reference)),
            {"reference_cells": int(n_reference)}),
        "seed": _record.param(
            int(seed),
            ("the L2 driver's seed (tools/run_l2_stamapper.py); the product "
             "card and the tutorial use 42"
             if seed == inspect.signature(stamapper).parameters["seed"].default
             else "caller")),
        "n_reference": _record.param(int(n_reference), "measured on this call"),
        "n_target": _record.param(int(n_target), "measured on this call"),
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


@tool
def stamapper(
    data: Annotated[Any, Param(
        description="The spatial section: an AnnData-like object with "
                    "obs/obsm/layers, or a dict with 'x' (n x G counts), "
                    "'coords' (n x 2), and optionally 'genes' and 'labels'.")],
    *,
    spatial_key: Annotated[str, Param(
        description="obsm key holding the section's coordinates, in the "
                    "section's own coordinate units.")] = "spatial",
    reference: Annotated[Any, Param(
        description="Optional labelled scRNA reference: an AnnData-like object "
                    "with counts in X and a label column, or a dict with 'x', "
                    "'labels' and optionally 'genes'. When given, the model "
                    "trains on the reference's cells and the section's spots "
                    "are predicted; when absent, the section's own label "
                    "column is the training signal (the L2 driver's "
                    "transductive fit).")] = None,
    reference_key: Annotated[str, Param(
        description="reference.obs column (or dict key 'labels') with one "
                    "cell-type label per reference cell. These are the only "
                    "classes the tool can predict.")] = "celltype",
    labels_key: Annotated[str | None, Param(
        description="obs column (or dict key) with one label per section spot. "
                    "Required when there is no reference (the fit trains on "
                    "it); with a reference it is used only to score the "
                    "transfer. None reads 'celltype' when present, else "
                    "'labels'/'truth' in the dict form.")] = None,
    cluster_key: Annotated[str | None, Param(
        description="obs column (or dict key 'clusters') holding an existing "
                    "clustering of the section -- upstream's ``key_clust``. "
                    "When given, the best epoch is chosen by adjusted mutual "
                    "information against it, as ``train_minibatch`` does from "
                    "epoch 100 on, and the section labels only report a score. "
                    "None chooses by held-out accuracy when section labels "
                    "exist, else keeps the last step.")] = None,
    n_genes: Annotated[int | None, Param(
        description="Gene panel size. None keeps every gene shared by the "
                    "reference and the section (the tutorial's pair shares "
                    "154, and its own branch for a panel under 2,000 genes is "
                    "the whole shared panel); a value selects that many by "
                    "seurat variance on the concatenated matrix. Clamped to "
                    "the shared panel.",
        ge=2, le=20000,
        basis={"kind": "claim", "evidence": [
            ("preprocess_aligned: a panel under 2,000 genes takes "
             "vars_feat = vars_node = the shared genes"),
            ("the L2 drivers keep every shared gene "
             "(tools/run_l2_stamapper_xfer.py: 154)")]})] = None,
    per_cell: Annotated[int | None, Param(
        description="Expressed genes kept as 'express' edges per cell, "
                    "sampled without replacement from that cell's positive "
                    "entries. None keeps every non-zero entry, which is "
                    "upstream's ov_adj (the count matrix itself: 1,451,057 "
                    "edges on the tutorial pair); an int bounds the graph "
                    "instead and is a deviation.",
        ge=1, le=1000,
        basis={"kind": "claim", "evidence": [
            ("upstream make_whole_net's ov_adj is the count matrix; every "
             "non-zero is an edge"),
            ("tools/run_l2_stamapper_xfer.py measures 1,451,057 express "
             "edges on the 48,956-cell tutorial graph")]})] = PER_CELL,
    n_epochs: Annotated[int, Param(
        description="Optimizer steps. This is the model's whole budget: one "
                    "step is the whole training set at batch_size=None, else "
                    "one minibatch. The tutorial's pipeline.training takes "
                    "1000 epochs at minibatch 8192; the L2 drivers run "
                    "whole-graph at 100 (transductive) and 500 (the "
                    "cross-platform driver, the budget upstream's own "
                    "measurement used).",
        ge=10, le=5000,
        basis={"kind": "claim", "evidence": [
            ("tools/run_l2_stamapper_xfer.py: 500 whole-graph steps, the "
             "budget of the upstream measurement"),
            ("pipeline.training(n_epochs=1000, batch_size=8192) in the "
             "authors' tutorial")]})] = 100,
    batch_size: Annotated[int | None, Param(
        description="Training rows per optimizer step. None is one "
                    "whole-graph step per epoch; an int is upstream's "
                    "minibatch protocol (pipeline.training's batch_size=8192): "
                    "one permutation of the training rows per epoch, consumed "
                    "batch by batch with a shorter tail batch "
                    "(DataLoader(shuffle=True, drop_last=False)), and both "
                    "loss normalisers taken over each batch. Propagation "
                    "stays whole-graph, which is what upstream's fanout-50 "
                    "sampler computes on this graph: its average degree is "
                    "far below 50.",
        ge=1, le=100000,
        basis={"kind": "claim", "evidence": [
            ("utils/train.py:train_minibatch builds DataLoader(g, {'cell': "
             "train_idx}, MultiLayerNeighborSampler(fanout=50), "
             "batch_size=8192)"),
            ("the measured graph's average degree is ~30 express / ~8 "
             "similar_to per cell, so fanout 50 covers every neighbour")]})] = None,
    patience: Annotated[int | None, Param(
        description="With a scored transfer: stop after this many epochs "
                    "without a new best held-out accuracy (one epoch is "
                    "``steps_per_epoch`` optimizer steps). None runs every "
                    "step. No stop happens before epoch 500, which is "
                    "upstream's own floor (``cur_stable_epoch > 100`` and "
                    "``_cur_epoch > 500``), so a run shorter than 500 epochs "
                    "never stops early. The result always carries the logits "
                    "of the best epoch, which is what "
                    "_decide_checkpoint_backup keeps.",
        ge=1, le=5000)] = None,
    hidden: Annotated[int, Param(
        description="Cell/gene hidden width. The L2 driver's 256; "
                    "PARAMETERS.py's h_dim is 512, so a caller reproducing the "
                    "authors' configuration passes 512.",
        ge=16, le=2048,
        basis={"kind": "claim", "evidence": [
            ("tools/run_l2_stamapper.py: CGGC(..., 256, 12, ...)"),
            "upstream PARAMETERS.py _params_model: h_dim=512"]})] = HIDDEN,
    dropout_hidden: Annotated[float, Param(
        description="Dropout on each layer's activated output during the "
                    "training step (embed layer and both hidden applications, "
                    "as BaseMixConvLayer.apply_out and GeneralRGCLayer._apply "
                    "order it). PARAMETERS.py's dropout=0.2. Scoring ignores "
                    "it: the logits are read in eval mode, as upstream's "
                    "infer_for_nodes does. 0 is the path the float64 reference "
                    "and the earlier PORTING.md numbers were measured with.",
        ge=0.0, le=0.9)] = DROPOUT_HIDDEN,
    dropout_attn: Annotated[float, Param(
        description="Train-mode dropout on the head's softmax'd attention "
                    "coefficients, ahead of the message pass. PARAMETERS.py's "
                    "attn_drop=0.6; 0 is eval.",
        ge=0.0, le=0.9)] = DROPOUT_ATTN,
    max_reference: Annotated[int | None, Param(
        description="Cap on reference cells, sampled stratified by class so "
                    "every class survives. None keeps the whole reference (the "
                    "tutorial's protocol); the product card subsamples to 1000 "
                    "for runtime.",
        ge=2, le=100000)] = None,
    seed: Annotated[int, Param(
        description="Seeds the graph's edge sampling and the model's weight "
                    "draw (module weights at seed, seed+1, seed+2). The L2 "
                    "driver's 1234; the product card and the tutorial use 42.",
        basis={"kind": "claim", "evidence": [
            "tools/run_l2_stamapper.py seeds its RNG and CGGC with 1234",
            "the authors' tutorial uses 42"]})] = 1234,
) -> Any:
    """Transfer a reference's cell-type labels onto a section's spots with a heterogeneous cell-gene graph.

    Use when
        - The user has a labelled scRNA-seq reference and a spatial section
          from the same tissue, and asks what cell type each spot is.
        - The user wants a class vocabulary that comes only from the reference,
          so a type absent from the reference cannot be invented.
        - The user has no reference but a section that already carries labels,
          and wants the port's graph and classifier run on it: that is a
          transductive fit on the labels it trains on, not a held-out score.
    Not for
        - A de novo partition with no reference and no labels: use stagate or
          stacame; this tool needs one of the two label sources.
        - Where each reference cell physically sits: use stalocator, which
          moves cells; this labels spots.
        - Cross-species gene spaces without a 1:1 symbol map: the join is on
          shared names, so unmatched biology is dropped.
        - A section with fewer than 100 spots: the graph's precondition and
          the refusal's floor.
    Writes
        - ``data.obs['celltype_pred']``: the argmax class name per spot.
        - ``data.obsm['STAMAPPER']``: ``(n_spots, n_classes)`` float32 class
          probabilities from the classifier's softmax.
        - ``data.uns['STAMAPPER_classes']``: the class vocabulary the columns
          of ``STAMAPPER`` and the strings in ``celltype_pred`` name.
        - ``data.uns['STAMAPPER_summary']``: the array form's summary.
        - ``data.uns['statools']``: provenance.
        The array form returns the same arrays in a :class:`StamapperResult`.

    With a reference this is the tutorial's transfer task, and the port runs
    it: on T1's pair (30,370-cell scRNA reference, 18,586 MERFISH spots, 154
    shared genes, 12 reference classes) the 2,000-step minibatch-8192 run at
    h_dim 512 scores **accuracy 0.8742-0.8765 / macro F1 0.5757-0.6518** over
    seeds 1234/1/2/3, against the paper's 0.869 / 0.596 and the tracer's
    measured 0.86495 / 0.59467. Without a reference, the transductive driver
    (18,586 spots x 161 genes, 100 whole-graph steps, seed 1234) scores
    **0.7277 / 0.6056** against the section's own ``celltype`` column -- a fit
    on labels the model saw, not a held-out estimate. The remaining
    differences from the authors' pipeline are structural (no ``num>1``
    ensemble, and the best step is chosen by section accuracy unless
    ``cluster_key`` supplies a clustering to choose it by AMI); these are the
    port's own runs, not upstream's. ``dropout_hidden``/``dropout_attn``
    default to PARAMETERS.py's 0.2/0.6, which train_minibatch keeps on while
    it scores, so a default run now matches the authors' mode; the checkpoint
    numbers quoted above were measured with both at 0.

    The label vocabulary is the reference's (or, with no reference, the
    section's own labels). The loss is over the training rows only -- the
    reference's cells with a reference, else the section's labelled spots -- by
    a device row mask; the classifier is ``len(classes)``-way, so a class the
    vocabulary lacks can never be predicted.

    >>> import numpy as np
    >>> rng = np.random.RandomState(0)
    >>> coords = np.array([[i, j] for i in range(10) for j in range(12)],
    ...                   float) * 20.0
    >>> labels = np.array(["A", "B"] * 60)
    >>> x = rng.poisson(2.0, size=(120, 300)).astype(np.float32)
    >>> x[:, :60] += (labels == "A")[:, None] * 3.0
    >>> res = stamapper({"x": x, "coords": coords, "labels": labels},
    ...                 n_epochs=10, per_cell=10)
    >>> res.predicted.shape, res.probabilities.shape, res.classes.tolist()
    ((120,), (120, 2), ['A', 'B'])
    >>> res.provenance["tool"], res.provenance["seed"]
    ('stamapper', 1234)
    """
    t0 = time.perf_counter()

    _validate_scalars(per_cell, n_epochs, hidden, max_reference,
                      batch_size, patience)

    x_t, coords, target, _n_vars, names_t, y_t, clusters = _read_input(
        data, spatial_key, labels_key, cluster_key)
    x_r, y_r, names_r = _read_reference(reference, reference_key)
    x_t_al, x_r_al = _align_genes(x_t, names_t, x_r, names_r)

    rng = np.random.RandomState(int(seed))
    subsampled = False
    if x_r_al is not None and max_reference is not None \
            and x_r_al.shape[0] > int(max_reference):
        x_r_al, y_r = _subsample_reference(x_r_al, y_r, int(max_reference), rng)
        subsampled = True

    feat, x_t_sel, x_r_sel, gene_idx = _feature_matrix(
        x_t_al, x_r_al, n_genes)
    k = int(gene_idx.size)
    n_ref = 0 if x_r_sel is None else int(x_r_sel.shape[0])
    n_target = int(x_t_sel.shape[0])

    y_all, weights, classes, score_mask = _label_setup(
        y_t, y_r, reference is not None, n_target)
    n_class = len(classes)

    feat_t = np.ascontiguousarray(feat[n_ref:])
    feat_r = None if x_r_sel is None else np.ascontiguousarray(feat[:n_ref])
    sim_src, sim_dst, sim_counts = _similar_to_edges(feat_t, feat_r, y_r)
    edges, counts = _assemble_edges(
        x_t_sel, x_r_sel, sim_src, sim_dst, per_cell, k, rng)

    # The rows the loss may touch, and -- for a scored transfer -- the
    # section spots the best step is chosen on. Upstream trains on the
    # reference's cells and scores the section; the same split here.
    if reference is not None:
        train_rows = np.arange(n_ref, dtype=np.int64)
        eval_rows = eval_truth = None
        if score_mask is not None and bool(score_mask.any()):
            local = np.flatnonzero(score_mask)
            eval_rows = local + n_ref
            eval_truth = _encode(y_t[local], classes)
    else:
        train_rows = np.flatnonzero(
            score_mask if score_mask is not None
            else np.ones(n_target, bool))
        eval_rows = eval_truth = None
    # The AMI selector scores every section spot, whatever its label; the rows
    # are the section's block of the feature matrix, which starts after the
    # reference's.
    ami_rows = ami_truth = None
    if clusters is not None:
        ami_rows = np.arange(n_target, dtype=np.int64) + n_ref
        ami_truth = clusters
    logits, first_loss, last_loss, device, train_info = _train(
        feat, edges, y_all, weights, n_class, int(hidden), int(n_epochs),
        int(seed), batch_size=batch_size, patience=patience,
        train_rows=train_rows, eval_rows=eval_rows, eval_truth=eval_truth,
        ami_rows=ami_rows, ami_truth=ami_truth,
        dropout_hidden=dropout_hidden, dropout_attn=dropout_attn)

    _target_logits, probabilities, predicted_idx = _predict(logits, n_ref)
    predicted = _predict_names(predicted_idx, classes)
    score = _score(y_t, predicted_idx, classes, score_mask,
                   reference is not None)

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
    best_rule = (
        f"AMI against the section's own clustering (cluster_key), from epoch "
        f"{AMI_FLOOR_EPOCH} on, as train_minibatch"
        if clusters is not None else
        "held-out section accuracy; the last step when the section has no "
        "labels (upstream: AMI against a section clustering)")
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
    provenance = {
        "tool": "stamapper",
        "version": _package_version(),
        "seed": int(seed),
        "params": {
            "spatial_key": spatial_key,
            "reference": reference is not None,
            "reference_key": reference_key,
            "labels_key": labels_key,
            "cluster_key": cluster_key,
            "dropout_hidden": float(dropout_hidden),
            "dropout_attn": float(dropout_attn),
            "n_genes": None if n_genes is None else int(n_genes),
            "selected_genes": k,
            "per_cell": None if per_cell is None else int(per_cell),
            "n_epochs": int(n_epochs),
            "hidden": int(hidden),
            "max_reference": None if max_reference is None else int(max_reference),
            "seed": int(seed),
            "n_reference": int(n_ref),
            "n_target": int(n_target),
            "classes": [str(c) for c in classes],
        },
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
    classes_rule = ("read from the reference's labels" if reference is not None
                    else "read from the section's own labels")
    inferred = ("logits", "probabilities", "predicted")
    if score is not None:
        inferred += ("score",)
    record_params = _params_record(
        spatial_key, reference_key, labels_key, n_genes, per_cell,
        n_epochs, batch_size, patience, first_loss, last_loss, train_info,
        hidden, max_reference, seed,
        n_ref, n_target, k, classes, counts, sim_counts, classes_rule,
        cluster_key, best_rule)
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

    if target is None:  # the array form
        return StamapperResult(
            predicted=predicted, classes=np.asarray(classes, str),
            probabilities=probabilities, summary=summary,
            provenance=provenance)
    _write(target, predicted, classes, probabilities, summary, provenance)
    return target


# ---------------------------------------------------------------- scalars
def _validate_scalars(per_cell, n_epochs, hidden, max_reference,
                      batch_size=None, patience=None):
    """Refuse a setting no device work can rescue, before building one.

    The signature's ranges catch a normal call; this catches a direct one and
    names the value. ``invalid_experiment`` is the closest existing code: the
    configuration cannot run, and the retry is the tool's default.
    """
    if int(n_epochs) < 1:
        raise ToolError(
            "invalid_experiment",
            f"n_epochs={n_epochs!r}; the floor is 1",
            fix="pass n_epochs=100, the L2 driver's value",
            retry_with={"n_epochs": 100},
        )
    if int(hidden) < 2:
        raise ToolError(
            "invalid_experiment",
            f"hidden={hidden!r}; the floor is 2",
            fix=f"pass hidden={HIDDEN}, the L2 driver's value",
            retry_with={"hidden": HIDDEN},
        )
    if per_cell is not None and int(per_cell) < 1:
        raise ToolError(
            "invalid_experiment",
            f"per_cell={per_cell!r}; an edge budget needs at least one gene "
            "per cell",
            fix="pass per_cell=None to keep every non-zero entry, which is "
                "upstream's graph",
            retry_with={"per_cell": None},
        )
    if max_reference is not None and int(max_reference) < 2:
        raise ToolError(
            "invalid_experiment",
            f"max_reference={max_reference!r}; a reference needs at least two "
            "cells",
            fix="leave max_reference=None to keep every reference cell",
            retry_with={"max_reference": None},
        )
    if batch_size is not None and int(batch_size) < 1:
        raise ToolError(
            "invalid_experiment",
            f"batch_size={batch_size!r}; a minibatch needs at least one cell",
            fix="pass batch_size=8192, upstream's DataLoader batch, or leave "
                "it out for whole-graph steps",
            retry_with={"batch_size": 8192},
        )
    if patience is not None and int(patience) < 1:
        raise ToolError(
            "invalid_experiment",
            f"patience={patience!r}; a stop window is at least one step",
            fix="pass patience=None to run every step",
            retry_with={"patience": None},
        )


# ---------------------------------------------------------------- input
def _read_input(data, spatial_key, labels_key, cluster_key=None):
    """``(x, coords, object_or_None, n_vars, gene_names, labels, clusters)``.

    Duck typing rather than an anndata import, as in stagate. The section's
    labels are optional: without a reference they are the training signal, and
    with one they only score the transfer. ``clusters`` -- an existing
    clustering of the section -- is what upstream's ``key_clust`` selects the
    best epoch against; it is never supervision.
    """
    if all(hasattr(data, a) for a in ("obs", "obsm", "layers")):
        if spatial_key not in data.obsm:
            available = sorted(k for k in data.obsm
                               if np.asarray(data.obsm[k]).ndim == 2)
            raise ToolError(
                "missing_spatial",
                f"obsm has no {spatial_key!r} entry; found {available or 'none'}",
                fix="store the spot coordinates in obsm['spatial'], or pass "
                    "spatial_key with the key that holds them",
                retry_with={"spatial_key": available[0]} if available else None,
            )
        coords = np.asarray(data.obsm[spatial_key])
        x = _prep.dense(data.X)
        n_vars = int(getattr(data, "n_vars", 0))  # 0: take the matrix's width
        var_names = getattr(data, "var_names", None)
        gene_names = None if var_names is None else np.asarray(var_names, str)
        labels = _target_labels_object(data, labels_key)
        clusters = None
        if cluster_key is not None:
            if cluster_key not in data.obs:
                raise ToolError(
                    "missing_labels_key",
                    f"obs has no {cluster_key!r}; it has {sorted(data.obs)}",
                    fix="pass cluster_key= with the column holding the "
                        "clustering, or leave it out and the best epoch is "
                        "chosen by held-out accuracy",
                )
            clusters = _as_labels(data.obs[cluster_key])
        target = data
    else:
        if not isinstance(data, dict):
            raise ToolError(
                "invalid_data_type",
                f"expected an AnnData-like object or a dict, got "
                f"{type(data).__name__}",
                fix="pass {'x': counts, 'coords': coordinates}, or an object "
                    "with obs/obsm/layers",
            )
        x = data.get("x")
        coords = data.get("coords", data.get(spatial_key))
        if x is None:
            raise ToolError(
                "invalid_data_type",
                "the array form needs data['x'] (n x G counts)",
                fix="pass the expression matrix under 'x'",
            )
        if coords is None:
            raise ToolError(
                "missing_spatial",
                "the array form needs data['coords'] (n x 2 coordinates)",
                fix="pass the spot coordinates under 'coords'",
            )
        x = _prep.dense(x)
        coords = np.asarray(coords)
        n_vars = 0
        names = data.get("genes")
        gene_names = None if names is None else np.asarray(names, str)
        labels = _target_labels_dict(data, labels_key)
        clusters = None if cluster_key is None else data.get(cluster_key)
        if cluster_key is not None and clusters is None:
            raise ToolError(
                "missing_labels_key",
                f"the dict has no {cluster_key!r}; it has {sorted(data)}",
                fix="pass cluster_key= with the key holding the clustering, or "
                    "leave it out and the best epoch is chosen by held-out "
                    "accuracy",
            )
        target = None

    x = np.asarray(x, np.float32)
    coords = np.asarray(coords, np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ToolError(
            "too_few_spots", f"expression matrix has shape {x.shape}",
            fix="pass an (n_spots, n_genes) matrix with at least 100 spots",
        )
    if coords.ndim != 2 or coords.shape[0] != x.shape[0] or coords.shape[1] < 2:
        raise ToolError(
            "missing_spatial",
            f"coordinates have shape {coords.shape} for {x.shape[0]} spots; "
            "expected (n_spots, 2)",
            fix="pass one x/y row per spot",
        )
    if coords.shape[1] > 2:
        raise ToolError(
            "invalid_data_type",
            f"the coordinates are {coords.shape[1]}-D; this graph is 2-D only",
            fix="pass the two axes obsm['spatial'][:, :2]; a stacked-section "
                "id or a depth is not a graph coordinate here",
        )
    if not np.isfinite(coords).all():
        raise ToolError(
            "missing_spatial", "coordinates contain NaN or inf",
            fix="drop or impute the missing coordinates before calling",
        )
    if x.shape[0] < 100:
        raise ToolError(
            "too_few_spots",
            f"{x.shape[0]} spots; the tool's precondition is 100",
            fix="pass a section with at least 100 spots (a pilot budget is "
                "n_epochs=10, not fewer spots)",
        )
    if x.shape[1] < 2:
        raise ToolError(
            "too_few_hvgs",
            f"the expression matrix has {x.shape[1]} gene(s); the graph "
            "needs at least two",
            fix="pass a matrix with at least two genes",
        )
    if not np.isfinite(x).all():
        raise ToolError(
            "invalid_data_type", "the expression matrix contains NaN or inf",
            fix="drop or impute non-finite counts before calling",
        )
    if x.min() < 0:
        raise ToolError(
            "invalid_data_type", "the expression matrix has negative values",
            fix="pass raw or log-normalised non-negative values",
        )
    if float(x.max()) <= 0:
        raise ToolError(
            "invalid_data_type",
            "the expression matrix has no positive entry; every spot would "
            "have no 'express' edge",
            fix="pass raw counts, not an empty or all-zero matrix",
        )
    if gene_names is not None and gene_names.size != x.shape[1]:
        raise ToolError(
            "invalid_data_type",
            f"gene names has {gene_names.size} entries for {x.shape[1]} columns",
            fix="pass one gene name per column, or leave the names out",
        )
    if labels is not None:
        labels = np.asarray(getattr(labels, "values", labels)).astype(str)
        if labels.ndim != 1 or labels.shape[0] != x.shape[0]:
            raise ToolError(
                "invalid_data_type",
                f"labels have shape {labels.shape} for {x.shape[0]} spots; "
                "expected (n_spots,)",
                fix="pass one label per spot, or leave labels_key out",
            )
    if clusters is not None:
        clusters = np.asarray(getattr(clusters, "values", clusters)).astype(str)
        if clusters.ndim != 1 or clusters.shape[0] != x.shape[0]:
            raise ToolError(
                "invalid_data_type",
                f"the clustering has shape {clusters.shape} for {x.shape[0]} "
                "spots; expected (n_spots,)",
                fix="pass one cluster id per spot, or leave cluster_key out",
            )
    return (x, coords, target, n_vars or int(x.shape[1]), gene_names, labels,
            clusters)


def _target_labels_object(obj, labels_key):
    """The section's label column, named explicitly or found by convention."""
    key = labels_key
    if key is None and "celltype" in obj.obs:
        key = "celltype"  # the L2 driver's column
    if key is None:
        return None
    if key not in obj.obs:
        raise ToolError(
            "missing_labels_key",
            f"obs has no {key!r}; it has {sorted(obj.obs)}",
            fix="pass labels_key= with the column holding the labels, or leave "
                "it out when a reference supplies the labels",
        )
    return _as_labels(obj.obs[key])


def _target_labels_dict(data, labels_key):
    """The section's labels from a dict: the named key, else labels/truth."""
    if labels_key is not None and labels_key in data:
        return data[labels_key]
    if labels_key is not None:
        raise ToolError(
            "missing_labels_key",
            f"the dict has no {labels_key!r}; it has {sorted(data)}",
            fix="pass labels_key= with the key holding the labels, or leave it "
                "out when a reference supplies the labels",
        )
    for key in ("labels", "truth"):
        if key in data:
            return data[key]
    return None


def _read_reference(reference, reference_key):
    """``(x, labels, gene_names)`` for an optional reference, or three Nones.

    Rows whose label is a blank sentinel (``''``, ``'nan'``, ...) are dropped
    before training, as the product card says; a reference left with fewer than
    two labelled cells is refused.
    """
    if reference is None:
        return None, None, None
    if all(hasattr(reference, a) for a in ("obs", "obsm", "layers")):
        x = _prep.dense(reference.X)
        var_names = getattr(reference, "var_names", None)
        names = None if var_names is None else np.asarray(var_names, str)
        if reference_key not in reference.obs:
            raise ToolError(
                "missing_labels_key",
                f"the reference has no obs[{reference_key!r}]; it has "
                f"{sorted(reference.obs)}",
                fix="pass reference_key= with the cell-type column",
            )
        labels = _as_labels(reference.obs[reference_key])
    elif isinstance(reference, dict):
        x = reference.get("x")
        if x is None:
            raise ToolError(
                "invalid_data_type",
                "the reference dict needs 'x' (n_cells x G counts)",
                fix="pass the reference matrix under 'x'",
            )
        x = _prep.dense(x)
        names = reference.get("genes")
        names = None if names is None else np.asarray(names, str)
        labels = reference.get(reference_key,
                               reference.get("labels",
                                             reference.get("truth")))
        if labels is None:
            raise ToolError(
                "missing_labels_key",
                "the reference dict has no label array",
                fix="pass 'labels' (or the key named by reference_key)",
            )
        labels = _as_labels(labels)
    else:
        raise ToolError(
            "invalid_data_type",
            f"reference must be an AnnData-like object or a dict, got "
            f"{type(reference).__name__}",
            fix="pass the reference object, or {'x': counts, 'labels': ...}",
        )
    x = np.asarray(x, np.float32)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ToolError(
            "too_few_spots",
            f"the reference matrix has shape {x.shape}; at least two cells "
            "are needed",
            fix="pass an (n_cells, n_genes) counts matrix",
        )
    if x.shape[1] < 2:
        raise ToolError(
            "too_few_hvgs",
            f"the reference has {x.shape[1]} gene(s); the graph needs two",
            fix="pass a reference matrix with at least two genes",
        )
    if not np.isfinite(x).all():
        raise ToolError(
            "invalid_data_type", "the reference matrix contains NaN or inf",
            fix="drop or impute non-finite counts before calling",
        )
    if x.min() < 0:
        raise ToolError(
            "invalid_data_type", "the reference matrix has negative values",
            fix="pass raw or log-normalised non-negative values",
        )
    if names is not None and names.size != x.shape[1]:
        raise ToolError(
            "invalid_data_type",
            f"reference gene names has {names.size} entries for "
            f"{x.shape[1]} columns",
            fix="pass one gene name per column, or leave the names out",
        )
    if labels.shape[0] != x.shape[0]:
        raise ToolError(
            "invalid_data_type",
            f"the reference has {labels.shape[0]} labels for {x.shape[0]} "
            "cells",
            fix="pass one label per reference cell",
        )
    keep = _valid_label_mask(labels)
    if int(keep.sum()) < 2:
        raise ToolError(
            "too_few_spots",
            f"the reference has {int(keep.sum())} labelled cell(s); the floor "
            "is 2",
            fix="pass a reference whose label column names its cell types",
        )
    return x[keep], labels[keep], names


def _as_labels(column):
    """One string per row, from a pandas Series or a plain array."""
    return np.asarray(getattr(column, "values", column)).astype(str)


def _valid_label_mask(labels):
    """Rows whose label is a class, not a blank/NA sentinel."""
    return ~np.isin(np.asarray(labels).astype(str), _BLANK_LABELS)


# ---------------------------------------------------------------- genes
def _align_genes(x_t, names_t, x_r, names_r):
    """``(x_t, x_r_or_None)`` on a shared, sorted gene panel.

    With names on both sides the join is by name (upstream's
    ``align_adata_vars``); without names on either side the columns are taken
    as already aligned and the widths must agree. One side with names and the
    other without is refused: there is nothing to join on, and taking positions
    would silently pair different genes.
    """
    if x_r is None:
        return x_t, None
    if names_t is not None and names_r is not None:
        shared = np.intersect1d(names_t, names_r)   # sorted
        if shared.size < MIN_SHARED_GENES:
            raise ToolError(
                "too_few_shared_genes",
                f"the reference and the section share {shared.size} gene "
                f"name(s); the floor is {MIN_SHARED_GENES}",
                fix="check that both inputs use the same gene symbols; a "
                    "cross-species pair needs an ortholog table and a "
                    "different tool",
            )
        it = _positions(names_t, shared)
        ir = _positions(names_r, shared)
        return (np.ascontiguousarray(x_t[:, it]),
                np.ascontiguousarray(x_r[:, ir]))
    if names_t is None and names_r is None:
        if x_t.shape[1] != x_r.shape[1]:
            raise ToolError(
                "incompatible_experiment",
                f"the section has {x_t.shape[1]} genes and the reference "
                f"{x_r.shape[1]}, and neither carries gene names to join on",
                fix="pass 'genes' (or var_names) on both sides, or align the "
                    "matrices to a shared gene list first",
            )
        return x_t, x_r
    raise ToolError(
        "incompatible_experiment",
        "one side carries gene names and the other does not; there is no "
        "column correspondence to trust",
        fix="pass gene names on both sides, or on neither if the columns are "
            "already aligned",
    )


def _positions(names, wanted):
    """Column index of each name in ``wanted``, in ``wanted``'s order."""
    where = {n: i for i, n in enumerate(names)}
    missing = [n for n in wanted if n not in where]
    if missing:
        raise ToolError(
            "incompatible_experiment",
            f"{len(missing)} shared gene name(s) are not in the panel, e.g. "
            f"{missing[:3]}",
            fix="pass an object whose var_names match its X columns",
        )
    return np.array([where[n] for n in wanted], np.int64)


def _subsample_reference(x, labels, cap, rng):
    """A stratified reference subsample that keeps every class represented.

    ``cap`` below the class count cannot keep one cell per class; that is
    refused rather than silently dropping a class the caller may be asking
    about.
    """
    classes, counts = np.unique(labels, return_counts=True)
    if classes.size > cap:
        raise ToolError(
            "invalid_experiment",
            f"max_reference={cap} is smaller than the {classes.size} "
            "reference classes",
            fix="raise max_reference to at least the class count, or leave it "
                "None",
            retry_with={"max_reference": classes.size},
        )
    quota = {c: max(1, round(cap * n / labels.size))
             for c, n in zip(classes, counts)}
    while sum(quota.values()) > cap:
        big = max((c for c in quota if quota[c] > 1), key=lambda c: quota[c])
        quota[big] -= 1
    picked = []
    for c in classes:
        pool = np.flatnonzero(labels == c)
        picked.append(rng.choice(pool, size=min(quota[c], pool.size),
                                 replace=False))
    idx = np.sort(np.concatenate(picked))
    return np.ascontiguousarray(x[idx]), labels[idx]


def _feature_matrix(x_t, x_r, n_genes):
    """``(features, raw_t, raw_r, gene_index)``: the model's inputs.

    The order is the ``seurat`` contract ``stagate._prepare`` documents:
    normalise the **full** panel and then slice the selected columns. Slicing
    first divides by the subset's library total and is a different matrix.
    Each block is then z-scored per gene, which is the driver's
    ``(x - mean) / max(std, 1e-6)`` and upstream's per-dataset scaling; with no
    reference there is one block, so the driver's matrix is reproduced exactly.
    """
    x_t = np.asarray(x_t, np.float32)
    x_r = None if x_r is None else np.asarray(x_r, np.float32)
    if n_genes is None:
        idx = np.arange(x_t.shape[1], dtype=np.intp)
    else:
        stacked = x_t if x_r is None else np.vstack([x_t, x_r])
        idx = _prep.select_hvg(stacked, int(n_genes), "seurat")
    if idx.size < 2:
        raise ToolError(
            "too_few_hvgs", f"only {idx.size} gene(s) were selected",
            fix="raise n_genes or pass matrices with more genes",
        )
    raw_t = np.ascontiguousarray(x_t[:, idx])
    # A fancy-indexed slice is F-contiguous, and a float32 reduction over axis
    # 0 then sums in a different order: the driver's mean/std are C-contiguous
    # sums and reproduce only when the matrix is laid out the same way.
    feat_t = _standardise(np.ascontiguousarray(_normalise(x_t)[:, idx]))
    if x_r is None:
        return feat_t, raw_t, None, idx
    raw_r = np.ascontiguousarray(x_r[:, idx])
    feat_r = _standardise(np.ascontiguousarray(_normalise(x_r)[:, idx]))
    return (np.ascontiguousarray(np.concatenate([feat_r, feat_t], axis=0)),
            raw_t, raw_r, idx)


def _normalise(block):
    """``normalize_default(target_sum=None)``: log1p after scaling each cell to
    the block's median library size.

    That is what the tutorial's ``pipeline.preprocess`` calls, and scanpy's
    ``normalize_total(target_sum=None)`` reads the median of the per-cell
    totals of the whole block -- before this function's caller slices to the
    shared panel. The port scaled to 1e4 for a while; the ablation that
    measured the cost (0.8316 vs 0.8746 accuracy, 0.5839 vs 0.6058 macro F1 at
    2,000 steps, seed 1234) ran under the earlier sentinel-class protocol and
    has not been re-run after the row-mask and epoch-traversal fixes, so its
    gap is not a current number. The median is still upstream's rule.
    """
    total = np.asarray(block, np.float64).sum(axis=1)
    return _prep.normalise(block, target_sum=float(np.median(total)))


def _standardise(m):
    """Per-gene z-score in float32, with the driver's 1e-6 floor.

    The array is made C-contiguous first: the mean and std of a float32 matrix
    depend on the reduction order, and an F-contiguous slice sums in a
    different one.
    """
    m = np.ascontiguousarray(m, np.float32)
    out = (m - m.mean(axis=0)) / np.maximum(m.std(axis=0), np.float32(1e-6))
    return np.ascontiguousarray(out, np.float32)


# ---------------------------------------------------------------- graph
def _principal_components(block, n_comps):
    """``n_comps`` principal-component scores of one dataset's expression.

    An exact SVD of the column-centred matrix, so the scores are sklearn's
    ``PCA(svd_solver='full')`` up to a column sign.  The sign does not
    survive: the only thing read from these scores is a neighbour order.
    numpy only -- no scanpy on this path, and 154 columns make the thin SVD
    of a 30k-row block cheap.
    """
    m = np.asarray(block, np.float64)
    m = m - m.mean(axis=0, keepdims=True)
    u, s, _vt = np.linalg.svd(m, full_matrices=False)
    n = int(min(int(n_comps), s.size - 1))  # the centred matrix has rank <= G-1
    return np.ascontiguousarray(u[:, :n] * s[:n], np.float64)


def _knn_pattern(unit, k):
    """The directed ``k``-NN pattern of one block, with the self entry gone.

    ``_mnn.kneighbors`` is the same sklearn search STAligner's MNN pairing
    runs, and it answers with the query point itself among the neighbours when
    ``src is dst``.  That entry is dropped, as scanpy's ``neighbors`` drops it:
    the tutorial's ``connectivities`` carry no diagonal.
    """
    n = int(unit.shape[0])
    if n < 2:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    k = int(min(int(k), n - 1))
    idx = np.asarray(_mnn.kneighbors(unit, unit, k + 1), np.int64)
    rows = np.repeat(np.arange(n, dtype=np.int64), k + 1)
    cols = idx.ravel()
    pos = np.tile(np.arange(k + 1), n)       # the search's own ranking
    keep = cols != rows
    rows, cols, pos = rows[keep], cols[keep], pos[keep]
    order = np.lexsort((pos, rows))
    rows, cols = rows[order], cols[order]
    rank = np.arange(rows.size) - np.searchsorted(rows, rows, "left")
    keep = rank < k
    return rows[keep], cols[keep]


def _symmetrise(rows, cols, n):
    """Both directions of every kNN edge, deduped: the ``connectivities`` pattern.

    Upstream's ``get_scnet`` returns UMAP's fuzzy simplicial set of the
    directed kNN graph (``set_op_mix_ratio=1``), which is the fuzzy union of
    that graph with its transpose.  Every weight it produces is positive, so
    its non-zero pattern is exactly this union.  The weights themselves are
    dropped downstream anyway -- ``scipy_edge_dict_for_dgl`` keeps ``(row,
    col)`` only, and ``GraphConvLayer`` aggregates with ``1/in-degree``.
    """
    r = np.concatenate([rows, cols])
    c = np.concatenate([cols, rows])
    key = np.unique(r * np.int64(n) + c)
    return key // np.int64(n), key % np.int64(n)


def _similar_to_edges(feat_t, feat_r, y_r):
    """``(src, dst, per-block counts)`` for ``similar_to``, upstream's scnets.

    ``AlignedDataPair.set_oo_adj`` block-diagonals the two datasets' own
    networks: no reference cell is joined to a spot, and each dataset's edges
    are its expression 5-NN on 30 PCs (``preprocess_aligned`` ->
    ``quick_preprocess(n_pcs=30, nneigh=5)`` -> ``get_scnet``).  The
    reference's network is then filtered to same-label edges
    (``filter_celltype_KNN``, pipeline.py:1089), so a reference cell only
    smooths with its own type.  The section's network is never filtered: its
    label column is what the transfer is scored against.

    Cell order is the graph's -- reference cells first, then the spots.
    """
    src, dst, counts = [], [], {}
    offset = 0
    blocks = (("reference", feat_r, y_r), ("section", feat_t, None))
    for name, block, labels in blocks:
        if block is None:
            continue
        pcs = _principal_components(block, SIM_PCS)
        unit = pcs / np.maximum(np.linalg.norm(pcs, axis=1, keepdims=True),
                                1e-12)
        r, c = _knn_pattern(unit, SIM_NEIGHBORS)
        r, c = _symmetrise(r, c, int(block.shape[0]))
        if labels is not None:
            lab = np.asarray(labels).astype(str)
            same = lab[r] == lab[c]
            r, c = r[same], c[same]
        counts[name] = int(r.size)
        src.append(r + offset)
        dst.append(c + offset)
        offset += int(block.shape[0])
    if not src:
        raise ToolError(
            "empty_graph",
            "neither the reference nor the section produced a 'similar_to' "
            "edge",
            fix="pass a section (or reference) with positive expression in "
                "more than two rows",
        )
    return np.concatenate(src), np.concatenate(dst), counts


def _assemble_edges(x_t, x_r, sim_src, sim_dst, per_cell, n_gene, rng):
    """``(edges, counts)``: the five relations, each with its edge count.

    Cell order is reference cells first, then the section's spots -- upstream's
    ``AlignedDataPair`` layout, and the order ``_similar_to_edges`` already
    used.  ``per_cell`` None keeps every non-zero entry as an ``express``
    edge, which is upstream's ``ov_adj`` (the count matrix itself); an int
    samples that many per cell and bounds the graph instead.
    """
    blocks = [x_t] if x_r is None else [x_r, x_t]
    c, g = [], []
    offset = 0
    for block in blocks:
        for i in range(block.shape[0]):
            nz = np.flatnonzero(block[i] > 0)
            if per_cell is not None and nz.size > int(per_cell):
                nz = rng.choice(nz, int(per_cell), replace=False)
            c.append(np.full(nz.size, offset + i, np.int64))
            g.append(nz.astype(np.int64))
        offset += block.shape[0]
    c = (np.concatenate(c) if c else np.zeros(0, np.int64))
    g = (np.concatenate(g) if g else np.zeros(0, np.int64))
    if c.size == 0:
        raise ToolError(
            "invalid_data_type",
            "no cell expresses any gene; the 'express' relation would have no "
            "edge",
            fix="pass raw counts with positive entries",
        )
    n_cell = int(offset)
    src_c = np.asarray(sim_src, np.int64)
    dst_c = np.asarray(sim_dst, np.int64)
    loop_c = np.arange(n_cell, dtype=np.int64)
    loop_g = np.arange(int(n_gene), dtype=np.int64)
    edges = {
        "express": ("cell", "gene", c, g),
        "self_loop_cell": ("cell", "cell", loop_c, loop_c),
        "expressed_by": ("gene", "cell", g, c),
        "similar_to": ("cell", "cell", src_c, dst_c),
        "self_loop_gene": ("gene", "gene", loop_g, loop_g),
    }
    counts = {
        "express": int(c.size),
        "expressed_by": int(g.size),
        "similar_to": int(src_c.size),
        "self_loop_cell": int(loop_c.size),
        "self_loop_gene": int(loop_g.size),
    }
    return edges, counts


# ---------------------------------------------------------------- labels
def _label_setup(y_t, y_r, has_reference, n_target):
    """``(y_all, weights, classes, score_mask)``.

    The classes are the reference's labels when there is a reference, else the
    section's own labelled spots (sorted, as the driver's ``np.unique``). Every
    row carries a class index and the classifier is ``len(classes)``-way. A row
    the loss must not touch -- the section's spots with a reference, a blank
    section label without one -- gets the dummy index 0, which the row mask
    excludes, so it neither trains nor is scored. ``score_mask`` marks the
    section rows whose label can be scored.
    """
    y_t = None if y_t is None else np.asarray(y_t).astype(str)
    y_r = None if y_r is None else np.asarray(y_r).astype(str)
    if has_reference:
        classes = np.unique(y_r)
        y_ref = _encode(y_r, classes)
        # the section rows are excluded by the mask; index 0 is a real class,
        # so the loss's integer target stays inside the C-way softmax
        y_sec = np.zeros(int(n_target), np.int64)
        y_all = np.concatenate([y_ref, y_sec]).astype(np.uint32)
        weights = _class_weights(y_ref, len(classes))
        if y_t is None:
            return y_all, weights, classes, None
        valid = _valid_label_mask(y_t) & np.isin(y_t, classes)
        return y_all, weights, classes, valid
    if y_t is None:
        raise ToolError(
            "missing_reference",
            "no reference was given and the section carries no labels",
            fix="pass reference= with a labelled scRNA reference, or "
                "labels_key= with the section's own label column",
        )
    valid = _valid_label_mask(y_t)
    if int(valid.sum()) < 2:
        raise ToolError(
            "missing_reference",
            f"{int(valid.sum())} labelled spot(s) and no reference; nothing "
            "to train on",
            fix="pass reference= with a labelled scRNA reference, or a "
                "section whose label column names at least two spots",
        )
    classes = np.unique(y_t[valid])
    encoded = _encode(y_t[valid], classes)
    if int(valid.sum()) == y_t.size:
        weights = _class_weights(encoded, classes.size)
        return encoded.astype(np.uint32), weights, classes, valid
    y_all = np.zeros(y_t.size, np.int64)   # dummy index 0 for unlabelled rows
    y_all[valid] = encoded
    weights = _class_weights(encoded, classes.size)
    return y_all.astype(np.uint32), weights, classes, valid


def _encode(labels, classes):
    """Class indices for ``labels``, all of which must be in ``classes``."""
    where = {c: i for i, c in enumerate(classes)}
    return np.array([where[v] for v in labels], np.int64)


def _class_weights(encoded, n_real):
    """The L2 driver's ``1/sqrt(count)`` weights, normalised over real classes."""
    counts = np.bincount(np.asarray(encoded, np.int64),
                         minlength=int(n_real)).astype(np.float64)
    w = 1.0 / np.sqrt(np.maximum(counts, 1.0))
    w = (w / w.sum()).astype(np.float32)
    return w


# ---------------------------------------------------------------- model
def _epoch_batches(rows, batch, seed):
    """Yield each step's training rows: upstream's epoch traversal.

    ``DataLoader(g, {'cell': train_idx}, sampler, batch_size=..., shuffle=True,
    drop_last=False)`` walks every training row once per epoch, in a fresh
    order, and keeps the shorter tail rather than dropping it. ``batch=None``
    is a whole-graph step, which is an epoch on its own. A generator so the
    schedule can be checked without a device (``test_stamapper_host``), which
    is the one part of ``_train`` that was wrong before the review.
    """
    rng = np.random.RandomState(int(seed))
    per_epoch = 1 if batch is None else -(-int(rows.size) // int(batch))
    while True:
        perm = rng.permutation(rows)
        for pos in range(per_epoch):
            if batch is None:
                yield rows
            else:
                start = pos * int(batch)
                yield perm[start:min(start + int(batch), int(rows.size))]


def _train(feat, edges, y_all, weights, n_class, hidden, n_epochs, seed,
           *, train_rows, batch_size=None, patience=None, eval_rows=None,
           eval_truth=None, ami_rows=None, ami_truth=None,
           dropout_hidden=0.0, dropout_attn=0.0):
    """Train and return ``(logits, first_loss, last_loss, device, info)``.

    The loss is over ``train_rows`` and only ``train_rows``: a device row mask,
    so a row outside it contributes neither loss nor gradient. ``batch_size``
    is upstream's epoch traversal -- ``DataLoader(g, {'cell': train_idx},
    sampler, batch_size=..., shuffle=True, drop_last=False)``: one permutation
    of the training rows per epoch, consumed batch by batch with a shorter tail
    batch and a fresh permutation when the epoch turns over. A ``batch_size``
    of ``None`` is one whole-graph step per epoch, ``set_rows`` narrowed to the
    training rows; the primitive's own ``set_rows(None)`` ("the whole graph")
    is never used here. Propagation still runs over the whole graph, which is
    what that sampler's fanout-50 subgraph computes here: the average degree is
    far below 50, so every batch cell sees all of its neighbours either way.

    ``n_epochs`` counts optimizer steps. The epoch index --
    ``ceil(step / steps_per_epoch)`` -- drives the best-epoch readout and
    ``patience``: upstream's ``_decide_checkpoint_backup`` keeps the best
    epoch's logits, and the early-stop guard is checked on an epoch boundary,
    so a stop lands on a real epoch.

    Which step is "best" is one of three rules, and ``info['selector']`` names
    the one that ran: AMI against ``ami_truth`` from epoch ``AMI_FLOOR_EPOCH``
    on (``train_minibatch``), held-out accuracy on ``eval_rows`` when section
    labels exist, else the last step.

    The kernel import is here, not at module level: importing the entry point
    must not load wgpu (``tests/quick/test_import_invariant.py``). One
    ``RandomState(seed)``-family seeds the module weights (seed, seed+1,
    seed+2); the epoch permutations use their own ``RandomState(seed)``.
    """
    from statools.kernels.core import Device
    from statools.kernels.stamapper import CGGC

    dev = Device()
    n_cell = int(feat.shape[0])
    n_gene = int(feat.shape[1])
    model = CGGC(dev, n_cell, n_gene, n_gene, int(hidden), HEADS,
                 int(n_class), edges, seed=int(seed), eps=LABEL_SMOOTHING,
                 slope=SLOPE, lr=LR, wd=WEIGHT_DECAY,
                 dropout_hidden=float(dropout_hidden),
                 dropout_attn=float(dropout_attn))
    model.set_inputs(feat, y_all, weights)
    rows = np.asarray(train_rows, np.int64)
    if rows.size == 0:
        raise ToolError(
            "missing_reference",
            "no training row is labelled; the loss has nothing to train on",
            fix="pass a reference with labels, or a section whose label "
                "column names at least two spots")
    batch = None if batch_size is None else min(int(batch_size), int(rows.size))
    # one epoch is one pass over the training rows: the whole graph for a
    # whole-graph step, else ceil(rows/batch) batches with a shorter tail
    per_epoch = 1 if batch is None else -(-int(rows.size) // batch)
    batches = _epoch_batches(rows, batch, seed)
    scoring = eval_rows is not None and eval_truth is not None
    if scoring:
        eval_rows = np.asarray(eval_rows, np.int64)
        eval_truth = np.asarray(eval_truth).astype(np.int64)
    by_ami = ami_rows is not None and ami_truth is not None
    if by_ami:
        ami_rows = np.asarray(ami_rows, np.int64)
        ami_truth = np.asarray(ami_truth)
    best = None
    best_step = best_epoch = None
    best_acc = best_ami = None
    stopped_early = False
    first = last = None
    step = 0

    def scored_logits():
        """The logits an inference pass reads: eval mode, no dropout.

        Upstream's ``train_minibatch`` scores the section through
        ``infer_for_nodes``, which calls ``model.train(False)``. The training
        forward's logits carry dropout masks and are used for the loss only.
        """
        model.set_eval(True)
        try:
            model.forward()
            return np.asarray(model.logits(), np.float32).copy()
        finally:
            model.set_eval(False)

    for step in range(1, int(n_epochs) + 1):
        batch_rows = next(batches)
        model.set_rows(batch_rows)
        model.run()
        if step == 1 or step == int(n_epochs):
            last = float(model.loss())
            if first is None:
                first = last
        epoch = (step - 1) // per_epoch + 1
        # upstream's guard (``cur_stable_epoch > 100`` and
        # ``_cur_epoch > 500``) is checked once per epoch: stop only on an
        # epoch boundary, so the last step is a whole epoch's work
        boundary = (step % per_epoch == 0) or step == int(n_epochs)
        if scoring or by_ami:
            here = scored_logits()
            acc = (float((here[eval_rows].argmax(1) == eval_truth).mean())
                   if scoring else None)
            if by_ami:
                # train_minibatch keeps the best-AMI checkpoint from epoch
                # ``n_pass - 1`` (= 100) on and never checks train accuracy
                if boundary and epoch >= AMI_FLOOR_EPOCH:
                    ami = _ami(ami_truth, here[ami_rows].argmax(1))
                    if best is None or ami > best_ami:
                        best, best_ami, best_acc = here, ami, acc
                        best_step, best_epoch = step, epoch
            elif best is None or acc > best_acc:
                best, best_acc, best_step, best_epoch = here, acc, step, epoch
            if (boundary and patience is not None and best_epoch is not None
                    and epoch > STOP_FLOOR_EPOCH
                    and epoch - best_epoch > int(patience)):
                stopped_early = True
                last = float(model.loss())
                break
    logits = scored_logits() if best is None else best
    _require_finite(logits, "logits", n_epochs)
    if not np.isfinite(last):
        raise ToolError(
            "nonfinite_embedding",
            f"the training loss is {last!r} at step {int(n_epochs)}",
            fix="training diverged; re-run with fewer epochs",
            retry_with={"n_epochs": max(10, int(n_epochs) // 2)},
        )
    info = {
        "steps": int(step),
        "loss_rows": int(rows.size),
        "batch_size": None if batch is None else int(batch),
        "steps_per_epoch": int(per_epoch),
        "best_step": best_step,
        "best_epoch": best_epoch,
        "best_accuracy": best_acc,
        "best_ami": best_ami,
        "selector": ("ami" if by_ami else "accuracy" if scoring else "last step"),
        "stopped_early": stopped_early,
    }
    return logits, first, last, _device_name(dev), info


def _require_finite(arr, what, n_epochs):
    if not np.isfinite(np.asarray(arr)).all():
        raise ToolError(
            "nonfinite_embedding",
            f"the model's {what} contains NaN or inf",
            fix="training diverged; re-run with fewer epochs",
            retry_with={"n_epochs": max(10, int(n_epochs) // 2)},
        )


def _device_name(dev) -> str:
    """The adapter's own name, recorded so a timing can be traced to a card."""
    info = getattr(dev.adapter, "info", {})
    return str(info.get("device")) if hasattr(info, "get") else str(info)


def _predict(logits, n_ref):
    """``(target_logits, probabilities, predicted_names)``.

    The reference's rows are training evidence and are dropped; the remaining
    logits are ``C = len(classes)`` wide, so the argmax is over the vocabulary
    and nothing outside it can be predicted.
    """
    target = np.asarray(logits)[int(n_ref):]
    target = np.ascontiguousarray(target, np.float32)
    _require_finite(target, "section logits", 1)
    probs = _softmax(target)
    idx = np.argmax(probs, axis=1)
    return target, probs, idx


def _softmax(logits):
    """Stable softmax over the class axis."""
    z = np.asarray(logits, np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return np.ascontiguousarray(e / e.sum(axis=1, keepdims=True), np.float32)


def _predict_names(idx, classes):
    """Class names for integer indices, as a numpy string array."""
    return np.asarray(classes, str)[np.asarray(idx, np.int64)]


def _score(y_t, idx, classes, score_mask, has_reference):
    """Accuracy and macro F1 over the section rows that can be scored.

    With a reference, a section label that is not in the reference's vocabulary
    is excluded and counted: the tool cannot predict a class it never saw, and
    counting it against the model would measure the vocabulary, not the model.
    """
    if y_t is None or score_mask is None or not bool(np.any(score_mask)):
        return None
    y_true = np.asarray(y_t).astype(str)
    pred = _predict_names(idx, classes)
    keep = np.asarray(score_mask, bool)
    if y_true.size != pred.size:
        raise ToolError(
            "invalid_data_type",
            f"{y_true.size} labels for {pred.size} spots",
            fix="pass one label per spot",
        )
    n_absent = int((~keep).sum()) if has_reference else 0
    if int(keep.sum()) == 0:
        return {"kind": "reference transfer" if has_reference
                else "transductive fit on the section's own labels",
                "accuracy": None, "macro_f1": None, "n_scored": 0,
                "n_unscored_absent_class": n_absent,
                "note": "no section label is in the reference's vocabulary"}
    truth = y_true[keep]
    guess = pred[keep]
    accuracy = float(np.mean(truth == guess))
    macro = _macro_f1(truth, guess)
    kind = ("reference transfer, scored on the section's own labels"
            if has_reference else
            "transductive fit on the section's own labels")
    out = {"kind": kind, "accuracy": accuracy, "macro_f1": macro,
           "n_scored": int(keep.sum())}
    if has_reference:
        out["n_unscored_absent_class"] = n_absent
    else:
        out["caveat"] = ("a fit on labels the model saw; every scored spot's "
                         "label entered the loss")
    return out


def _ami(a, b) -> float:
    """Adjusted mutual information of two labellings, arithmetic normaliser.

    Upstream's ``train_minibatch`` picks its best epoch by
    ``sklearn.metrics.adjusted_mutual_info_score(cluster_labels, preds)``; this
    is that score without adding scikit-learn, computed the way Vinh, Epps and
    Bailey (2010) define it: ``(MI - E[MI]) / ((H(a) + H(b)) / 2 - E[MI])``,
    the expectation over the hypergeometric null of the same contingency table.

    The two special cases are sklearn's: both labellings constant is a perfect
    match (1.0), one constant is no information (0.0).
    """
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        raise ValueError(f"{a.shape} labels vs {b.shape} predictions")
    n = int(a.size)
    ua, ca = np.unique(a, return_inverse=True)
    ub, cb = np.unique(b, return_inverse=True)
    ka, kb = ua.size, ub.size
    if ka <= 1 and kb <= 1:
        return 1.0
    if ka <= 1 or kb <= 1:
        return 0.0
    table = np.zeros((ka, kb), np.int64)
    np.add.at(table, (ca, cb), 1)
    ai, bj = table.sum(1), table.sum(0)

    def _entropy(counts):
        p = counts[counts > 0] / n
        return float(-(p * np.log(p)).sum())

    ha, hb = _entropy(ai), _entropy(bj)
    rows, cols = np.nonzero(table)
    pij = table[rows, cols] / n
    mi = float((pij * np.log(pij / ((ai[rows] / n) * (bj[cols] / n)))).sum())

    # E[MI] under the hypergeometric null of every cell
    emi = 0.0
    for i in range(ka):
        for j in range(kb):
            lo = max(1, int(ai[i]) + int(bj[j]) - n)
            hi = min(int(ai[i]), int(bj[j]))
            for x in range(lo, hi + 1):
                log_p = (math.lgamma(ai[i] + 1) + math.lgamma(bj[j] + 1)
                         + math.lgamma(n - ai[i] + 1)
                         + math.lgamma(n - bj[j] + 1)
                         - math.lgamma(n + 1) - math.lgamma(x + 1)
                         - math.lgamma(ai[i] - x + 1)
                         - math.lgamma(bj[j] - x + 1)
                         - math.lgamma(n - ai[i] - bj[j] + x + 1))
                emi += (x / n) * math.log(n * x / (ai[i] * bj[j])) \
                    * math.exp(log_p)

    eps = np.finfo("float64").eps

    # sklearn's guard: emi can exceed the normaliser by a float64 ulp, and a
    # 0/0 at a perfect match must stay a positive ratio
    def _guard(x):
        return min(x, -eps) if x < 0 else max(x, eps)

    return float(_guard(mi - emi) / _guard((ha + hb) / 2 - emi))


def _macro_f1(y_true, y_pred):
    """Macro F1 over the labels present in either side, or None if none."""
    labels = np.unique(np.concatenate([np.asarray(y_true), np.asarray(y_pred)]))
    scores = []
    for label in labels:
        tp = np.sum((y_pred == label) & (y_true == label))
        fp = np.sum((y_pred == label) & (y_true != label))
        fn = np.sum((y_pred != label) & (y_true == label))
        denom = 2 * tp + fp + fn
        if denom:
            scores.append(2.0 * tp / denom)
    return None if not scores else float(np.mean(scores))


# ---------------------------------------------------------------- write
def _write(adata, predicted, classes, probabilities, summary, provenance):
    """Write the argmax, the probability matrix, its vocabulary and the record."""
    adata.obs["celltype_pred"] = predicted
    adata.obsm["STAMAPPER"] = np.asarray(probabilities, np.float32)
    adata.uns["STAMAPPER_classes"] = [str(c) for c in classes]
    adata.uns["STAMAPPER_summary"] = summary
    _state.publish(adata, "stamapper", provenance, obsm=("STAMAPPER",),
                   uns=("STAMAPPER_classes", "STAMAPPER_summary"))
