"""STAMapper as a public entry point: a reference's cell types, transferred onto
a section by one heterogeneous cell-gene graph.

One stage per module: the input contracts (``_input``), the gene join and graph
(``_features``), the training driver and score (``_train``), the write-back
(``_write``); the constants and the measured comparison live in ``_notes``.
This file keeps the contract: the typed entry point, its ``Result`` and the
``WRITES`` table.
"""
from __future__ import annotations

import time
from typing import Annotated, Any

import numpy as np

from statools import _methods
from statools._registry import tool
from statools._schema import Param
from statools.stamapper._contract import (
    OPTIONAL_WRITES,
    WRITES,
    StamapperResult,
)
from statools.stamapper._features import (
    _align_genes,
    _assemble_edges,
    _feature_matrix,
    _similar_to_edges,
    _subsample_reference,
)
from statools.stamapper._input import (
    _read_input,
    _read_reference,
    _validate_scalars,
)
from statools.stamapper._notes import (
    AMI_FLOOR_EPOCH,
    DROPOUT_ATTN,
    DROPOUT_HIDDEN,
    HIDDEN,
    PER_CELL,
)
from statools.stamapper._pipeline import _provenance, _summary
from statools.stamapper._record_params import _params_record
from statools.stamapper._train import (
    _encode,
    _label_setup,
    _predict,
    _predict_names,
    _score,
    _train,
)
from statools.stamapper._write import _write

__all__ = ["OPTIONAL_WRITES", "RESULT", "WRITES", "StamapperResult", "stamapper"]

RESULT = StamapperResult

METHOD = _methods.MethodSpec(
    verb="align",
    method="stamapper",
    link_inputs={"spatial": {"spatial_key": "source.key"}},
    result_roles={
        "prediction": ("obs", "celltype_pred", False),
        "probabilities": ("obsm", "STAMAPPER", False),
        "classes": ("uns", "STAMAPPER_classes", False),
        "summary": ("uns", "STAMAPPER_summary", False),
    },
)
_methods.register(METHOD, WRITES, OPTIONAL_WRITES, module=__name__)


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
        The array form returns the same arrays in a :class:`StamapperResult`;
        provenance and the run record are published in ``data.uns['statools']``.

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

    best_rule = (
        f"AMI against the section's own clustering (cluster_key), from epoch "
        f"{AMI_FLOOR_EPOCH} on, as train_minibatch"
        if clusters is not None else
        "held-out section accuracy; the last step when the section has no "
        "labels (upstream: AMI against a section clustering)")
    summary, graph_stats = _summary(
        classes, cluster_key, clusters, counts, device, first_loss, hidden, k,
        labels_key, last_loss, n_epochs, n_ref, n_target, names_t, predicted,
        probabilities, reference, reference_key, score, sim_counts,
        subsampled, train_info)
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
    provenance = _provenance(
        best_rule, coords, device, dropout_attn, dropout_hidden, graph_stats,
        hidden, inferred, predicted, probabilities, record_params, seed, t0,
        x_r_al, x_t, y_r, y_t)

    if target is None:  # the array form
        return StamapperResult(
            predicted=predicted, classes=np.asarray(classes, str),
            probabilities=probabilities, summary=summary,
            provenance=provenance)
    _write(target, predicted, classes, probabilities, summary, provenance)
    return target

