"""Host-side helpers for :mod:`statools.stamapper` (moved verbatim).

The entry point lives in the package ``__init__``; each module here owns one
stage of the pipeline so no file has to carry the whole tool: input contract,
feature/graph construction, the training driver and the write-back.
"""
from __future__ import annotations

import math

import numpy as np

from statools._device import device_name
from statools.errors import ToolError
from statools.stamapper._input import _valid_label_mask
from statools.stamapper._notes import (
    AMI_FLOOR_EPOCH,
    HEADS,
    LABEL_SMOOTHING,
    LR,
    SLOPE,
    STOP_FLOOR_EPOCH,
    WEIGHT_DECAY,
)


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
        # AMI can select a checkpoint only on eligible epoch boundaries.
        # In accuracy mode every step remains a candidate.
        eligible = boundary and epoch >= AMI_FLOOR_EPOCH
        if (by_ami and eligible) or (not by_ami and scoring):
            here = scored_logits()
            acc = (float((here[eval_rows].argmax(1) == eval_truth).mean())
                   if scoring else None)
            if by_ami:
                # train_minibatch keeps the best-AMI checkpoint from epoch
                # ``n_pass - 1`` (= 100) on and never checks train accuracy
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
    return logits, first, last, device_name(dev), info


def _require_finite(arr, what, n_epochs):
    if not np.isfinite(np.asarray(arr)).all():
        raise ToolError(
            "nonfinite_embedding",
            f"the model's {what} contains NaN or inf",
            fix="training diverged; re-run with fewer epochs",
            retry_with={"n_epochs": max(10, int(n_epochs) // 2)},
        )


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

