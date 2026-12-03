"""Host-side helpers for :mod:`statools.stamo` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools import _clustering
from statools.errors import ToolError
from statools.stamo._notes import (
    DISC_HIDDEN,
    DROPOUT,
    GRAPH_BATCHES,
    HIDDEN,
    LAM_ALIGN,
    LAM_COS,
    LAM_DATA,
    LAM_GATE,
    LAM_GRAPH,
    LAM_KL,
    LR,
    NEG_SAMPLES,
    RMS_ALPHA,
    RMS_EPS,
    VAL_SPLIT,
)


# ---------------------------------------------------------------- model
def _assembled(mods, bundle):
    """``(AnnDataset, GraphDataset)``: the port's collate, device-free.

    The five extracted blocks are in upstream's order -- counts, representation,
    batch index, cell-type label, discriminator weight -- then each modality's
    spatial submatrix, then the paired mask. The blocks the step does not read
    are upstream's defaults: batch index 0, label -1, weight 1. Every modality
    gets the same spot ids, so the shared view is ``n`` rows and the paired
    mask is all ones; a spot is row ``i`` everywhere.
    """
    from statools.kernels.stamo import AnnDataset, GraphDataset

    names = [m["name"] for m in mods]
    n = mods[0]["x"].shape[0]
    ids = [list(range(n)) for _ in names]
    arrays = {
        "x": [m["model_counts"] for m in mods],
        "xrep": [m["rep_used"] for m in mods],
        "xbch": [np.zeros(n, np.int64) for _ in names],
        "xlbl": [-np.ones(n, np.int64) for _ in names],
        "xdwt": [np.ones(n, np.float32) for _ in names],
    }
    ann = AnnDataset(ids, arrays, [m["adj"] for m in mods], mode="train")
    graph = GraphDataset(bundle["eidx"], bundle["ewt"], bundle["esgn"],
                         neg_samples=NEG_SAMPLES)
    return ann, graph


def _train(ann, graph, idx, n_epochs, align_burnin, latent_dim,
           batch_size, seed, dev=None):
    """Drive the port's ``Trainer`` through the port's ``fit``; return it.

    The loop owns the batching, the epoch order, the schedule and the
    checkpoint; the trainer owns the parameters and both RMSprop moments. The
    AUTO quantities are upstream's: the graph batch splits the sampled-edge
    count into 32, and the two patience values come from ``resolve_hyperparams``
    (the driver leaves them AUTO). ``dev`` is reused across calls and steps.
    """
    from statools.kernels.stamo import Trainer, fit, resolve_hyperparams

    hyper = resolve_hyperparams(
        ann.size, batch_size, LR, val_split=VAL_SPLIT,
        graph_size=graph.size, graph_batches=GRAPH_BATCHES)
    trainer = Trainer(
        idx, seed=int(seed), H=HIDDEN, L=int(latent_dim), hd=DISC_HIDDEN,
        dropout=DROPOUT, lam_data=LAM_DATA, lam_kl=LAM_KL,
        lam_graph=LAM_GRAPH, lam_align=LAM_ALIGN, lam_cos=LAM_COS,
        lam_gate_rec=LAM_GATE, lr=LR, rms_alpha=RMS_ALPHA, rms_eps=RMS_EPS,
        dev=dev)
    hist = fit(
        trainer, ann, graph, data_batch_size=int(batch_size),
        graph_batch_size=int(hyper["graph_batch_size"]),
        align_burnin=int(align_burnin), max_epochs=int(n_epochs),
        patience=int(hyper["patience"]),
        reduce_lr_patience=int(hyper["reduce_lr_patience"]),
        random_seed=int(seed), monitor="vae_loss")
    return trainer, hist, hyper


def _loss_span(hist):
    """``(first, last)`` ``vae_loss`` this run measured, as floats."""
    if not hist.epochs:
        return float("nan"), float("nan")
    first = float(hist.epochs[0]["metrics"].get("vae_loss", np.nan))
    last = float(hist.epochs[-1]["metrics"].get("vae_loss", np.nan))
    return first, last


def _encode(trainer, mods, bundle, latent_dim, seed, n_epochs):
    """Each modality's posterior mean from one full-batch encoder pass.

    The port keeps no running batch-norm statistics, so inference re-runs the
    encoder's training-mode statistics over every spot with dropout off; the
    buffer read is ``loc``, the quantity upstream's ``encode_data_minibatch``
    returns as ``u.mean``. The adjacency is the dense per-modality graph the
    training collate used, so the latent is not a minibatch average. A
    non-finite latent is a refusal with a cheaper retry, not a result.
    """
    from statools.kernels.stamo import Step, normalize_edges

    names = [m["name"] for m in mods]
    n = mods[0]["x"].shape[0]
    enorm = normalize_edges(bundle["eidx"], bundle["ewt"])
    guidance = (bundle["eidx"][0], bundle["eidx"][1], enorm, bundle["esgn"],
                None)
    step = Step(
        [m["model_counts"] for m in mods], [m["rep_used"] for m in mods],
        [m["adj"] for m in mods], np.ones((n, len(names)), np.float32),
        guidance, bundle["idx"], H=HIDDEN, L=int(latent_dim), hd=DISC_HIDDEN,
        seed=int(seed), dropout=0.0, lam_data=LAM_DATA, lam_kl=LAM_KL,
        lam_graph=LAM_GRAPH, lam_align=LAM_ALIGN, lam_cos=LAM_COS,
        lam_gate_rec=LAM_GATE, lr=LR, rms_alpha=RMS_ALPHA, rms_eps=RMS_EPS,
        init=trainer.params, dev=trainer.dev)
    step.forward()
    latents = [step.dev.read(f"k{k}_loc", (n, int(latent_dim))).astype(np.float32)
               for k in range(len(names))]
    # the latents are the only thing this pass produces; its two dense (M, F)
    # representations would otherwise stay pinned by the dispatch pool for the
    # life of the device
    step.dev.forget(step.named.values())
    for name, latent in zip(names, latents):
        if not np.isfinite(latent).all():
            raise ToolError(
                "nonfinite_embedding",
                f"modality {name!r}'s latent contains NaN or inf",
                fix="re-run with fewer epochs or another seed; inference "
                    "diverged after training did not",
                retry_with={"n_epochs": max(1, int(n_epochs) // 2),
                            "seed": int(seed) + 1},
            )
    return latents


def _between_modalities(own_labels, names):
    """Pairwise ARIs between the independent per-modality partitions.

    Upstream's workbench reports ``ari_rna_ct`` for exactly this comparison:
    do the two modalities put the same spots in the same domains? It is a
    reading of two model outputs against each other, never against a truth.
    """
    if own_labels is None:
        return None
    pairs = {}
    values = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            key = f"{names[i]}|{names[j]}"
            value = float(_clustering.ari(own_labels[names[i]], own_labels[names[j]]))
            pairs[key] = value
            values.append(value)
    return {"pairs": pairs, "mean": float(np.mean(values)) if values else None,
            "note": "two model-inferred partitions compared to each other; "
                    "not an external truth and not a bar"}


