"""Host-side helpers for :mod:`statools.stax` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools import _graph
from statools.stax._notes import (
    ALPHA,
    BETA,
    GRAD_CLIP,
    HEADS,
    HIDDEN,
    LR,
    MULTIPLE,
    WEIGHT_DECAY,
)


# ---------------------------------------------------------------- model
def _train(xs, src, dst, n_epochs, seed):
    """``(latent, rec, tracers, device)``: run the epochs once, read back twice.

    ``n_epoch`` is passed to the kernel because it drives the upstream
    warm-up/decay schedule: left unset it is 1, every learning rate below it
    collapses to 0, and the model never trains. The latent is the posterior
    mean (``mu``), which is what the tutorial clusters and what the L2 driver
    reads; the loss trace is sampled after the first and the last step, never
    once per step (each read is a queue sync, and it was most of a run).
    """
    from statools.kernels.stax import Stax

    model = Stax(xs, src, dst, h=HIDDEN, multiple=MULTIPLE, heads=HEADS,
                 seed=int(seed), lr=LR, wd=WEIGHT_DECAY, max_norm=GRAD_CLIP,
                 alpha=ALPHA, beta=BETA, n_epoch=int(n_epochs))
    tracers = {}
    for epoch in range(int(n_epochs)):
        model.step()
        if epoch in (0, int(n_epochs) - 1):
            mse, kl = model.loss()
            prefix = "first" if epoch == 0 else "last"
            tracers[f"recon_{prefix}"] = float(mse)
            tracers[f"kl_{prefix}"] = float(kl)
    if "recon_first" not in tracers:  # a one-epoch run: that step is both ends
        tracers["recon_first"] = tracers["recon_last"]
        tracers["kl_first"] = tracers["kl_last"]
    latent = model.dev.read("mu", (xs.shape[0], model.HL)).astype(np.float32)
    rec = model.dev.read("rec", xs.shape).astype(np.float32)
    info = getattr(model.dev.adapter, "info", {})
    device = str(info.get("device")) if hasattr(info, "get") else str(info)
    return latent, rec, tracers, device



# ---------------------------------------------------------------- smoothing
def _smooth(labels, coords, radius):
    """``(labels, changed)``: upstream ``refine_label``, on chunked distances.

    Every spot takes the majority label among its ``radius`` nearest spots,
    self excluded. Ties keep the label of the nearer neighbour -- upstream's
    ``max(neigh, key=neigh.count)`` -- which is the first label, in neighbour
    order, to reach the maximum count. The pass reuses the shared chunked
    distance helper so it never materialises the n x n matrix; upstream calls
    sklearn's ``NearestNeighbors`` for the same k+1 neighbours, and on exact
    distance ties the two orderings can differ.
    """
    labels = np.asarray(labels)
    n = int(labels.size)
    k = min(int(radius), n - 1)
    if n < 2 or k < 1:
        return labels.copy(), 0
    codes, inverse = np.unique(labels, return_inverse=True)
    chosen = np.empty(n, np.int64)
    step = _graph.chunk_rows(n)
    for start in range(0, n, step):
        stop = min(start + step, n)
        d2 = _graph.pairwise_chunk(coords, start, stop)
        rows = np.arange(stop - start)
        d2[rows, np.arange(start, stop)] = np.inf  # a spot is not its own neighbour
        part = np.argpartition(d2, k - 1, axis=1)[:, :k]
        near = np.argsort(np.take_along_axis(d2, part, axis=1), axis=1,
                          kind="stable")
        neigh = np.take_along_axis(part, near, axis=1)  # nearest first
        neigh_labels = inverse[neigh]
        counts = np.zeros((stop - start, codes.size), np.int32)
        np.add.at(counts,
                  (np.repeat(np.arange(stop - start), k), neigh_labels.ravel()),
                  1)
        best = counts[rows[:, None], neigh_labels] \
            == counts.max(axis=1)[:, None]
        chosen[start:stop] = neigh_labels[rows, best.argmax(axis=1)]
    out = codes[chosen]
    return out, int((out != labels).sum())
