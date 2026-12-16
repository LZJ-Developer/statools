"""Host-side helpers for :mod:`statools.staligner` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools._device import device_name
from statools.errors import ToolError
from statools.staligner._notes import (
    ACTIVATION,
    GRAD_CLIP,
    HIDDEN,
    LATENT,
    LR,
    WEIGHT_DECAY,
)


def _train(matrix, src, dst, slices, names, n_epochs, pretrain_epochs, k_mnn,
           rebuild_every, margin, seed):
    """``(latent, training_stats, device)``: upstream's two-phase loop.

    The kernel imports live here so importing the module (and its schema) never
    loads wgpu. One ``RandomState(seed)`` draws the MNN negatives; ``Epoch``
    seeds the weights from the same seed, so same-seed runs repeat together.
    """
    from statools.kernels.mnn import aligner_triplets
    from statools.kernels.stagate_epoch import Epoch
    from statools.kernels.staligner import Triplets

    n = matrix.shape[0]
    ep = Epoch(matrix, src, dst, H=HIDDEN, L=LATENT, seed=int(seed), lr=LR,
               wd=WEIGHT_DECAY, max_norm=GRAD_CLIP, activation=ACTIVATION)
    # The triplet draws are the caller's stream, as upstream's np.random seed.
    rng = np.random.RandomState(int(seed))
    trip = None
    triplet_counts = []
    reconstruction = {"first": None, "last": None}
    triplet_loss = {"first": None, "last": None}
    z = None
    for epoch in range(int(n_epochs)):
        ep.forward()
        rebuild = epoch >= pretrain_epochs and (
            trip is None or (epoch - pretrain_epochs) % rebuild_every == 0)
        if rebuild or epoch == n_epochs - 1:
            z = ep.dev.read("z", (n, LATENT), ep.b)
        if epoch < int(pretrain_epochs):
            ep.backward()
        else:
            if rebuild:
                anchor, positive, negative = aligner_triplets(
                    z, names, slices, int(k_mnn), rng=rng)
                if anchor.size == 0:
                    raise ToolError(
                        "invalid_experiment",
                        "the cross-section MNN search found no mutual nearest "
                        "pairs, so the alignment term has nothing to pull "
                        "together",
                        fix="raise k_mnn, or check the sections are the same "
                            "tissue on one expression scale",
                        retry_with={"k_mnn": max(int(k_mnn) * 2, 10)},
                    )
                if trip is not None:
                    trip.release()
                trip = Triplets(ep.dev, z, anchor, positive, negative,
                                margin=float(margin), z_buffer=ep.b["z"])
                triplet_counts.append(int(anchor.size))
            value = trip.grad_resident(report=epoch in (pretrain_epochs, n_epochs - 1))
            if epoch == pretrain_epochs:
                triplet_loss["first"] = round(value, 6)
            if epoch == n_epochs - 1:
                triplet_loss["last"] = round(value, 6)
            ep.backward(dz_extra="tri_dz")
        ep.update()
        if epoch == 0:
            reconstruction["first"] = round(float(ep.loss()), 6)
        if epoch == int(n_epochs) - 1:
            reconstruction["last"] = round(float(ep.loss()), 6)
    training = {
        "epochs": int(n_epochs),
        "pretrain_epochs": int(pretrain_epochs),
        "triplet_epochs": int(n_epochs) - int(pretrain_epochs),
        "rebuild_every": int(rebuild_every),
        "k_mnn": int(k_mnn),
        "margin": float(margin),
        "triplets": triplet_counts,
        "reconstruction_loss": reconstruction,
        "triplet_loss": triplet_loss,
    }
    return z, training, device_name(ep.dev)
