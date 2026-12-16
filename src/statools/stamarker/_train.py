"""Host-side helpers for :mod:`statools.stamarker` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools import _clustering
from statools.errors import ToolError
from statools.stamarker._notes import (
    CLASSIFIER_GAMMA,
    CLASSIFIER_HIDDEN,
    CLASSIFIER_LR,
    CLASSIFIER_STEP,
    CLASSIFIER_WEIGHT_DECAY,
    GRAD_CLIP,
    HIDDEN,
    LATENT,
    LR,
    WEIGHT_DECAY,
)
from statools.stamarker._readout import _select_markers


# ---------------------------------------------------------------- model
def _train_members(xs, src, dst, n_members, n_epochs, seed, n_domains,
                   cluster, cluster_name):
    """Train each member, cluster its embedding, and keep its final encoder.

    One device for every member: a device per member would hold every set of
    weights and every activation buffer at once. Only the four encoder arrays
    are kept on the host; the classifier stage rebuilds one member at a time
    from them, so five members do not triple the peak memory.
    """
    from statools.kernels.stagate_epoch import Epoch

    n, G = xs.shape
    labels, embeddings, params = [], [], []
    device = None
    for m in range(n_members):
        ep = Epoch(xs, src, dst, H=HIDDEN, L=LATENT, seed=int(seed) + m,
                   lr=LR, wd=WEIGHT_DECAY, max_norm=GRAD_CLIP,
                   activation="leaky", dev=device)
        device = ep.dev
        for _ in range(n_epochs):
            ep.epoch()
        ep.bind()
        z = ep.dev.read("z", (n, LATENT), ep.b).astype(np.float32)
        member, _summary = _clustering.cluster(
            z, int(n_domains), cluster, name=cluster_name)
        labels.append(member)
        embeddings.append(z)
        params.append({
            "w1": ep.dev.read("w1", (G, HIDDEN), ep.p),
            "a1s": ep.dev.read("a1s", (HIDDEN,), ep.p),
            "a1d": ep.dev.read("a1d", (HIDDEN,), ep.p),
            "w2": ep.dev.read("w2", (HIDDEN, LATENT), ep.p),
        })
        del ep
    return labels, embeddings, params, device


def _consensus(member_labels, n_domains):
    """``(labels, agreement)``: co-association, then average linkage.

    A pair's agreement is the share of members that put it together. The
    ``1 - agreement`` matrix is cut by average linkage into exactly
    ``n_domains`` -- the construction both the tutorial's consensus step and the
    L2 driver use. With one member there is nothing to combine, so the member's
    own partition is returned and no matrix is built: at 61,605 spots the
    co-association would be a 30 GB float64 allocation for a label array the
    caller already has.
    """
    labels = np.asarray(member_labels)
    m, n = labels.shape
    if m == 1:
        return labels[0].astype(np.int64).copy(), None
    agree = np.zeros((n, n), dtype=np.float64)
    for row in labels:
        agree += (row[:, None] == row[None, :])
    agree /= m
    try:
        from sklearn.cluster import AgglomerativeClustering
    except ImportError as exc:
        raise ToolError(
            "unknown_clustering_engine",
            "the co-association consensus needs scikit-learn's average "
            "linkage and it is not installed",
            fix="pip install statools[knn], or run with n_members=1 to keep "
                "one member's partition",
        ) from exc
    model = AgglomerativeClustering(
        n_clusters=int(n_domains), metric="precomputed", linkage="average")
    return model.fit_predict(1.0 - agree).astype(np.int64), agree


def _marker_stage(xs, src, dst, member_z, member_params, consensus, n_members,
                  n_marker_epochs, seed, n_domains, gene_idx, alpha, marker_loss,
                  device):
    """``(saliency, markers, argmax_counts)``; ``(None, {}, None)`` when skipped.

    Each member's classifier is rebuilt from the final encoder arrays and trained
    on that member's own embedding and the consensus labels. The saliency map is
    the gradient of the summed argmax class logits to the expression matrix, as
    upstream's ``get_saliency_map`` computes it; members are relu-clipped before
    the mean, which is upstream's order in ``_compute_smap``/``compute_smaps``.

    ``marker_loss`` is the classifier's loss ('batch' upstream, 'class' the
    deviation). ``argmax_counts`` is the argmax class of every spot for every
    member at the trained weights -- the same argmax the saliency map gathers,
    read before it is discarded, so the collapse check costs nothing.
    """
    if n_marker_epochs == 0:
        return None, {}, None
    from statools.kernels.stagate_epoch import Epoch
    from statools.kernels.stamarker import Classifier, saliency

    n, G = xs.shape
    total = np.zeros((n, G), np.float64)
    counts = []
    for m in range(n_members):
        ep = Epoch(xs, src, dst, H=HIDDEN, L=LATENT, seed=int(seed) + m,
                   lr=LR, wd=WEIGHT_DECAY, max_norm=GRAD_CLIP,
                   activation="leaky", dev=device)
        device = ep.dev
        for name, arr in member_params[m].items():
            ep.dev.queue.write_buffer(
                ep.p[name], 0, np.ascontiguousarray(arr, np.float32).tobytes())
        z = np.asarray(member_z[m], np.float32)
        clf = Classifier(ep.dev, z, np.asarray(consensus, np.uint32),
                         hidden=CLASSIFIER_HIDDEN, n_class=int(n_domains),
                         seed=int(seed) + m, lr=CLASSIFIER_LR,
                         wd=CLASSIFIER_WEIGHT_DECAY, loss=marker_loss)
        for e in range(int(n_marker_epochs)):
            clf.lr = CLASSIFIER_LR * (CLASSIFIER_GAMMA
                                      ** (e // CLASSIFIER_STEP))
            # The loss is not used by the marker path; read it every 25 epochs
            # only to keep the queue bounded, not once per step (the sync was
            # most of a 300-epoch run's wall time).
            clf.step(z, read_loss=(e % 25 == 0))
        clf.dev.read("loss", (1,), clf.b)        # drain the final submissions
        # The saliency backward reuses the encoder's forward activations, so
        # they must be the activations of these classifier weights and this
        # expression matrix -- not the ones training happened to leave behind.
        ep.forward(encoder_only=True)
        clf.forward_only(z)
        dx, logits = saliency(ep, clf)
        counts.append(np.bincount(logits.argmax(1), minlength=int(n_domains)))
        total += np.maximum(dx, 0.0)
        del clf, ep
    smap = np.ascontiguousarray((total / n_members).astype(np.float32))
    markers = _select_markers(smap, consensus, int(n_domains), gene_idx, alpha)
    if not any(markers.values()):
        raise ToolError(
            "no_markers",
            f"no gene passed marker_alpha={alpha:g} in any of the "
            f"{n_domains} domains",
            fix="lower marker_alpha; 1.5 is the tutorial's threshold and a "
                "higher value is a stricter cut",
            retry_with={"marker_alpha": 0.5} if alpha > 0.5 else None,
        )
    return smap, markers, counts
