"""The product's domain readout: mclust EEE at exactly G, or a caller's callable.

Two tools cluster an embedding into domains (stagate, and SEAREG on its latent)
and the card names the engine, so the engine must live in one place: a second
copy would let one card's "mclust EEE" drift from the other's.

``mclust_py`` is optional and imported at its one call site, so a plain install
never loads it. Labels come back 1-based from R's convention and are shifted to
0-based here.
"""
from __future__ import annotations

import numpy as np

from statools.errors import ToolError


def cluster(z, n_domains, cluster):
    """``(labels, summary)``; a supplied callable replaces the engine."""
    if not np.isfinite(z).all():
        raise ToolError(
            "nonfinite_embedding",
            "the embedding contains NaN or inf",
            fix="training diverged; re-run with fewer epochs or another seed",
            retry_with={"n_epochs": 100},
        )
    n = z.shape[0]
    if cluster is not None:
        labels = cluster(z, int(n_domains))
        labels = np.asarray(labels)
        if labels.ndim != 1 or labels.shape[0] != n:
            raise ToolError(
                "invalid_clustering_method",
                f"the cluster callable returned shape {labels.shape} for {n} spots",
                fix="return one integer label per spot (a 1-D array of length n)",
            )
        return labels.astype(np.int64), {
            "method": "custom", "n_domains_requested": int(n_domains)}
    return mclust_labels(z, n_domains)


def mclust_labels(z, n_domains):
    """Fit mclust's EEE model at exactly ``n_domains``.

    Deliberately not a GMM written here: the card names mclust EEE, and a
    different model would make the partition disagree with the tool's own
    documented behaviour. Labels come back 1-based, as R's are.
    """
    try:
        from mclust_py import Mclust, em_control
    except ImportError as exc:
        raise ToolError(
            "unknown_clustering_engine",
            "cluster=None needs the mclust engine and mclust_py is not installed",
            fix="pip install statools[cluster], or pass cluster= with your own "
                "(embedding, n_domains) -> labels callable",
        ) from exc
    # Mclust starts from an agglomerative pass, and that pass -- not the EM --
    # is the cost: minutes on a 3,611-spot embedding versus about a second with
    # the exact closed-form initialisation in `_hcvvv`. It changes no result;
    # it only stops the public entry point from looking like it has hung.
    from statools._hcvvv import install as install_fast_init

    install_fast_init()
    fit = Mclust(np.asarray(z), G=[int(n_domains)], model_names=("EEE",),
                 control=em_control(itmax=200))
    labels = np.asarray(fit.classification).astype(np.int64)
    if labels.shape[0] != z.shape[0]:
        raise ToolError(
            "invalid_clustering_method",
            f"mclust returned {labels.shape[0]} labels for {z.shape[0]} spots",
            fix="this is an engine contract mismatch, not an input problem",
        )
    return labels - 1, {
        "method": "mclust-EEE",
        "n_domains_requested": int(n_domains),
        "converged": getattr(fit, "converged", None),
        "iterations": getattr(fit, "iterations", None),
    }
