"""Host-side helpers for :mod:`statools.stamarker` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools import _clustering
from statools.stamarker._input import _truth_mask


# ---------------------------------------------------------------- readouts
def _argmax_summary(counts):
    """The trained classifier's argmax class counts, per member, for the summary.

    A collapsed classifier puts nearly every spot in one class column; then
    every domain's saliency is the gradient of that one class and the tables
    cannot be domain-specific. ``max_share`` is the mean over members of the
    largest class's share: 1.0 is total collapse, ~1/n_domains is a classifier
    that uses every class equally.
    """
    if counts is None:
        return None
    per_member = [[int(v) for v in row] for row in counts]
    return {
        "per_member": per_member,
        "max_share": float(np.mean(
            [max(row) / max(sum(row), 1) for row in per_member])),
    }


def _select_markers(saliency, labels, n_domains, gene_idx, alpha):
    """``{domain: [original gene column, ...]}`` by the tutorial's SVG rule.

    The score is the L2 norm of a gene's saliency over the domain's spots. The
    cut is taken on ``log(score + 1e-3)`` and the *original* scores are returned
    above it, which is the tutorial notebook's cell 16, not merely the raw-score
    helper in utils.select_svgs (the two pick different sets because the log
    compresses the high tail).
    """
    labels = np.asarray(labels)
    out = {}
    for d in range(n_domains):
        rows = labels == d
        if not rows.any():
            out[str(d)] = []
            continue
        scores = np.linalg.norm(np.asarray(saliency)[rows], axis=0)
        logs = np.log(scores + 1e-3)
        mu, sd = float(logs.mean()), float(logs.std())
        keep = np.flatnonzero(logs > mu + float(alpha) * sd)
        out[str(d)] = [int(gene_idx[i]) for i in keep]
    return out


# ---------------------------------------------------------------- scoring
def _score_labels(member_labels, consensus, truth, seeds):
    """Every member's ARI and the consensus's, or a reason they are absent.

    Reporting only the consensus would hide the L2 result this tool was built
    around: the consensus came out below the member mean. The caller gets all
    five member numbers, their spread, and the consensus next to them.
    """
    if truth is None:
        return {"truth": None, "members": None, "consensus": None,
                "note": "no truth labels supplied; pass truth_key= to score "
                        "the members and the consensus"}
    t = np.asarray(getattr(truth, "values", truth))
    keep = _truth_mask(t)
    n_scored = int(keep.sum())
    if n_scored < 2 or np.unique(t[keep]).size < 2:
        return {"truth": "supplied", "n_scored": n_scored,
                "members": None, "consensus": None,
                "note": "fewer than two labelled classes; an ARI is undefined"}
    member_aris = [_clustering.ari(np.asarray(lab)[keep], t[keep])
                   for lab in member_labels]
    return {
        "truth": "supplied",
        "n_scored": n_scored,
        "n_truth_classes": int(np.unique(t[keep]).size),
        "members": [{"seed": int(s), "ari": float(v)}
                    for s, v in zip(seeds, member_aris)],
        "member_mean": float(np.mean(member_aris)),
        "member_min": float(np.min(member_aris)),
        "member_max": float(np.max(member_aris)),
        "consensus": float(_clustering.ari(np.asarray(consensus)[keep], t[keep])),
    }
