"""SEAREG's downstream regulatory readouts, on the host.

Upstream keeps these in ``tutorials/seareg_tutorial_regulatory.py``: the model
produces a propagated spot and peak table, and the analysis ranks peaks per
region, keeps the distal ones, and gates them against a second assay. None of
it needs a device -- it is arithmetic over tables the model already produced --
so it lives here, beside the tool, and the entry point calls it when the caller
supplies the flags the analysis cannot compute for itself.

Three steps, each with the upstream thresholds:

* ``region_contrast`` -- per region (a named set of domains), the in-region and
  out-of-region centroid of the spot embedding, the feature table projected on
  each, and their difference. Upstream's ``compute_domain_feature_scores``.
* ``take_distal`` -- per region, features with a positive contrast, ranked, top
  ``fraction`` kept (upstream: 10 %, rounded up). The distal / valid-interval /
  blacklist decisions are *inputs*: upstream reads them from a peak annotation
  file, so a caller that wants the upstream selection must supply the same
  flags.
* ``interval_support`` -- how much of one selection lands within ``bp`` base
  pairs and ``fraction`` of the length of another: the gate that decides which
  ATAC peaks an H3K27ac interval supports.

Deliberately not here: the P2G / motif->TF / PWM / RNA-evidence chain that
turns supported peaks into TF-target edges. It consumes external evidence
tables, so it belongs to whoever holds them, not to this package.
"""
from __future__ import annotations

import numpy as np


def _l2(rows) -> np.ndarray:
    rows = np.asarray(rows, np.float64)
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)


def region_contrast(features, spots, labels, regions=None) -> dict:
    """Per-region cosine contrast of a propagated feature table.

    ``features`` is ``(n_feature, dim)`` (a propagated peak or motif table),
    ``spots`` the spot embedding ``(n_spot, dim)`` and ``labels`` the spot
    partition. ``regions`` maps a name to the domain ids that make up the
    region; ``None`` makes every domain its own region, which is the shape the
    per-domain motif table already has.

    Returns ``region`` (names), and ``mean_in``/``mean_out``/``delta`` with one
    row per region and one column per feature. Rows are L2-normalised first, so
    ``delta`` is a difference of cosines, not of raw projections.
    """
    feats, emb = _l2(features), _l2(spots)
    labels = np.asarray(labels)
    if regions is None:
        regions = {str(int(d)): (int(d),) for d in np.unique(labels)}
    names = list(regions)
    mean_in = np.empty((len(names), feats.shape[0]), np.float64)
    mean_out = np.empty_like(mean_in)
    for i, name in enumerate(names):
        inside = np.isin(labels, regions[name])
        if not inside.any() or inside.all():
            raise ValueError(
                f"region {name!r} covers {int(inside.sum())} of "
                f"{inside.size} spots; a contrast needs both sides")
        mean_in[i] = feats @ emb[inside].mean(0)
        mean_out[i] = feats @ emb[~inside].mean(0)
    return {"region": names, "mean_in": mean_in, "mean_out": mean_out,
            "delta": mean_in - mean_out}


def take_distal(contrast: dict, usable=None, fraction: float = 0.10) -> dict:
    """Per region, the top ``fraction`` of positive-contrast usable features.

    ``usable`` is one boolean per feature: the distal / valid-interval /
    blacklist decision, which upstream reads from an annotation table and this
    function cannot make. Omitting it selects among all features.

    Returns ``region``, ``feature`` (column indices into the feature table,
    best first) and ``rank`` (1..n per region), packed as one array per region
    so a caller can join them onto its own labels.
    """
    delta = np.asarray(contrast["delta"], np.float64)
    keep = (np.ones(delta.shape[1], bool) if usable is None
            else np.asarray(usable, bool))
    if keep.shape != (delta.shape[1],):
        raise ValueError(
            f"usable has {keep.size} entries for {delta.shape[1]} features")
    picks, ranks = {}, {}
    for i, name in enumerate(contrast["region"]):
        cand = np.flatnonzero(keep & (delta[i] > 0))
        cand = cand[np.argsort(-delta[i][cand], kind="stable")]
        n = int(np.ceil(cand.size * float(fraction)))
        top = cand[:n]
        picks[name] = top
        ranks[name] = np.arange(1, top.size + 1, dtype=np.int64)
    return {"region": list(contrast["region"]), "feature": picks,
            "rank": ranks}


def interval_support(candidate, subject, *, bp: int = 50,
                     fraction: float = 0.10) -> dict:
    """How many candidate intervals ``subject`` supports.

    ``candidate`` and ``subject`` are arrays of ``(chrom, start, stop)``. A
    candidate is supported when some subject interval on the same chromosome
    overlaps it by at least ``bp`` base pairs **and** by at least ``fraction``
    of the candidate's length -- upstream's ``support_hits`` (>= 50 bp and
    >= 10 %), which is what makes a short peak count as supported by a long
    mark and not the other way round.

    Returns the counts and the per-candidate boolean, so a caller can join the
    flags onto the distal table.
    """
    cand = [(str(c), int(s), int(e)) for c, s, e in candidate]
    subj = [(str(c), int(s), int(e)) for c, s, e in subject]
    by_chrom: dict[str, list[tuple[int, int]]] = {}
    for chrom, start, stop in subj:
        by_chrom.setdefault(chrom, []).append((start, stop))
    hit = np.zeros(len(cand), bool)
    for i, (chrom, start, stop) in enumerate(cand):
        length = max(stop - start, 1)
        need = max(int(bp), int(np.ceil(fraction * length)))
        for s0, s1 in by_chrom.get(chrom, ()):
            if min(stop, s1) - max(start, s0) >= need:
                hit[i] = True
                break
    n_cand, n_hit = int(hit.size), int(hit.sum())
    return {"n_candidate": n_cand, "n_subject": len(subj),
            "n_supported": n_hit,
            "fraction": (n_hit / n_cand if n_cand else 0.0),
            "supported": hit}
