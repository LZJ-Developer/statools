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


# ------------------------------------------------ measured-count region readouts
#
# The model's own tables answer "which peak does the model prefer in a region".
# Figs. 6b/6d ask a narrower question -- of the *measured* counts, which
# elements are more accessible in region A than in region B, and does the
# answer survive swapping B for the adjacent domain. These are arithmetic over
# the count matrix, so they live here beside the model readouts: a case
# analysis then needs the package and its data, not a host script.
#
# Every function returns plain arrays; rounding belongs to whoever writes the
# figure, so a comparison against a recorded table can be exact at the last
# digit.
import bisect
import re

_INTERVAL = re.compile(r"^(chr[\w.]+)[-:](\d+)[-:](\d+)$")


def _as_coo(x) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    """``(row, col, value, (n_row, n_col))`` from dense or sparse counts.

    An AnnData-like object contributes its ``X``; anything with ``tocoo`` is
    read without materialising the dense matrix; a plain 2-D array is scanned
    once. No scipy import: the containers statools already accepts are enough.
    """
    if hasattr(x, "obs") and hasattr(x, "X"):
        x = x.X
    if hasattr(x, "tocoo"):
        coo = x.tocoo()
        return (np.asarray(coo.row, np.int64), np.asarray(coo.col, np.int64),
                np.asarray(coo.data, np.float64),
                (int(coo.shape[0]), int(coo.shape[1])))
    a = np.asarray(x, np.float64)
    if a.ndim != 2:
        raise ValueError(f"counts are {a.ndim}-D; expected (spots, features)")
    r, c = np.nonzero(a)
    return r.astype(np.int64), c.astype(np.int64), a[r, c], a.shape


def _cpm_entries(r, c, v, shape):
    """Per-entry CPM; the library is the row's total over all features."""
    lib = np.bincount(r, weights=v, minlength=shape[0])
    return v / np.maximum(lib[r], 1.0) * 1e4


def _log_cpm_entries(r, c, v, shape):
    """Per-entry ``log1p(CPM)``, the scale ``peak_contrast`` means."""
    return np.log1p(_cpm_entries(r, c, v, shape))


def peak_contrast(counts, target, reference=None, *, names=None, n_top=None) -> dict:
    """Region A minus region B, per feature, from measured counts.

    ``target`` and ``reference`` are spot indices; ``reference=None`` means
    every other spot. Both cohorts are read from the same matrix and each
    spot's library size is its total over the whole feature axis -- a spot is
    normalised by what it actually sequenced, not by the selection it fell in.

    Returns ``delta`` (A minus B, one value per feature), the two cohort means
    and sizes, and -- when ``names`` is given -- a table ranked by ``delta``,
    highest first, rounded to three decimals like the product's table.
    """
    r, c, v, shape = _as_coo(counts)
    n, n_feature = shape
    target = np.asarray(target, np.int64).reshape(-1)
    if reference is None:
        sel = np.arange(n)
        flag = np.zeros(n, bool)
        flag[target] = True
        flag = flag[sel]
    else:
        reference = np.asarray(reference, np.int64).reshape(-1)
        shared = np.intersect1d(target, reference, assume_unique=True)
        if shared.size:
            raise ValueError(f"target and reference share {shared.size} spots")
        sel = np.concatenate([target, reference])
        flag = np.zeros(sel.size, bool)
        flag[: target.size] = True
    if int(flag.sum()) == 0 or int((~flag).sum()) == 0:
        raise ValueError("a contrast needs spots on both sides")
    keep = np.zeros(n, bool)
    keep[sel] = True
    take = keep[r]
    vals = _log_cpm_entries(r[take], c[take], v[take], shape)
    rr, cc = r[take], c[take]
    # map each kept spot to its cohort flag; ``sel`` is unique
    rank_of_spot = np.empty(n, np.int64)
    rank_of_spot[sel] = np.arange(sel.size)
    inside = flag[rank_of_spot[rr]]
    sums_a = np.bincount(cc[inside], weights=vals[inside], minlength=n_feature)
    sums_b = np.bincount(cc[~inside], weights=vals[~inside], minlength=n_feature)
    n_a, n_b = int(flag.sum()), int((~flag).sum())
    mean_a = sums_a / n_a
    mean_b = sums_b / n_b
    delta = mean_a - mean_b
    out = {"delta": delta, "mean_a": mean_a, "mean_b": mean_b,
           "cohorts": {"a": n_a, "b": n_b}}
    if names is not None:
        names = [str(x) for x in names]
        if len(names) != n_feature:
            raise ValueError(f"names has {len(names)} entries for "
                             f"{n_feature} features")
        k = n_feature if n_top is None else int(n_top)
        top = np.argsort(-delta)[:k]
        out["table"] = [{"peak": names[i], "dlog": round(float(delta[i]), 3),
                         "a": round(float(mean_a[i]), 3),
                         "b": round(float(mean_b[i]), 3)} for i in top]
    return out


def interval_map(source_names, target_names, min_fraction: float = 0.5):
    """``(source_idx, target_idx)`` for intervals that are the same element.

    Two sections are peak-called separately, so their interval strings rarely
    match; a target interval takes the source interval with the largest
    overlap, provided it covers ``min_fraction`` of the narrower of the two.
    Names that do not parse as ``chr-start-stop`` are skipped.
    """
    rows: dict[str, list[tuple[int, int, int]]] = {}
    for i, name in enumerate(source_names):
        hit = _INTERVAL.fullmatch(str(name))
        if hit:
            rows.setdefault(hit.group(1), []).append(
                (int(hit.group(2)), int(hit.group(3)), i))
    for values in rows.values():
        values.sort()
    starts = {chrom: [row[0] for row in values] for chrom, values in rows.items()}
    src, dst = [], []
    for j, name in enumerate(target_names):
        hit = _INTERVAL.fullmatch(str(name))
        if not hit:
            continue
        chrom, start, end = hit.group(1), int(hit.group(2)), int(hit.group(3))
        values = rows.get(chrom)
        if not values:
            continue
        k = bisect.bisect_left(starts[chrom], start - 200_000)
        best = None
        while k < len(values) and values[k][0] <= end:
            lo, hi, i = values[k]
            shared = min(end, hi) - max(start, lo)
            if shared > 0:
                narrower = min(end - start, hi - lo)
                if (shared >= min_fraction * narrower
                        and (best is None or shared > best[0])):
                    best = (shared, i)
            k += 1
        if best:
            src.append(best[1])
            dst.append(j)
    return np.asarray(src, np.int64), np.asarray(dst, np.int64)


def domain_profiles(counts, labels, n_domains=None, *, log_cpm: bool = False) -> np.ndarray:
    """``(n_domains, n_features)`` mean CPM per domain, without densifying.

    ``log_cpm=False`` is the figure's arithmetic: each spot is scaled to CPM
    and the domain profile is the plain mean. The recorded P22 match was
    computed this way (its module docstring says "CPM-log", the code did not
    take the log), so keeping the default here is what makes the port
    comparable to the number in the paper. ``log_cpm=True`` gives the mean
    log1p(CPM), the scale ``peak_contrast`` uses.
    """
    r, c, v, shape = _as_coo(counts)
    n, n_feature = shape
    labels = np.asarray(labels, np.int64).reshape(-1)
    if labels.size != n:
        raise ValueError(f"{labels.size} labels for {n} spots")
    n_dom = (int(labels.max()) + 1 if n_domains is None else int(n_domains))
    vals = _log_cpm_entries(r, c, v, shape) if log_cpm else _cpm_entries(
        r, c, v, shape)
    flat = labels[r] * n_feature + c
    sums = np.bincount(flat, weights=vals, minlength=n_dom * n_feature)
    counts = np.bincount(labels, minlength=n_dom).astype(np.float64)
    return (sums.reshape(n_dom, n_feature)
            / np.maximum(counts, 1.0)[:, None])


def shaped_profiles(profiles, statistic: str = "centered") -> np.ndarray:
    """Remove what every domain shares before correlating two sections.

    Raw domain profiles correlate ~0.87 across sections because depth and
    chromosome composition are common to all domains. ``centered`` subtracts
    the across-domain mean at each interval; ``ranked`` replaces each column
    by the domain's rank.
    """
    p = np.asarray(profiles, np.float64)
    if statistic == "mean":
        return p
    if statistic == "centered":
        return p - p.mean(axis=0, keepdims=True)
    if statistic == "ranked":
        order = np.argsort(p, axis=0, kind="stable")
        ranks = np.empty_like(order, dtype=np.float64)
        rows = np.arange(p.shape[0])[:, None]
        ranks[order, np.arange(p.shape[1])[None, :]] = rows
        return ranks
    raise ValueError(f"unknown statistic: {statistic}")


def profile_correlation(a, b, ia, ib) -> np.ndarray:
    """Pearson between each row of ``a`` and each row of ``b`` over matched columns."""
    pa, pb = a[:, np.asarray(ia, np.int64)], b[:, np.asarray(ib, np.int64)]
    za = ((pa - pa.mean(axis=1, keepdims=True))
          / np.maximum(pa.std(axis=1, keepdims=True), 1e-9))
    zb = ((pb - pb.mean(axis=1, keepdims=True))
          / np.maximum(pb.std(axis=1, keepdims=True), 1e-9))
    return (za @ zb.T) / za.shape[1]


def match_domains(a_counts, a_labels, b_counts, b_labels, a_names, b_names, *,
                  statistic: str = "centered", n_perm: int = 200,
                  seed: int = 0, min_intervals: int = 100) -> dict:
    """Which domain of section B is which of section A, on shared intervals.

    The null permutes B's domain labels over its spots and recomputes the same
    statistic, keeping both sections' global structure and destroying only the
    regional assignment. ``p`` is the one-sided fraction of nulls reaching the
    observed best correlation, with the +1 correction.
    """
    a_prof = shaped_profiles(domain_profiles(a_counts, a_labels), statistic)
    b_prof = shaped_profiles(domain_profiles(b_counts, b_labels), statistic)
    ia, ib = interval_map(a_names, b_names)
    if ia.size < int(min_intervals):
        raise ValueError(f"only {ia.size} matched intervals; profiles are "
                         f"not comparable (need {int(min_intervals)})")
    corr = profile_correlation(a_prof, b_prof, ia, ib)
    observed = corr.max(axis=0)
    best = {int(s): int(np.argmax(corr[:, s])) for s in range(corr.shape[1])}
    mutual = {int(s): bool(np.argmax(corr[best[s], :]) == s)
              for s in best}
    rng = np.random.default_rng(seed)
    nulls = np.empty((int(n_perm), corr.shape[1]))
    bl = np.asarray(b_labels, np.int64)
    for i in range(int(n_perm)):
        shuffled = rng.permutation(bl)
        p_prof = shaped_profiles(domain_profiles(b_counts, shuffled), statistic)
        nulls[i] = profile_correlation(p_prof, a_prof, ib, ia).max(axis=1)
    if nulls.size:
        p = {int(s): float((1 + (nulls[:, s] >= observed[s]).sum())
                           / (1 + nulls.shape[0])) for s in best}
        null_median = float(np.median(nulls))
        null_p95 = float(np.quantile(nulls, 0.95))
    else:
        p = {}
        null_median = null_p95 = None
    return {"shared_intervals": int(ia.size), "statistic": statistic,
            "corr": corr, "observed": observed, "best": best, "mutual": mutual,
            "p": p, "null_median": null_median, "null_p95": null_p95}


def rank_agreement(x, y) -> float | None:
    """Spearman correlation of two equal-length vectors, ranks as-is."""
    a = np.asarray(x, np.float64)
    b = np.asarray(y, np.float64)
    if a.size != b.size:
        raise ValueError(f"{a.size} vs {b.size} values")
    if a.size < 3:
        return None
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return None if denom == 0 else float((ra * rb).sum() / denom)


# ------------------------------------------- cross-section registration (2-D)
def _knn(query, ref, k: int = 1):
    """``(distances, indices)`` of each query's k nearest reference points.

    scipy's KD-tree when it is installed (it is an optional dependency of the
    package already); otherwise a chunked brute-force scan, which is what the
    tests use and what keeps the package installable without scipy.
    """
    try:
        from scipy.spatial import cKDTree
    except Exception:  # noqa: BLE001 - absence is a fallback, not an error
        q = np.asarray(query, np.float64)
        r = np.asarray(ref, np.float64)
        dist = np.empty((q.shape[0], k))
        idx = np.empty((q.shape[0], k), np.int64)
        step = max(1, 2_000_000 // max(r.shape[0], 1))
        for start in range(0, q.shape[0], step):
            stop = min(start + step, q.shape[0])
            d = ((q[start:stop, None, :] - r[None, :, :]) ** 2).sum(-1)
            part = np.argpartition(d, k - 1, axis=1)[:, :k]
            pd = np.take_along_axis(d, part, axis=1)
            order = np.argsort(pd, axis=1)
            idx[start:stop] = np.take_along_axis(part, order, axis=1)
            dist[start:stop] = np.sqrt(np.take_along_axis(pd, order, axis=1))
        return dist, idx
    tree = cKDTree(np.asarray(ref, np.float64))
    dist, idx = tree.query(np.asarray(query, np.float64), k=k)
    return np.atleast_2d(dist).reshape(-1, k), np.atleast_2d(idx).reshape(-1, k)


def umeyama(src, dst):
    """Similarity transform minimising ``|| s R src + t - dst ||``."""
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    a, b = src - mu_s, dst - mu_d
    cov = (b.T @ a) / src.shape[0]
    u, d, vt = np.linalg.svd(cov)
    fix = np.eye(src.shape[1])
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        fix[-1, -1] = -1.0
    rotation = u @ fix @ vt
    variance = (a * a).sum() / src.shape[0]
    scale = float(np.trace(np.diag(d) @ fix) / variance)
    return rotation, scale, mu_d - scale * rotation @ mu_s


def initial_fit(src, dst):
    """Centroid / RMS-scale / principal-axis fit, before correspondences exist."""
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    rms_s = float(np.sqrt(((src - mu_s) ** 2).sum(axis=1).mean()))
    rms_d = float(np.sqrt(((dst - mu_d) ** 2).sum(axis=1).mean()))
    scale = rms_d / max(rms_s, 1e-9)
    _u_s, _d_s, vt_s = np.linalg.svd(np.cov((src - mu_s).T))
    _u_d, _d_d, vt_d = np.linalg.svd(np.cov((dst - mu_d).T))
    rotation = vt_d.T @ vt_s
    if np.linalg.det(rotation) < 0:
        rotation = vt_d.T @ np.diag([1.0, -1.0]) @ vt_s
    return rotation, scale, mu_d - scale * rotation @ mu_s


def icp(src, dst, iterations: int = 80, tolerance: float = 1e-6):
    """Iterative closest point under a similarity transform."""
    rotation, scale, shift = initial_fit(src, dst)
    moved = scale * (src @ rotation.T) + shift
    last = np.inf
    for _ in range(int(iterations)):
        dist, index = _knn(moved, dst, k=1)
        dist, index = dist[:, 0], index[:, 0]
        rotation, scale, shift = umeyama(src, dst[index])
        moved = scale * (src @ rotation.T) + shift
        cost = float(np.median(dist))
        if abs(last - cost) < tolerance * max(1.0, cost):
            break
        last = cost
    return rotation, scale, shift, moved


def coherence(labels, coords, k: int = 6) -> float:
    """Fraction of spots agreeing with the majority of their k nearest neighbours."""
    labels = np.asarray(labels)
    _d, index = _knn(coords, coords, k=k + 1)
    neighbours = labels[index[:, 1:]]
    majority = np.empty(labels.size, dtype=labels.dtype)
    for i in range(labels.size):
        values, counts = np.unique(neighbours[i], return_counts=True)
        majority[i] = values[np.argmax(counts)]
    return float((labels == majority).mean())


def register_sections(moving, fixed, labels, *, iterations: int = 80,
                      k: int = 6, n_perm: int = 20, seed: int = 0) -> dict:
    """Move a partition from ``fixed`` onto ``moving`` and say whether it landed.

    A residual is reported in the fixed section's own spot pitches -- a number a
    reader can judge -- and the transferred partition is tested for spatial
    coherence against a permutation null, because a wrong transform still puts
    *a* label on every spot.
    """
    moving = np.asarray(moving, np.float64)[:, :2]
    fixed = np.asarray(fixed, np.float64)[:, :2]
    labels = np.asarray(labels, np.int64).reshape(-1)
    if labels.size != fixed.shape[0]:
        raise ValueError(f"{labels.size} labels for {fixed.shape[0]} fixed spots")
    dist, _ = _knn(fixed, fixed, k=2)
    pitch = float(np.median(dist[:, 1]))
    rotation, scale, shift, moved = icp(moving, fixed, iterations=iterations)
    _dist, index = _knn(moved, fixed, k=1)
    residual = _dist[:, 0]
    transferred = labels[index[:, 0]]
    owner = coherence(transferred, moving, k=k)
    rng = np.random.default_rng(seed)
    null = float(np.mean([coherence(rng.permutation(transferred), moving, k=k)
                          for _ in range(int(n_perm))]))
    numbers = {
        "fixed_nn_median": pitch,
        "scale": float(scale),
        "rotation_deg": float(np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))),
        "residual_median": float(np.median(residual)),
        "residual_p90": float(np.quantile(residual, 0.9)),
        "residual_in_pitches": float(np.median(residual) / pitch),
        "coherence": owner,
        "coherence_null": null,
        "moving_spots": int(moving.shape[0]),
        "fixed_spots": int(fixed.shape[0]),
    }
    sized = np.bincount(transferred).astype(np.int64)
    numbers["spots_by_domain"] = {str(i): int(n)
                                  for i, n in enumerate(sized) if n}
    landed = (numbers["residual_in_pitches"] < 0.5
              and owner > null + 0.1)
    return {"numbers": numbers, "transferred": transferred,
            "residual": residual, "rotation": rotation, "scale": scale,
            "shift": shift, "landed": bool(landed)}
