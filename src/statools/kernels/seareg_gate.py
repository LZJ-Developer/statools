"""The multislice adaptive depth gate, in numpy, away from torch.

A transcription of ``seareg/multislice/{gate,geometry,protection,coherence,
microgain}.py``. Everything here is *detached* evidence: it is recomputed on
the host at the first epoch and then every 50, and the training step only ever
reads the per-spot coefficients it leaves behind (a receiver coefficient, a
protected boundary, a coherence gain, and the 3% microgain budget).

The pieces, in the order the model calls them:

* ``initialize_gate`` -- a within-slice degree null: how roundabout is each
  spot's spot-peak degree compared with its neighbours, against
  ``n_permutations`` permutations of that same degree vector. The tail-excess
  estimator turns the two score distributions into a probability.
* ``refresh_gate`` -- the same test on the message the first layer actually
  sends (``P1``) instead of the degree, every 50 epochs.
* ``selective_geometry`` -- sector means around each spot: a boundary score,
  and the subset of spots whose eight cardinal sectors are all populated.
* ``protection`` -- cross-boundary risk: how much of each spot's correction
  points across its own boundary, from the sign of the cosine against the
  dominant normal.
* ``coherence`` -- how much of the clean neighbour message each spot can take
  in before the receiver runs out of room.
* ``microgain`` -- the fixed 3% displacement budget, quality-weighted.

Transcribed rather than imported: the package is read-only reference, and the
port has to run without torch. Each function keeps the upstream name and the
upstream argument order so the two can be compared line by line.
"""
import math

import numpy as np

EPS = 1e-8

GEOMETRY_NAMES = ("boundary", "valid_coverage", "edge_keys", "edge_sectors",
                  "edge_active")
GAIN_NAMES = ("local_delta", "capacity", "displacement_norm", "eligible",
              "consensus", "effective_delta")
MICRO_NAMES = ("quality", "outlier", "alignment", "valid", "center_distance",
               "background_residual", "capacity", "extra", "local_budget",
               "allocated_budget")


# --------------------------------------------------------------- small maths
def _normalize(x, eps=EPS):
    """``F.normalize(x, dim=1, eps)``: divide by the row norm, floored."""
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, eps)


def _bincount_rows(rows, n, values=None, k=None):
    """``index_add_`` of a (E,) or (E, k) array into n rows."""
    if values is None:
        return np.bincount(rows, minlength=n).astype(np.float64)
    values = np.asarray(values, np.float64)
    if values.ndim == 1:
        return np.bincount(rows, weights=values, minlength=n)
    k = values.shape[1] if k is None else int(k)
    out = np.empty((n, k))
    for j in range(k):
        out[:, j] = np.bincount(rows, weights=values[:, j], minlength=n)
    return out


def _row_mean(a, values, source_weight=None):
    """``gate.py:_spatial_row_mean``: weighted neighbour mean, per row."""
    n = a.shape[0]
    w = np.ones(n) if source_weight is None else np.asarray(source_weight, float)
    num = a @ (values * w[:, None])
    den = a @ w[:, None]
    return num / np.maximum(den, EPS)


def _pava(y):
    """Non-decreasing isotonic regression of ``y``, unit weights.

    Pool-adjacent-violators, the same fit ``sklearn.isotonic.IsotonicRegression(
    increasing=True, y_min=0, y_max=1).fit_transform`` produces for one
    ordered sequence: every violation is pooled with its left block, and the
    pooled value is the block mean.
    """
    y = np.asarray(y, np.float64)
    n = y.size
    if n == 0:
        return y
    values = np.empty(n)
    weights = np.empty(n)
    end = np.empty(n, np.int64)        # index of each block's last element
    blocks = 0
    for i in range(n):
        values[blocks] = y[i]
        weights[blocks] = 1.0
        end[blocks] = i
        blocks += 1
        while blocks > 1 and values[blocks - 2] > values[blocks - 1]:
            w = weights[blocks - 2] + weights[blocks - 1]
            values[blocks - 2] = ((values[blocks - 2] * weights[blocks - 2]
                                   + values[blocks - 1] * weights[blocks - 1]) / w)
            weights[blocks - 2] = w
            end[blocks - 2] = end[blocks - 1]
            blocks -= 1
    out = np.empty(n)
    start = 0
    for b in range(blocks):
        out[start:end[b] + 1] = values[b]
        start = end[b] + 1
    return np.clip(out, 0.0, 1.0)


def tail_excess_gate(observed, null):
    """``gate.py:_tail_excess_gate``: monotone non-null probability, no cutoff."""
    observed = np.asarray(observed, np.float64)
    null = np.asarray(null, np.float64).ravel()
    so = np.sort(observed)
    sn = np.sort(null)
    observed_tail = (observed.size - np.searchsorted(so, observed, "left")) / observed.size
    null_tail = (null.size - np.searchsorted(sn, observed, "left")) / null.size
    raw = np.clip(1.0 - null_tail / np.maximum(observed_tail, 1.0 / observed.size), 0.0, 1.0)
    order = np.argsort(observed, kind="stable")
    result = np.empty_like(observed)
    result[order] = _pava(raw[order])
    return result


def _slice_median_normalize(values, codes):
    """``_normalize_within_slices``: per-slice division by the median."""
    out = np.empty_like(values, dtype=np.float64)
    for code in np.unique(codes):
        selected = codes == code
        scale = np.maximum(np.median(values[selected], axis=0), 1e-8)
        out[selected] = values[selected] / scale
    return out


def _gate_by_slice(gate, codes):
    """``_gate_summary_by_slice``: the share of spots above each threshold."""
    rows = {}
    for code in np.unique(codes):
        g = gate[codes == code]
        rows[int(code)] = {
            "mean": float(g.mean()), "nonzero_fraction": float((g > 1e-12).mean()),
            "full_fraction": float((g >= 1 - 1e-7).mean()),
            "ge_0p25_fraction": float((g >= 0.25).mean()),
            "ge_0p50_fraction": float((g >= 0.50).mean()),
            "ge_0p75_fraction": float((g >= 0.75).mean())}
    return rows


def _gate_summary(gate):
    return {"mean": float(gate.mean()),
                "nonzero_fraction": float((gate > 1e-12).mean()),
                "full_fraction": float((gate >= 1 - 1e-7).mean()),
                "ge_0p25_fraction": float((gate >= 0.25).mean()),
                "ge_0p50_fraction": float((gate >= 0.50).mean()),
                "ge_0p75_fraction": float((gate >= 0.75).mean())}


# --------------------------------------------------------------------- gate
def initialize_adaptive_gate(degree, spatial, codes, n_permutations, seed):
    """``GateBackbone.initialize_adaptive_gate``: the degree null, per slice.

    The generator is re-seeded inside each slice, which is what the upstream
    single-slice experiments did; the null is the same vector permuted, so this
    is a test of whether the spatial arrangement of degree is unusual.
    """
    if n_permutations < 2:
        raise ValueError("adaptive gate needs at least two permutations")
    codes = np.asarray(codes, np.int64)
    log_degree = np.log2(np.asarray(degree, np.float64) + 1.0)
    observed = np.abs(log_degree - _row_mean(spatial, log_degree[:, None]).ravel())
    observed = _slice_median_normalize(observed, codes)
    permuted = np.empty((log_degree.size, int(n_permutations)), np.float64)
    for code in np.unique(codes):
        selected = codes == code
        rng = np.random.default_rng(int(seed))
        base = log_degree[selected]
        permuted[selected] = np.column_stack(
            [rng.permutation(base) for _ in range(int(n_permutations))])
    null = np.abs(permuted - _row_mean(spatial, permuted))
    null = _slice_median_normalize(null, codes)
    gate = np.empty_like(observed)
    for code in np.unique(codes):
        selected = codes == code
        gate[selected] = tail_excess_gate(observed[selected], null[selected])
    return {"gate": gate, "degree_observed": observed, "degree_null": null,
                "summary": _gate_summary(gate), "by_slice": _gate_by_slice(gate, codes)}


def refresh_adaptive_gate(spot_rows, peak_rows, spatial, codes,
                          degree_observed, degree_null):
    """``refresh_adaptive_gate``: the same tail-excess test on the P1 message."""
    p1 = spot_rows
    neighbour = _row_mean(spatial, p1)
    message = np.linalg.norm(_normalize(p1) - _normalize(neighbour), axis=1)
    message = _slice_median_normalize(message, codes)
    observed = message * degree_observed
    null = message[:, None] * degree_null
    gate = np.empty_like(observed)
    for code in np.unique(codes):
        selected = codes == code
        gate[selected] = tail_excess_gate(observed[selected], null[selected])
    return {"gate": gate, "summary": _gate_summary(gate),
                "by_slice": _gate_by_slice(gate, codes)}


# ----------------------------------------------------------------- geometry
def _edges(spatial):
    """The coalesced edge list of a scipy sparse matrix: row=destination."""
    coo = spatial.tocoo()
    order = np.lexsort((coo.col, coo.row))
    return coo.row[order].astype(np.int64), coo.col[order].astype(np.int64), \
        coo.data[order].astype(np.float64)


def _sector(delta):
    """``gate.py``: the 8-way compass sector of each edge, 45-degree buckets."""
    angle = np.arctan2(delta[:, 1], delta[:, 0])
    return np.floor((angle + math.pi / 8) / (math.pi / 4)).astype(np.int64) % 8


def spatial_coverage(coordinates, spatial, codes):
    """``geometry.py:spatial_coverage_report``: cardinal and sector coverage."""
    xy = np.asarray(coordinates, np.float64)
    row, col, weights = _edges(spatial)
    n = xy.shape[0]
    if ((codes[row] != codes[col]) & (weights > 0)).any():
        raise ValueError("cross-slice spatial edge")
    delta = xy[col] - xy[row]
    active = (row != col) & (weights > 0) & ((delta ** 2).sum(1) > EPS)
    sector = _sector(delta)
    mass = _bincount_rows(row * 8 + sector, n * 8, weights * active).reshape(n, 8)
    cardinal = (((np.abs(delta).sum(1) - 1).__abs__() < 1e-6)
                & (np.abs(delta).min(1) < 1e-6) & active)
    direction = np.where(np.abs(delta[:, 0]) > np.abs(delta[:, 1]),
                         np.where(delta[:, 0] > 0, 0, 2),
                         np.where(delta[:, 1] > 0, 1, 3))
    cmass = _bincount_rows(row * 4 + direction, n * 4, weights * cardinal).reshape(n, 4)
    eight = (mass > EPS).all(1)
    four = (cmass > EPS).all(1)
    rows = []
    for code in np.unique(codes).tolist():
        selected = codes == code
        count = int(selected.sum())
        e = int(eight[selected].sum())
        c = int(four[selected].sum())
        rows.append({"slice_code": int(code), "spots": count, "eight_sector_covered": e,
                         "eight_sector_fraction": e / count, "cardinal_covered": c,
                         "cardinal_fraction": c / count})
    return {"total_spots": n, "per_slice": rows, "unit_cardinal_distance": 1.0,
                "cardinal_tolerance": 1e-6}


def compute_selective_geometry(features, coordinates, spatial, gate):
    """``geometry.py:compute_selective_geometry``: boundary and coverage."""
    z = _normalize(np.asarray(features, np.float64))
    xy = np.asarray(coordinates, np.float64)
    g = np.asarray(gate, np.float64)
    n, dim = z.shape
    if (g < 0).any() or (g > 1).any():
        raise ValueError("invalid gate weight")
    row, col, w = _edges(spatial)
    delta = xy[col] - xy[row]
    active = (row != col) & (w > 0) & ((delta ** 2).sum(1) > EPS)
    sector = _sector(delta)
    bucket = row * 8 + sector
    weight = w * active
    mass = _bincount_rows(bucket, n * 8, weight).reshape(n, 8)
    floored = np.maximum(mass, EPS)[:, :, None]
    means = _bincount_rows(bucket, n * 8, z[col] * weight[:, None]).reshape(n, 8, dim) / floored
    distances = _bincount_rows(bucket, n * 8, np.linalg.norm(z[row] - z[col], axis=1) * weight
                               ).reshape(n, 8) / np.maximum(mass, EPS)
    dispersion = _bincount_rows(bucket, n * 8,
                                np.linalg.norm(z[col] - means[row, sector], axis=1) * weight
                                ).reshape(n, 8) / np.maximum(mass, EPS)
    halves = (np.arange(8)[:, None] + np.arange(4)[None, :]) % 8
    half_mean = means[:, halves].mean(2)
    half_d = distances[:, halves].mean(2)
    half_sigma = (dispersion[:, halves]
                  + np.linalg.norm(means[:, halves] - half_mean[:, :, None, :], axis=3)).mean(2)
    opposite_d = np.roll(half_d, -4, axis=1)
    opposite_sigma = np.roll(half_sigma, -4, axis=1)
    boundary = np.clip(np.maximum(opposite_d - half_d, 0)
                       / np.maximum(opposite_d + half_d + half_sigma + opposite_sigma, EPS),
                       0, 1).max(1)
    donor_mass = _bincount_rows(row, n, w * (1 - g[col]))
    valid = (mass > EPS).all(1) & (donor_mass > EPS)
    boundary = np.where(valid, boundary, 0.0)
    return {"boundary": boundary, "valid_coverage": valid,
                "edge_keys": row * n + col, "edge_sectors": sector, "edge_active": active}


def compute_protection(h, spatial, gate, geometry, codes):
    """``protection.py:compute_protection``: boundary risk and displacement."""
    h = np.asarray(h, np.float64)
    g = np.asarray(gate, np.float64)
    p_boundary = np.asarray(geometry["boundary"], np.float64)
    valid = np.asarray(geometry["valid_coverage"], bool)
    n, dim = h.shape
    row, col, w = _edges(spatial)
    if not np.array_equal(row * n + col, geometry["edge_keys"]):
        raise ValueError("protection graph/axis mismatch")
    if ((codes[row] != codes[col]) & (w > 0)).any():
        raise ValueError("cross-slice spatial edge")
    sector = geometry["edge_sectors"]
    active = geometry["edge_active"]
    bucket = row * 8 + sector
    weights = w * active
    mass = _bincount_rows(bucket, n * 8, weights).reshape(n, 8)
    floored = np.maximum(mass, EPS)[:, :, None]
    z = _normalize(h)
    means = _bincount_rows(bucket, n * 8, z[col] * weights[:, None]).reshape(n, 8, dim) / floored
    distances = _bincount_rows(bucket, n * 8, np.linalg.norm(z[row] - z[col], axis=1) * weights
                               ).reshape(n, 8) / np.maximum(mass, EPS)
    dispersion = _bincount_rows(bucket, n * 8,
                                np.linalg.norm(z[col] - means[row, sector], axis=1) * weights
                                ).reshape(n, 8) / np.maximum(mass, EPS)
    donor = 1 - g
    den = spatial @ donor[:, None]
    clean = (spatial @ (h * donor[:, None])) / np.maximum(den, EPS)
    correction = clean - h
    displacement = np.linalg.norm(correction, axis=1)
    halves = (np.arange(8)[:, None] + np.arange(4)[None, :]) % 8
    half_mean = means[:, halves].mean(2)
    half_d = distances[:, halves].mean(2)
    half_sigma = (dispersion[:, halves]
                  + np.linalg.norm(means[:, halves] - half_mean[:, :, None, :], axis=3)).mean(2)
    contrast = (np.maximum(np.roll(half_d, -4, axis=1) - half_d, 0)
                / np.maximum(np.roll(half_d, -4, axis=1) + half_d + half_sigma
                             + np.roll(half_sigma, -4, axis=1), EPS))
    raw_mean = _bincount_rows(bucket, n * 8, h[col] * weights[:, None]).reshape(n, 8, dim) \
        / np.maximum(mass, EPS)[:, :, None]
    raw_mean = raw_mean[:, halves].mean(2)
    normals = np.roll(raw_mean, -4, axis=1) - raw_mean
    vnorm = np.linalg.norm(correction, axis=1)
    nnorm = np.linalg.norm(normals, axis=2)
    nonzero = (vnorm[:, None] > EPS) & (nnorm > EPS)
    denominator = np.where(nonzero, vnorm[:, None] * nnorm, 1.0)
    cosine = np.clip((correction[:, None, :] * normals).sum(2) / denominator, -1, 1)
    cosine = np.where(nonzero, cosine, 0.0)
    tied = contrast == contrast.max(1, keepdims=True)
    risk = np.where(valid, (np.maximum(cosine, 0) * tied).sum(1) / np.maximum(tied.sum(1), 1), 0.0)
    effective = np.where(valid, p_boundary * risk, 0.0)
    if (effective < 0).any() or (effective > p_boundary + 1e-7).any():
        raise ValueError("effective protection outside original bounds")
    return {"effective_P": effective, "risk": risk, "displacement_norm": displacement}


# -------------------------------------------------------------------- gain
def gain_from_messages(h, clean, uniform, gate, protection, valid, codes):
    """``coherence.py:gain_from_messages``: how much each spot may move."""
    h.shape[0]
    norm = np.linalg.norm(clean - h, axis=1)
    shift = np.linalg.norm(uniform - clean, axis=1)
    base = gate * (1 - protection)
    ceiling = 1 - protection
    eligible = valid & (norm > EPS)
    capacity = np.where(eligible, np.maximum(np.minimum(base, ceiling - base), 0), 0.0)
    local = np.minimum(capacity, base * shift / np.maximum(norm, EPS))
    local = np.where(eligible, local, 0.0)
    alpha = np.zeros(len(np.unique(codes)))
    uniform_delta = np.zeros_like(base)
    for code in np.unique(codes):
        mask = codes == code
        target = (local[mask] * norm[mask]).sum()
        den = (capacity[mask] * norm[mask]).sum()
        coefficient = float(np.clip(target / den, 0, 1)) if den > EPS else 0.0
        alpha[code] = coefficient
        uniform_delta[mask] = coefficient * capacity[mask]
        matched = (uniform_delta[mask] * norm[mask]).sum()
        if not np.isclose(target, matched, atol=2e-6, rtol=2e-5):
            raise ValueError("gain displacement matching failed")
    return {"local_delta": local, "slice_delta": uniform_delta, "capacity": capacity,
                "displacement_norm": norm, "donor_shift_norm": shift, "alpha": alpha,
                "eligible": eligible}


def compute_coherence_gain(h, spatial, gate, protection, valid, codes):
    """``coherence.py:compute_coherence_gain``: gain times neighbour consensus."""
    n = h.shape[0]
    donor = 1 - gate
    den = spatial @ donor[:, None]
    clean = (spatial @ (h * donor[:, None])) / np.maximum(den, EPS)
    mass = spatial @ np.ones((n, 1))
    uniform = (spatial @ h) / np.maximum(mass, EPS)
    gain = gain_from_messages(h, clean, uniform, gate, protection,
                              valid & (den[:, 0] > EPS) & (mass[:, 0] > EPS), codes)
    denominator = den[:, 0]
    clean = (spatial @ (h * donor[:, None])) / np.maximum(denominator, EPS)[:, None]
    v = clean - h
    norm = np.linalg.norm(v, axis=1)
    row, col, values = _edges(spatial)
    diff = h[col] - h[row]
    edge_norm = np.linalg.norm(diff, axis=1)
    unit = diff / np.maximum(edge_norm, EPS)[:, None]
    unit = np.where((edge_norm > EPS)[:, None], unit, 0.0)
    weight = values * (1 - gate[col]) / np.maximum(denominator[row], EPS)
    mean = _bincount_rows(row, n, unit * weight[:, None], k=unit.shape[1])
    direction = v / np.maximum(norm, EPS)[:, None]
    consensus = np.clip((mean * direction).sum(1), 0, 1)
    eligible = gain["eligible"] & (denominator > EPS) & (norm > EPS)
    consensus = np.where(eligible, consensus, 0.0)
    gain["consensus"] = consensus
    gain["effective_delta"] = np.where(eligible, gain["local_delta"], 0.0) * consensus
    return gain


# ------------------------------------------------------------------ microgain
def local_quality(features, coordinates, spatial, clean, coherence_valid, codes):
    """``microgain.py:local_quality``: four-cardinal evidence for a displacement."""
    h = np.asarray(features, np.float64)
    xy = np.asarray(coordinates, np.float64)
    c = np.asarray(clean, np.float64)
    n, dim = h.shape
    row, col, weights = _edges(spatial)
    if ((codes[row] != codes[col]) & (weights > 0)).any():
        raise ValueError("cross-slice spatial edge")
    delta = xy[col] - xy[row]
    cardinal = ((np.abs(delta).sum(1) - 1).__abs__() < 1e-6) & (np.abs(delta).min(1) < 1e-6)
    feature_ok = np.linalg.norm(h, axis=1) > EPS
    active = cardinal & (row != col) & (weights > 0) & feature_ok[row] & feature_ok[col]
    row, col, delta, weights = row[active], col[active], delta[active], weights[active]
    sector = np.where(np.abs(delta[:, 0]) > np.abs(delta[:, 1]),
                      np.where(delta[:, 0] > 0, 0, 2),
                      np.where(delta[:, 1] > 0, 1, 3))
    bucket = row * 4 + sector
    mass = _bincount_rows(bucket, n * 4, weights).reshape(n, 4)
    floored = np.maximum(mass, EPS)[:, :, None]
    z = _normalize(h)
    means = _bincount_rows(bucket, n * 4, z[col] * weights[:, None]).reshape(n, 4, dim) / floored
    raw_means = _bincount_rows(bucket, n * 4, h[col] * weights[:, None]).reshape(n, 4, dim) / floored
    spread = np.linalg.norm(z[col] - means[row, sector], axis=1)
    sigma = _bincount_rows(bucket, n * 4, spread * weights).reshape(n, 4) / np.maximum(mass, EPS)
    mean = means.mean(1)
    d = np.linalg.norm(z - mean, axis=1)
    leave_one_out = (means.sum(1)[:, None, :] - means) / 3
    residual = (np.linalg.norm(means - leave_one_out, axis=2) + sigma).max(1)
    outlier = np.where(d + residual > EPS,
                       np.maximum(d - residual, 0) / np.maximum(d + residual, EPS), 0.0)
    outlier = np.clip(outlier, 0, 1)
    v = c - h
    u = raw_means.mean(1) - h
    vnorm = np.linalg.norm(v, axis=1)
    unorm = np.linalg.norm(u, axis=1)
    alignment = np.clip((_normalize(v) * _normalize(u)).sum(1), 0, 1)
    alignment = np.where((vnorm > EPS) & (unorm > EPS), alignment, 0.0)
    valid = ((mass > EPS).all(1) & feature_ok & np.asarray(coherence_valid, bool)
             & (vnorm > EPS))
    quality = np.where(valid, outlier * alignment, 0.0)
    return {"quality": quality, "outlier": outlier, "alignment": alignment, "valid": valid,
                "center_distance": d, "background_residual": residual}


def allocate_displacement_budget(capacity, quality, displacement_norm, valid, codes):
    """``microgain.py:allocate_displacement_budget``: the fixed 3% budget."""
    cap = np.asarray(capacity, np.float64)
    q = np.asarray(quality, np.float64)
    norm = np.asarray(displacement_norm, np.float64)
    mask = np.asarray(valid, bool) & (norm > EPS)
    if (cap < 0).any() or (cap > 1 + 1e-7).any() or (q < 0).any() or (q > 1 + 1e-7).any():
        raise ValueError("invalid microgain allocation")
    local_budget = 0.03 * cap * q * mask
    matched = np.zeros_like(cap)
    alpha = np.zeros(len(np.unique(codes)))
    for code in np.unique(codes):
        rows = codes == code
        denominator = (cap[rows] * norm[rows] * mask[rows]).sum()
        if denominator > 0:
            alpha[code] = float(np.clip((local_budget[rows] * norm[rows]).sum()
                                        / denominator, 0, 0.03))
            matched[rows] = alpha[code] * cap[rows] * mask[rows]
    return {"local_budget": local_budget, "allocated_budget": matched, "alpha": alpha}


# --------------------------------------------------------------------- the gate
class AdaptiveDepthGate:
    """The gate's state and its two entry points: initialize, refresh every 50.

    ``refresh`` mirrors ``model.refresh_selective_geometry``: it evaluates on
    the *first-layer message* ``P1 = (A [E_s; E_p])[:n_spot]``, which is why it
    needs the model's current embeddings and the unweighted full graph.
    """

    def __init__(self, degree, coordinates, slice_codes, n_permutations=1000,
                 seed=1234):
        self.degree = np.asarray(degree, np.float64)
        self.coordinates = np.asarray(coordinates, np.float64)
        self.codes = np.asarray(slice_codes, np.int64)
        self.n_permutations, self.seed = int(n_permutations), int(seed)
        self.gate_epoch = -1
        self.state = {}

    def initialize(self, spatial):
        """The degree null; data only, no embedding involved."""
        result = initialize_adaptive_gate(self.degree, spatial, self.codes,
                                          self.n_permutations, self.seed)
        self.state.update(gate=result["gate"],
                          degree_observed=result["degree_observed"],
                          degree_null=result["degree_null"],
                          valid_coverage=spatial_coverage(self.coordinates, spatial,
                                                          self.codes))
        self.gate_epoch = 0
        self.geometry_epoch = -1
        return result["summary"]

    def refresh_gate(self, spot_rows, spatial):
        """The message-based gate; the model calls this before geometry."""
        result = refresh_adaptive_gate(spot_rows, None, spatial, self.codes,
                                       self.state["degree_observed"],
                                       self.state["degree_null"])
        self.state["gate"] = result["gate"]
        return result["summary"]

    def refresh(self, h, spatial):
        """All four evidence layers for the current gate and first-layer messages."""
        g = self.state["gate"]
        geo = compute_selective_geometry(h, self.coordinates, spatial, g)
        protection = compute_protection(h, spatial, g, geo, self.codes)
        gain = compute_coherence_gain(h, spatial, g, protection["effective_P"],
                                      geo["valid_coverage"], self.codes)
        donor = 1 - g
        den = (spatial @ donor[:, None])[:, 0]
        clean = (spatial @ (h * donor[:, None])) / np.maximum(den, EPS)[:, None]
        valid = geo["valid_coverage"] & gain["eligible"] & (den > EPS)
        evidence = local_quality(h, self.coordinates, spatial, clean, valid, self.codes)
        capacity = np.maximum(1 - protection["effective_P"]
                              - (g * (1 - protection["effective_P"]) + gain["effective_delta"]), 0)
        allocation = allocate_displacement_budget(capacity, evidence["quality"],
                                                  gain["displacement_norm"],
                                                  evidence["valid"], self.codes)
        self.state.update(geo)
        self.state.update(protection)
        self.state.update(gain)
        self.state.update(evidence)
        self.state.update(allocation)
        self.state.update(capacity=capacity, extra=allocation["allocated_budget"])
        self.state["micro_alpha"] = allocation["alpha"]
        self.validate()
        return self.summary()

    def coefficients(self):
        """What the forward pass reads: the receiver coefficient and its inputs."""
        s = self.state
        g = s["gate"]
        s["effective_P"]
        valid = s["valid_coverage"]
        receiver = np.where(valid, g * (1 - s["boundary"]), g)
        delta = np.where(valid, s["effective_delta"], 0.0)
        extra = np.where(valid & s["valid"], s["extra"], 0.0)
        return {"gate": g, "donor": 1 - g, "receiver": receiver, "delta": delta, "extra": extra,
                    "coefficient": receiver + delta + extra}

    def summary(self):
        s = self.state
        g = s["gate"]
        return {"gate_mean": float(g.mean()),
                    "valid_coverage_fraction": float(np.asarray(s["valid_coverage"]).mean()),
                    "boundary_mean": float(s["boundary"].mean()),
                    "receiver_gate_mean": float((g * (1 - s["effective_P"])
                                              + s["effective_delta"] + s["extra"]).mean()),
                    "micro_alpha": [float(a) for a in s["micro_alpha"]],
                    "by_slice": _gate_by_slice(g, self.codes)}

    def validate(self):
        """The model's own invariants (``_validate_adaptive_gate_state``)."""
        s = self.state
        g, p = s["gate"], s["effective_P"]
        quality = np.where(s["valid"], s["outlier"] * s["alignment"], 0.0)
        if not np.allclose(quality, s["quality"], atol=2e-6, rtol=2e-5):
            raise ValueError("micro quality mismatch")
        capacity = np.maximum(1 - p - (g * (1 - p) + s["effective_delta"]), 0)
        if not np.allclose(capacity, s["capacity"], atol=2e-6, rtol=2e-5):
            raise ValueError("micro capacity mismatch")
        again = allocate_displacement_budget(s["capacity"], s["quality"],
                                            s["displacement_norm"], s["valid"], self.codes)
        for name in ("local_budget", "allocated_budget", "alpha"):
            if not np.array_equal(again[name], s[name]):
                raise ValueError("micro allocation mismatch: " + name)
        if not np.array_equal(again["allocated_budget"], s["extra"]):
            raise ValueError("micro extra mismatch")
        if (g * (1 - p) + s["effective_delta"] + s["extra"] > 1 - p + 1e-7).any():
            raise ValueError("receiver exceeds protection ceiling")
        if not np.array_equal(s["effective_delta"], s["local_delta"] * s["consensus"]):
            raise ValueError("coherence gain mismatch")
