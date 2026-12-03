"""Coherence gain and the quality-weighted microgain budget (moved verbatim)."""
import numpy as np

from statools.kernels.seareg_gate._geometry import _edges, gain_from_messages
from statools.kernels.seareg_gate._notes import EPS
from statools.kernels.seareg_gate._stats import _bincount_rows, _normalize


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
