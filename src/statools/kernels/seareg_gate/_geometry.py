"""Sector geometry, coverage and boundary protection (moved verbatim)."""
import math

import numpy as np

from statools.kernels.seareg_gate._notes import EPS
from statools.kernels.seareg_gate._stats import _bincount_rows, _normalize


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
