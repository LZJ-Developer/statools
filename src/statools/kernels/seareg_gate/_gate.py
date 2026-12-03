"""The degree null and its per-slice summary (moved verbatim)."""
import numpy as np

from statools.kernels.seareg_gate._stats import (
    _normalize,
    _row_mean,
    tail_excess_gate,
)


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
