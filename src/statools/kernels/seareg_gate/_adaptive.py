"""The gate's state object and its entry points (moved verbatim)."""
import numpy as np

from statools.kernels.seareg_gate._gain import (
    allocate_displacement_budget,
    compute_coherence_gain,
    local_quality,
)
from statools.kernels.seareg_gate._gate import (
    _gate_by_slice,
    initialize_adaptive_gate,
    refresh_adaptive_gate,
)
from statools.kernels.seareg_gate._geometry import (
    compute_protection,
    compute_selective_geometry,
    spatial_coverage,
)
from statools.kernels.seareg_gate._notes import EPS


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
