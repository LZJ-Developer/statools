"""The multislice adaptive depth gate: one stage per module.

The design notes (``_notes``), the small numpy maths and the tail-excess
estimator (``_stats``), the degree null and its per-slice summary (``_gate``),
sector geometry, coverage and protection (``_geometry``), the coherence gain
and the microgain budget (``_gain``), and the gate's state object with its
entry points (``_adaptive``). The former module-level names remain importable
from here.
"""
from statools.kernels.seareg_gate._adaptive import AdaptiveDepthGate
from statools.kernels.seareg_gate._gain import (
    allocate_displacement_budget,
    compute_coherence_gain,
    local_quality,
)
from statools.kernels.seareg_gate._gate import (
    _gate_by_slice,
    _gate_summary,
    _slice_median_normalize,
    initialize_adaptive_gate,
    refresh_adaptive_gate,
)
from statools.kernels.seareg_gate._geometry import (
    _edges,
    _sector,
    compute_protection,
    compute_selective_geometry,
    gain_from_messages,
    spatial_coverage,
)
from statools.kernels.seareg_gate._notes import EPS, GAIN_NAMES, GEOMETRY_NAMES, MICRO_NAMES
from statools.kernels.seareg_gate._stats import (
    _bincount_rows,
    _normalize,
    _pava,
    _row_mean,
    tail_excess_gate,
)

__all__ = [
    "EPS",
    "GAIN_NAMES",
    "GEOMETRY_NAMES",
    "MICRO_NAMES",
    "AdaptiveDepthGate",
    "_bincount_rows",
    "_edges",
    "_gate_by_slice",
    "_gate_summary",
    "_normalize",
    "_pava",
    "_row_mean",
    "_sector",
    "_slice_median_normalize",
    "allocate_displacement_budget",
    "compute_coherence_gain",
    "compute_protection",
    "compute_selective_geometry",
    "gain_from_messages",
    "initialize_adaptive_gate",
    "local_quality",
    "refresh_adaptive_gate",
    "spatial_coverage",
    "tail_excess_gate",
]
