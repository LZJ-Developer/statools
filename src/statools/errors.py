"""Structured failures: an agent gets a code, a cause and a next step.

A traceback is not a tool result. Every failure this package raises is a
``ToolError`` whose ``code`` comes from the contract declared in this module,
so a caller that has seen ``too_few_spots`` from one tool recognises it from
another.

The evidence for doing this at all: feedback that names the violated property
and an admissible alternative roughly doubles an agent's repair rate, while a
stack trace gives it nothing to act on. The codes are therefore part of the
public contract, not an implementation detail.

This module owns that contract. A code is declared here in the same change
that raises it, and ``tests/check_codes.py`` parses ``src/statools/`` and fails
if the declaration and the source disagree in either direction. ``RESERVED``
is the declared exception list -- codes kept for tools this package does not
expose yet -- and the check fails if one of them starts being raised.
"""
from __future__ import annotations

# Codes raised somewhere in ``src/statools`` today. Adding a failure means
# adding its code here first: ``ToolError`` refuses unknown codes, so a typo
# cannot become a new contract by accident, and the check fails if this list
# and the source disagree.
RAISED = frozenset({
    # spatial input and graph
    "missing_spatial", "too_few_spots", "empty_graph", "missing_reference",
    "too_few_shared_genes", "missing_source", "nonfinite_embedding",
    "implausible_radius", "coordinate_frame_mismatch",
    # experiment and data type
    "invalid_experiment", "invalid_data_type", "incompatible_experiment",
    # HVG selection
    "too_few_hvgs", "too_few_features", "hvg_failed",
    # labels, clustering and markers
    "missing_labels_key", "invalid_clustering_method",
    "unknown_clustering_engine", "missing_prior",
    "no_markers", "invalid_marker_alpha",
    # model inputs the entry point cannot run without
    "missing_vgg16_weights", "missing_velocity_layers",
    # STAVAG: the time axis and its modules
    "missing_temporal_key", "temporal_axis_constant", "no_module_genes",
    "gene_modules_failed", "no_dvgs", "no_tvgs", "invalid_num_perm",
    # SEAREG: the peak axis is the model's second axis, so "no peaks
    # survived", "the names are not genomic intervals" and "motifs do not sit
    # on this peak axis" are its own failures, not a gene-matrix one.
    "no_open_peaks", "invalid_peak_names", "motif_peak_mismatch",
    # SEAREG multislice: the section column is the gate's membership input
    "missing_slice_key", "one_slice", "unsupported_input",
    # optional engines, raised when the extra is not installed
    "knn_unavailable", "lsi_unavailable",
})

# Reserved for the tools this package does not expose yet. They are kept from
# the original contract so a code a caller has already seen elsewhere keeps its
# meaning. ``tests/check_codes.py`` treats this as a declared exception list: a
# reserved code that starts being raised fails the check until it moves to
# ``RAISED``.
RESERVED = frozenset({
    # STAGE / experiment recovery
    "data_type_not_supported", "recovery_split_missing",
    "high_resolution_requires_ot", "invalid_resolution", "invalid_ot",
    "invalid_spatial_model",
    # STAligner / STACAME alignment
    "missing_reference_labels", "degenerate_reference_labels",
    "reference_missing_barcodes", "missing_image",
    # STAMAPPER
    "missing_predictions",
    # STASCAN
    "missing_prior_files",
    # STAVELO / velocity
    "non_finite_velocity", "scvelo_unavailable",
    "scvelo_incompatible", "empty_velocity_graph",
    "velocity_pseudotime_missing", "velocity_embedding_shape",
    "missing_gene_embedding", "missing_layer",
    # imputation
    "imputation_shape_mismatch", "nonfinite_imputation",
})

# The whole contract the constructor enforces: raised today plus reserved.
CODES = RAISED | RESERVED


class ToolError(Exception):
    """A failure with a stable code, a cause, and an actionable next step.

    ``retry_with`` is the repair: the parameter values that would be admissible
    given what the tool measured. It is what turns "it failed" into "try this".
    """

    def __init__(self, code: str, message: str, *, fix: str = "",
                 retry_with: dict | None = None):
        if code not in CODES:
            raise ValueError(f"unknown failure code {code!r}; add it to CODES")
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.fix = fix
        self.retry_with = dict(retry_with or {})

    def as_dict(self) -> dict:
        return {"error": self.code, "message": self.message,
                "fix": self.fix, "retry_with": self.retry_with}
