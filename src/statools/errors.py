"""Structured failures: an agent gets a code, a cause and a next step.

A traceback is not a tool result. Every failure this package raises is a
``ToolError`` whose ``code`` is one of the slugs the product's tool cards
already publish (52 of them across the 13 tools), so a caller that has seen
``too_few_spots`` from one tool recognises it from another.

The evidence for doing this at all: feedback that names the violated property
and an admissible alternative roughly doubles an agent's repair rate, while a
stack trace gives it nothing to act on. The codes are therefore part of the
public contract, not an implementation detail.
"""
from __future__ import annotations

# Generated from the product's config/tools/*.json (14 cards, 2026-11-22).
# Adding a tool means adding its codes here first; `ToolError` refuses unknown
# ones so a typo cannot become a new contract by accident.
CODES = frozenset({
    "missing_spatial", "too_few_spots", "empty_graph", "missing_reference",
    "too_few_shared_genes", "missing_source", "nonfinite_embedding",
    "invalid_experiment", "invalid_data_type", "incompatible_experiment",
    "data_type_not_supported", "recovery_split_missing",
    "missing_reference_labels", "degenerate_reference_labels",
    "high_resolution_requires_ot", "invalid_resolution", "invalid_ot",
    "too_few_hvgs", "missing_labels_key", "implausible_radius", "no_markers",
    "invalid_clustering_method", "invalid_marker_alpha",
    "reference_missing_barcodes", "too_few_features", "hvg_failed",
    "unknown_clustering_engine", "missing_image", "missing_prior",
    "missing_prior_files", "coordinate_frame_mismatch", "missing_predictions",
    "missing_vgg16_weights", "no_dvgs", "no_tvgs", "invalid_num_perm",
    "missing_temporal_key", "temporal_axis_constant", "no_module_genes",
    "gene_modules_failed", "missing_velocity_layers", "non_finite_velocity",
    "invalid_spatial_model", "scvelo_unavailable", "scvelo_incompatible",
    "empty_velocity_graph", "velocity_pseudotime_missing",
    "velocity_embedding_shape", "missing_gene_embedding", "missing_layer",
    "imputation_shape_mismatch", "nonfinite_imputation",
    # SEAREG (issue #94): the peak axis is the model's second axis, so "no
    # peaks survived", "the names are not genomic intervals" and "motifs do
    # not sit on this peak axis" are its own failures, not a gene-matrix one.
    "no_open_peaks", "invalid_peak_names", "motif_peak_mismatch",
})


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
