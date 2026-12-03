"""Staligner's result and write table, imported by the entry point and the writer."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class StalignerResult:
    """What the array form returns: one joint latent and one joint partition.

    ``embedding`` is ``(n_spots, 30)`` on the input's row order, the latent
    every section was put into; ``labels`` is the 0-based joint partition of
    that latent, so a label means the same region in every section;
    ``slices`` is the section label this entry read for each row, returned so
    the caller can join the partition back to its sections.
    """

    embedding: np.ndarray
    labels: np.ndarray
    slices: np.ndarray
    summary: dict
    provenance: dict


WRITES = {
    "obs": {"domain": "the joint 0-based domain id per spot, in the input's "
                       "row order; one label covers every section"},
    "obsm": {"STAligner": "the (n, 30) joint latent the domains were cut from"},
    "uns": {"STAligner_summary": "the summary the array form returns, with "
                                 "the per-section counts by domain"},
}
OPTIONAL_WRITES = {}

RESULT = StalignerResult
