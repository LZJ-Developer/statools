"""STAGE's result and write table, imported by the entry point and the writer."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class StageResult:
    """What the array form returns: both recoveries, the latent, the split.

    ``recovered`` is ``decoder(coords)`` at every spot -- the tutorial's
    recovery readout, a coordinate-conditioned profile rather than a cleaned
    copy of the input. ``roundtrip`` is ``decoder(encoder(X))``, the port's
    second readout. Both are ``(n_spots, n_hvg)``; ``latent`` is the
    ``(n_spots, 2)`` encoder output, ``train_index`` the spots the model
    trained on (a draw from ``seed``), and ``gene_index`` the input's column
    positions for the selected HVGs, so a caller can put a matrix back on the
    input's width.
    """

    recovered: np.ndarray
    roundtrip: np.ndarray
    latent: np.ndarray
    train_index: np.ndarray
    gene_index: np.ndarray
    summary: dict
    provenance: dict


#: The slots this entry writes, in the tool's own names. ``publish`` consumes
#: this table, ``describe`` renders it, and ``_write`` is checked against it:
#: one source for "what this tool leaves behind".
WRITES = {
    "obsm": {"STAGE_latent": "the (n_spots, 2) encoder latent"},
    "layers": {
        "STAGE_recovered": "decoder(coords) at every spot, at the input's "
                           "width (NaN outside the selected HVGs)",
        "STAGE_roundtrip": "decoder(encoder(X)) at the same width",
    },
    "obs": {"STAGE_trained": "True for the spots the model trained on, False "
                             "for the held-out half"},
    "uns": {"STAGE_summary": "the summary the array form returns"},
}

#: No declared key is conditional: every run writes all of them.
OPTIONAL_WRITES: dict = {}

RESULT = StageResult
