"""STAX's result and write table, imported by the entry point and the writer."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class StaxResult:
    """What the array form returns: the latent, the imputation and the domains.

    ``latent`` is the 16-d encoder mean (``mu``) every spot was clustered on,
    ``impute`` is the decoder output clipped at 0 on the selected gene columns,
    ``domain`` is the mclust partition and ``domain_smoothed`` is the radius-50
    majority vote over it (the tutorial's readout). ``gene_index`` holds the
    input's column positions for ``impute``'s columns.
    """

    latent: np.ndarray
    impute: np.ndarray
    domain: np.ndarray
    domain_smoothed: np.ndarray
    gene_index: np.ndarray
    summary: dict
    provenance: dict


#: The slots this entry writes, in the tool's own names. ``publish`` consumes
#: this table, ``describe`` renders it, and ``_write`` is checked against it:
#: one source for "what this tool leaves behind".
WRITES = {
    "obs": {
        "STAX_domain": "the raw mclust partition, 0-based",
        "STAX_domain_smoothed": "the radius-majority vote over it (the "
                                "tutorial's readout)",
    },
    "obsm": {"STAX": "the (n_spots, 16) posterior mean (mu)"},
    "layers": {"STAX_impute": "the decoder output clipped at 0, at the "
                              "input's width (NaN outside the selected HVGs)"},
    "uns": {"STAX_summary": "the summary the array form returns"},
}

#: No declared key is conditional: every run writes all of them.
OPTIONAL_WRITES: dict = {}

RESULT = StaxResult
