"""The result and the write table :mod:`statools.seareg` publishes.

Kept apart from ``__init__`` because the write-back needs the same table the
entry point declares, and importing ``__init__`` from it would close a cycle.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class SearegResult:
    """What the array form returns: the latent, the partition, and the record."""

    embedding: np.ndarray
    labels: np.ndarray
    summary: dict
    provenance: dict
    # only when the input carried motifs: the propagated motif table, its ego
    # table, and the per-domain cosine contrast (upstream's analysis.py)
    motif_activity: Any = None
    # the propagated peak table and its per-domain cosine contrast -- the table
    # the downstream regulatory analysis ranks peaks on
    peak_activity: Any = None


#: Every slot this tool writes on the object form; ``publish`` consumes the
#: same table, so the declared contract and the write site cannot disagree.

WRITES = {
    "obsm": {
        "SEAREG": "the (n, latent_dim) propagated spot embedding.",
    },
    "obs": {
        "seareg_domain": "0-based domain id per spot.",
    },
    "uns": {
        "seareg": "the run's own numbers: peak filter, graphs, BPR, sizes.",
        "seareg_peaks": "the propagated peak table and each peak's cosine "
                        "contrast to every domain.",
        "seareg_motif": "the propagated motif table and each motif's "
                        "per-domain cosine contrast.",
    },
}

#: Outputs a run may legitimately not write: the motif table exists only when
#: the caller supplied motifs.
OPTIONAL_WRITES = {
    "uns": {
        "seareg_motif": "the propagated motif table and each motif's per-domain "
                        "cosine contrast; written only when motifs were given.",
    },
}

Result = SearegResult   # the name the API checks import
RESULT = SearegResult

