"""STAMarker's result and write table, imported by the entry point and the writer."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class StamarkerResult:
    """What the array form returns: the domains, every member, and the markers.

    ``labels`` is the consensus partition, ``member_labels`` is ``(n_members,
    n_spots)`` so no member is hidden behind the consensus, and ``embeddings``
    is ``(n_members, n_spots, 30)``. ``saliency`` is the mean relu-clipped
    gradient of each member's classifier on the selected genes, so its columns
    are ``gene_index`` -- the original column positions of the input matrix.
    ``markers`` maps each domain to those original column positions, and is
    empty when ``n_marker_epochs=0``.
    """

    labels: np.ndarray
    member_labels: np.ndarray
    embeddings: np.ndarray
    saliency: np.ndarray | None
    gene_index: np.ndarray
    markers: dict
    summary: dict
    provenance: dict


#: The slots this entry writes, in the tool's own names. ``publish`` consumes
#: this table, ``describe`` renders it, and ``_write`` is checked against it:
#: one source for "what this tool leaves behind".
WRITES = {
    "obs": {"domain": "the consensus domain id per spot, 0-based"},
    "obsm": {
        "STAMarker_member_labels": "each member's partition, (n_spots, "
                                   "n_members)",
        "STAMarker_members": "the member embeddings concatenated in member "
                             "order, (n_spots, n_members*30)",
    },
    "layers": {"STAMarker_saliency": "the mean relu-clipped saliency at the "
                                     "input's width (NaN outside the HVGs)"},
    "uns": {
        "STAMarker_markers": "{domain: [gene label, ...]}; column indices when "
                             "the object carries no var_names",
        "STAMarker_summary": "the summary the array form returns",
    },
}

#: No declared key is conditional: every run writes all of them.
OPTIONAL_WRITES: dict = {}

RESULT = StamarkerResult
