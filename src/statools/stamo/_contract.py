"""STAMO's result and write table, imported by the entry point and the writer."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class StamoResult:
    """What the array form returns: the latents, the partitions and the record.

    ``latent`` maps each modality's name to its ``(n_spots, latent_dim)``
    posterior mean; ``joint_latent`` is the same rows stacked in the order the
    modalities appear in ``data``. ``labels`` maps each modality to its slice
    of the joint partition, so the two sections are numbered on one scale.
    ``own_labels`` is the same shape from a partition of each modality's own
    latent, or ``None`` when ``skip_unimodal_clustering`` was set. Both label
    arrays are model-inferred. ``summary`` carries the domain sizes, the
    between-modality ARI and the evidence labels; ``provenance`` carries the
    parameters, the device, the upstream commit and the run record.
    """

    latent: dict
    joint_latent: np.ndarray
    labels: dict
    own_labels: dict | None
    summary: dict
    provenance: dict


#: Every slot this tool writes on each modality object; ``publish`` consumes
#: the same table, so the declared contract and the write site cannot disagree.

WRITES = {
    "obsm": {
        "STAMO": "that modality's (n_spots, latent_dim) posterior mean.",
    },
    "obs": {
        "STAMO_domain": "that modality's slice of the joint partition, 0-based.",
        "STAMO_domain_own": "the independent partition of that modality's own "
                            "latent.",
    },
    "uns": {
        "STAMO_summary": "the domain sizes, the between-modality ARI and the "
                         "evidence labels.",
    },
}

#: An output only some runs write: the independent per-modality partition is
#: absent when ``skip_unimodal_clustering`` is set.
OPTIONAL_WRITES = {
    "obs": {
        "STAMO_domain_own": "the independent partition of that modality's own "
                            "latent; written unless unimodal clustering was "
                            "skipped.",
    },
}

RESULT = StamoResult


