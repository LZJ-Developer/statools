"""STASCAN's result and write table, imported by the entry point and the writer."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class StascanResult:
    """What the array form returns: a class per spot and the model's evidence.

    ``labels`` is the predicted class name for every input spot,
    ``class_index`` its 0-based position in ``classes``, and ``probabilities``
    the ``(n_spots, n_classes)`` softmax the labels were read from. All three
    are model-inferred. ``history`` is the per-epoch loss/accuracy trace,
    including the held-out ``val_accuracy`` the tutorial reports.
    """

    labels: np.ndarray
    class_index: np.ndarray
    probabilities: np.ndarray
    classes: np.ndarray
    history: dict
    summary: dict
    provenance: dict


# What this run leaves on the object, one entry per slot and key: the table
# ``_state.publish`` sweeps against and ``_schema.describe`` renders.
WRITES = {

    "obs": {
        "stascan_label": "the predicted class name per spot",
        "stascan_class": "the 0-based class index per spot",
    },
    "obsm": {
        "STASCAN_probabilities": "the (n_spots, n_classes) softmax",
    },
    "uns": {
        "STASCAN_summary": "the run's summary: split, trace, held-out accuracy",
    },
}

# Every key above is written on every object-form run.
OPTIONAL_WRITES: dict = {}

RESULT = StascanResult

