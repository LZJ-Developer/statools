"""What :mod:`statools.stamapper` returns and writes, kept out of ``__init__``.

The write-back module needs the same table the entry point publishes, and
importing ``__init__`` from it would close a cycle; the table is one object
here and both import it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class StamapperResult:
    """What the array form returns: the section's spots, classified.

    ``predicted`` is one class name per section spot, ``classes`` is the
    vocabulary (the reference's label column, or the section's own labels when
    no reference was given), and ``probabilities`` is ``(n_spots, n_classes)``
    from the classifier's softmax. The reference's own cells are not returned:
    they are training evidence, not the answer.
    """

    predicted: np.ndarray
    classes: np.ndarray
    probabilities: np.ndarray
    summary: dict
    provenance: dict


WRITES = {
    "obs": {"celltype_pred": "the argmax class name per spot"},
    "obsm": {"STAMAPPER": "the (n_spots, n_classes) class probabilities from "
                          "the classifier's softmax"},
    "uns": {"STAMAPPER_classes": "the class vocabulary the probability "
                                 "columns and the predicted names use",
            "STAMAPPER_summary": "the array form's summary"},
}
OPTIONAL_WRITES = {}
