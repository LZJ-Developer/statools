"""STAVELO's result and write table, imported by the entry point and the writer."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class StaveloResult:
    """What the array form returns: the velocity, its rates, and what it saw.

    ``velocity`` is ``(n, k)`` -- ``ds = beta*u - gamma*s``, the matrix upstream
    writes as ``layers['velocity']``. ``rates`` is ``(n, 3k)``: ``alpha`` in the
    first ``k`` columns, ``beta`` in the next, ``gamma`` in the last, which is
    upstream's ``obsm['rate']`` layout. ``latent`` is the encoder's ``(n, 30)``
    bottleneck (``obsm['rep_2']``). ``spliced``/``unspliced`` are the
    per-layer scaled (unlogged) matrices the model trained on, so
    ``beta*u - gamma*s`` can be recomputed from the result; ``gene_index`` maps
    their columns to the input's own gene positions.
    """

    velocity: np.ndarray
    rates: np.ndarray
    latent: np.ndarray
    spliced: np.ndarray
    unspliced: np.ndarray
    gene_index: np.ndarray
    summary: dict
    provenance: dict


# What this run leaves on the object, one entry per slot and key: the table
# ``_state.publish`` sweeps against and ``_schema.describe`` renders.
WRITES = {
    "layers": {
        "STAVelo_velocity": "predicted ds at the input's gene width, NaN "
                            "outside the selected genes",
    },
    "obsm": {
        "STAVelo_rates": "alpha|beta|gamma as three blocks over the genes",
        "STAVelo_latent": "the encoder's 30-d bottleneck",
    },
    "uns": {
        "STAVelo_genes": "labels (or column indices) of the modelled genes",
        "STAVelo_summary": "the run's summary: filter, losses, fit and graph",
    },
}

# Every key above is written on every object-form run.
OPTIONAL_WRITES: dict = {}

RESULT = StaveloResult
