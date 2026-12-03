"""Host-side helpers for :mod:`statools.staligner` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools import _runrecord as _record
from statools.staligner._notes import UPSTREAM_COMMIT


def _record_of(params_record, x, coords, slices, z, labels, device) -> dict:
    """The run record: evidence only, with no verdict field by construction.

    Kept as a pure function of the run's arrays so the host tier can check its
    shape without a device.
    """
    return _record.build(
        tool="staligner",
        params=params_record,
        inputs={
            "x": _record.digest(x),
            "coords": _record.digest(coords),
            "slices": _record.digest(np.asarray(slices, str)),
        },
        outputs={
            "embedding": _record.digest(np.asarray(z)),
            "labels": _record.digest(np.asarray(labels, np.int64)),
        },
        device=device,
        model_inferred=("embedding", "labels"),
        determinism={
            "class": "seed_sensitive",
            "note": "the weights and the MNN negative draws are seeded from "
                    "seed, but the MNN anchor order is read from a Python set "
                    "and follows PYTHONHASHSEED, so a same-seed run in "
                    "another process can order its triplets differently; no "
                    "run-to-run envelope beyond the L2 row's single 0.6080 has "
                    "been measured, and the same latent's 0.3241 under k-means "
                    "is a clusterer difference, not run noise",
        },
        upstream_commit=UPSTREAM_COMMIT,
    )
