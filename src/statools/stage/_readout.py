"""Host-side helpers for :mod:`statools.stage` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools._numeric import pearson_cols
from statools.stage._input import _chunks


# ---------------------------------------------------------------- model
def _readouts(model, xs, coords, batch_size, proj_rng):
    """``(recovered, roundtrip, latent)``: the tutorial's readout and the port's.

    ``recovered`` is ``decoder(coords)`` with no encoder -- model.py:270, the
    path the tutorial's Pearson boxplot is drawn from. ``roundtrip`` is
    ``decoder(encoder(X))``, the second readout. Both are forward-only; the
    projection passed to the forward is irrelevant to the readout and is drawn
    once so the readout does not move the training stream.
    """
    n, k = xs.shape
    recovered = np.empty((n, k), np.float32)
    roundtrip = np.empty((n, k), np.float32)
    latent = np.empty((n, int(coords.shape[1])), np.float32)
    proj = model.proj(proj_rng)
    for start, take in _chunks(n, batch_size):
        idx = np.arange(start, start + take)
        model.set_batch(xs[idx], coords[idx])
        model.step(proj=proj, update=False, stop="forward")
        roundtrip[start:start + take] = model.dev.read("rec", (take, k))
        latent[start:start + take] = model.dev.read(
            "z", (take, int(coords.shape[1])))
    for start, take in _chunks(n, batch_size):
        idx = np.arange(start, start + take)
        recovered[start:start + take] = model.decode(coords[idx])
    return recovered, roundtrip, latent


# ---------------------------------------------------------------- readouts
def _pearson_summary(a, b, mask=None):
    """The driver's readout: median and 10th/90th percentile per-gene Pearson."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if mask is not None:
        a, b = a[mask], b[mask]
    r = pearson_cols(a, b)
    finite = r[np.isfinite(r)]
    if finite.size:
        q = np.percentile(finite, [10, 50, 90])
    else:
        q = np.array([np.nan, np.nan, np.nan])
    return {
        "median": float(q[1]),
        "p10": float(q[0]),
        "p90": float(q[2]),
        "n_genes": int(finite.size),
        "n_spots": int(a.shape[0]),
    }


def _latent_error(latent, coords):
    """``|z - coord|`` per spot: the driver's latent readout."""
    diff = np.abs(np.asarray(latent, np.float64)
                  - np.asarray(coords, np.float64)).max(axis=1)
    return {"median": float(np.median(diff)), "max": float(diff.max())}
