"""Host-side helpers for :mod:`statools.stavelo` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools.errors import ToolError
from statools.stavelo._notes import GRAD_CLIP, HIDDEN, NOISE_RATIO, TERM_W, WEIGHT_DECAY


# ---------------------------------------------------------------- moments
def _moments(s, u, src, dst, coords):
    """``(ds, du, stats)``: upstream's ``_obs_deriv`` -- ``W @ X - X``.

    ``W`` is the row-normalised inverse-distance matrix over the radius edges
    **without** the self-loops: a loop's distance is 0, so its weight is 1e9,
    row normalisation leaves ``W ~ I`` and the target becomes cancellation noise
    (measured |ds| 1.9e-10 against |s| 4.3). Upstream builds it from the
    Cell1/Cell2 rows alone for the same reason.

    Upstream builds ``W`` as a dense ``n x n`` matrix. The arithmetic here is
    the same row-normalised mean, accumulated edge by edge instead: the cost
    is one pass over the edge list per gene (``O(edges * genes)``, memory
    ``O(edges + n * genes)``), so 61,605 spots do not need the dense
    ``n x n`` matrix and its float64 index array (45 GB at that size).
    ``_edge_sum`` is the same accumulation, and is
    what the fit summary's neighbourhood mean uses without the weights.
    """
    n = s.shape[0]
    nl = src != dst
    if not nl.any():  # a graph of loops only cannot define a derivative
        raise ToolError(
            "empty_graph",
            "the graph has no neighbour edges, only self-loops, so no "
            "neighbour mean exists",
            fix="pass radius in retry_with; the graph is degenerate",
        )
    rows = src[nl].astype(np.int64)
    cols = dst[nl].astype(np.int64)
    dist = np.linalg.norm(coords[cols] - coords[rows], axis=1)
    weights = 1.0 / np.maximum(dist, 1e-9)
    degree = np.bincount(rows, weights=weights, minlength=n)
    scale = np.zeros(n, np.float64)
    outside = degree > 0
    scale[outside] = 1.0 / degree[outside]
    wn = weights * scale[rows]
    ds = np.ascontiguousarray(_edge_sum(rows, cols, wn, s, n) - s, np.float32)
    du = np.ascontiguousarray(_edge_sum(rows, cols, wn, u, n) - u, np.float32)

    ds_norm = np.median(np.linalg.norm(ds, axis=1))
    s_norm = np.median(np.linalg.norm(s, axis=1))
    ratio = float(ds_norm / max(s_norm, 1e-12))
    if ratio < NOISE_RATIO:
        # A target that is cancellation noise trains nothing and scores
        # nothing, and every symptom looks like a broken model downstream.
        raise ToolError(
            "empty_graph",
            f"the observed moments are cancellation noise: the median |ds| is "
            f"{ratio:.1e} of the median |s|. The neighbour mean has collapsed "
            f"onto the spot itself, so W @ s - s carries no derivative",
            fix="check that the coordinates vary across spots and that the "
                "layers differ between neighbours; this slice cannot define a "
                "spatial derivative",
        )
    stats = {
        "weight": "row-normalised inverse distance over the radius edges, "
                  "self-loops excluded",
        "n_edges": int(nl.sum()),
        "median_distance": round(float(np.median(dist)), 6),
        "min_distance": round(float(dist.min()), 6),
        "median_abs_ds": round(float(ds_norm), 6),
        "median_abs_s": round(float(s_norm), 6),
        "ds_over_s": round(ratio, 6),
    }
    return ds, du, stats

def _edge_sum(rows, cols, weights, values, n):
    """``out[i] = sum over edges i -> j of weights[e] * values[j]``.

    One ``bincount`` per gene: the accumulation is a segmented sum over the
    edge list, so neither the ``(edges, genes)`` gather nor the ``(n, n)``
    matrix is ever materialised -- at the tutorial's shapes the dense matrix
    would be the whole memory budget, and the gather 80 GB.
    """
    out = np.empty(values.shape, np.float64)
    for f in range(values.shape[1]):
        out[:, f] = np.bincount(rows, weights=weights * values[cols, f],
                                minlength=n)
    return out

def _neighbour_mean(values, src, dst):
    """Plain mean of each spot's neighbours plus the spot itself.

    The edge list is the graph **with** ``G + I``, which is the driver's
    neighbourhood: the loop-free edges are counted once and the spot's own row
    is added back, so no (edges x genes) gather is ever materialised -- the
    tutorial's 20M edges against 1,000 genes would be 80 GB.
    """
    n = values.shape[0]
    values = np.asarray(values, np.float64)
    nl = src != dst
    if not nl.any():
        return values.copy()
    rows = src[nl].astype(np.int64)
    cols = dst[nl].astype(np.int64)
    degree = np.bincount(rows, minlength=n) + 1.0
    summed = _edge_sum(rows, cols, np.ones(rows.size, np.float64), values, n)
    return (summed + values) / degree[:, None]

def _train(x, src, dst, s, u, ds_obs, du_obs, n, k, n_epochs, seed, lr):
    """Train the velocity model, then read every output back once.

    One ``RandomState(seed)`` draws the weights; the kernel's step is
    full-batch, so nothing else is drawn and a same-seed repeat is bit-exact.
    The readout is upstream's own order: ``model.eval()`` then one forward,
    which is why ``forward()`` runs once after the last step.
    """
    # Imported here so `import statools` (and the schema) does not pay for wgpu
    # when all the caller wants is the contract.
    from statools.kernels.stavelo import Veloc

    dims = (k, *HIDDEN)
    obs = {"s": s, "u": u, "ds": ds_obs, "du": du_obs}
    model = Veloc(x, src, dst, obs, dims, seed=int(seed), lr=float(lr),
                  wd=WEIGHT_DECAY, max_norm=GRAD_CLIP, term_w=TERM_W)
    losses = []
    # Only the first loss and the last five feed the run record.
    for epoch in range(int(n_epochs)):
        value = model.step(report=epoch == 0 or epoch >= int(n_epochs) - 5)
        if value is not None:
            losses.append(float(value))
    model.forward()
    dev = model.dev
    velocity = np.asarray(dev.read("ds", (n, k)), np.float32)
    du_pred = np.asarray(dev.read("du", (n, k)), np.float32)
    rates = np.asarray(dev.read("out", (n, 3 * k)), np.float32)
    latent = np.asarray(dev.read("h2", (n, HIDDEN[1])), np.float32)
    info = getattr(dev.adapter, "info", {})
    device = str(info.get("device")) if hasattr(info, "get") else str(info)
    return velocity, du_pred, rates, latent, losses, device
