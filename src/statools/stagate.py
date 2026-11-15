"""The first public entry point: ``statools.stagate``.

The shape here is the contract the other twelve tools copy, so it is written as
five separable parts in the order they run -- read the input, prepare the matrix
on the host, build the radius graph, train on the device, cluster and write --
rather than as one function that does all of it. Each part raises the product's
own failure codes so an agent that has seen ``empty_graph`` from one tool
recognises it from another.

Two input forms, one result. An AnnData-like object (``obs``/``obsm``/``layers``,
duck-typed; anndata is never imported here) is written in place and returned.
A dict of arrays returns a :class:`Result` with the same three outputs. The
array form exists because the engine eats arrays and the tool must be callable
without the file layer; the object form exists because that is what a session
already holds.

No dependency is added for any of it: preprocessing is numpy, the graph is
numpy, the model is the wgpu epoch in ``kernels/stagate_epoch.py``, and
clustering uses ``mclust_py`` only when it is installed.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Annotated, Any

import numpy as np

from statools._registry import tool
from statools._schema import Param
from statools.errors import ToolError

# The vendored Trainer's shape (STAGATE/Train_STAGATE.py, upstream ae1158c):
# hidden_dims=[512, 30], Adam lr 1e-3 / weight_decay 1e-4, grad clip 5.
HIDDEN = 512
LATENT = 30
LR = 1e-3
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 5.0
TARGET_SUM = 1e4

# The upstream commit the product's card names; recorded so a result can be
# traced to the code it reproduces.
UPSTREAM_COMMIT = "ae1158ca8cf1eb6bb8ee198298552d44c9ac21db"

# One chunk of the pairwise-distance pass is at most this large. The radius
# graph is O(n^2) work but must stay O(n) memory: at 100k spots a full matrix is
# 80 GB, and the chunk row count is what keeps the temporary arrays bounded.
CHUNK_BYTES = 64 << 20

# A radius this dense is refused before its edge list is materialised. The
# admissible median degree is 30, so anything at 64 directed edges per spot is
# already outside the window by a wide margin and the exact median is not worth
# the allocation.
EDGE_LIMIT = 64


@dataclass
class Result:
    """What the array form returns: the outputs, with no object to write into.

    ``embedding`` is the 30-d latent every spot was clustered on, ``denoised``
    is the decoder output clamped at 0 on the selected HVG columns, and
    ``labels`` are the domain ids in ``[0, n_domains)``.
    """

    embedding: np.ndarray
    denoised: np.ndarray
    labels: np.ndarray
    summary: dict
    provenance: dict


def _package_version() -> str:
    try:
        return version("statools")
    except PackageNotFoundError:  # a checkout that was never installed
        return "0+unknown"


@tool
def stagate(
    data: Annotated[Any, Param(
        description="AnnData-like object with obs/obsm/layers and spot "
                    "coordinates, or a dict with 'x' (n x G float32 counts) "
                    "and 'coords' (n x 2).")],
    *,
    spatial_key: Annotated[str, Param(
        description="obsm key holding the spot coordinates, in the slice's own "
                    "coordinate units.")] = "spatial",
    n_domains: Annotated[int, Param(
        description="Number of domains to partition the section into. Fitted "
                    "once at exactly this count, with no BIC search.",
        ge=2, le=20)] = 7,
    radius: Annotated[int | None, Param(
        description="Radius-graph cutoff in coordinate units. None derives it "
                    "from the measured nearest-neighbour spacing (~2x nn_p50); "
                    "a radius leaving the graph's median degree outside [2, 30] "
                    "is refused with the radius to retry.",
        ge=1, le=1000, unit="coordinate units")] = None,
    n_epochs: Annotated[int, Param(
        description="Training epochs; the tool's whole budget. A pilot run cuts "
                    "it to the floor to check the slice gets through.",
        ge=10, le=5000)] = 1000,
    n_hvg: Annotated[int, Param(
        description="Genes kept before any model work; the output covers only "
                    "these. Clamped to the gene count.",
        ge=500, le=10000)] = 3000,
    hvg_flavor: Annotated[str, Param(
        description="'seurat' normalises then ranks genes by variance; "
                    "'seurat_v3' ranks raw counts with scanpy's LOESS and needs "
                    "statools[prep].",
        choices=("seurat", "seurat_v3"))] = "seurat",
    seed: Annotated[int, Param(
        description="Seed for the autoencoder's initial weights; same-seed runs "
                    "are repeatable.")] = 42,
    cluster: Annotated[Callable[[np.ndarray, int], np.ndarray] | None, Param(
        description="Optional (embedding, n_domains) -> labels callable. When "
                    "None the mclust_py engine (EEE) is used.")] = None,
) -> Any:
    """Identify spatial domains: train a graph-attention autoencoder on a spot graph, then cluster its 30-d embedding.

    Use when
        - The user asks to split one tissue section into spatial domains and
          wants a hard partition of every spot at a domain count they choose.
        - The user asks for a denoised expression matrix alongside the
          domains: the decoder output is written for the same trained model.
        - The user wants an embedding that combines expression with the
          physical neighbourhood, not a PCA of expression alone.
        - The input is counts plus x/y coordinates with no other annotation.
    Not for
        - Marker genes per domain: use stamarker.
        - Genes that vary spatially without forming domains: use stavag.
        - Values at coordinates that were not observed: use stage.
        - A multi-section or stacked 3-D input: use stacame (2-D Radius graph
          only here).
    Writes
        - ``data.obs['domain']``: 0-based domain id per spot, as clustered, no
          spatial smoothing.
        - ``data.obsm['STAGATE']``: the (n, 30) embedding.
        - ``data.layers['STAGATE_ReX']``: the decoder output, clipped at 0, on
          the log-normalised scale. The input's width is kept; columns outside
          the selected HVG set are NaN, because the model only covers that set.
        The array form returns the same three arrays in a :class:`Result`.

    >>> import numpy as np
    >>> rng = np.random.RandomState(0)
    >>> centres = np.array([[0.0, 0.0], [200.0, 0.0], [100.0, 170.0]])
    >>> blob = np.repeat(np.arange(3), 40)
    >>> coords = centres[blob] + rng.normal(scale=12.0, size=(120, 2))
    >>> x = rng.poisson(2.0, size=(120, 300)).astype(np.float32)
    >>> x[:, :60] += blob[:, None] * 3.0
    >>> res = stagate({"x": x, "coords": coords}, n_domains=3, n_epochs=20,
    ...               n_hvg=500, cluster=lambda z, k: blob)
    >>> res.embedding.shape, res.denoised.shape, res.labels.shape
    ((120, 30), (120, 300), (120,))
    >>> sorted(set(res.labels.tolist()))
    [0, 1, 2]
    >>> res.provenance["tool"], res.provenance["seed"]
    ('stagate', 42)
    """
    t0 = time.perf_counter()

    x, coords, target, n_vars = _read_input(data, spatial_key)
    n = x.shape[0]

    xs, gene_idx = _prepare(x, int(n_hvg), hvg_flavor)
    k = gene_idx.size

    radius_used, p50 = _resolve_radius(coords, radius)
    src, dst, degree, median_degree = _graph(coords, radius_used)

    z, rec, device = _train(xs, src, dst, int(n_epochs), int(seed))
    denoised = _denoise(rec, n)

    labels, clustering = _cluster(z, int(n_domains), cluster)

    graph_stats = {
        "radius": int(radius_used),
        "edges": int(src.size),
        "median_degree": float(median_degree),
        "isolated_spots": int((degree == 0).sum()),
        "nn_p50": None if p50 is None else round(float(p50), 6),
    }
    summary = {
        "domains": {str(int(v)): int((labels == v).sum())
                    for v in np.unique(labels)},
        "clustering": clustering,
        "graph": graph_stats,
        "denoised": {
            "layer": "STAGATE_ReX",
            "shape": [int(v) for v in denoised.shape],
            "all_finite": True,
            "min": float(denoised.min()),
            "max": float(denoised.max()),
        },
        "device": device,
    }
    provenance = {
        "tool": "stagate",
        "version": _package_version(),
        "seed": int(seed),
        "params": {
            "spatial_key": spatial_key,
            "n_domains": int(n_domains),
            "radius": int(radius_used),
            "n_epochs": int(n_epochs),
            "n_hvg": int(k),
            "hvg_flavor": hvg_flavor,
            "seed": int(seed),
            "cluster": "callable" if cluster is not None else "mclust_py",
        },
        "model": {"hidden": [HIDDEN, LATENT], "lr": LR,
                  "weight_decay": WEIGHT_DECAY, "grad_clip": GRAD_CLIP},
        "device": device,
        "upstream_commit": UPSTREAM_COMMIT,
        "graph": graph_stats,
        "runtime_s": round(time.perf_counter() - t0, 3),
    }

    if target is None:  # the array form
        return Result(embedding=z, denoised=denoised, labels=labels,
                      summary=summary, provenance=provenance)
    _write(target, z, denoised, labels, gene_idx, n_vars, provenance)
    return target


# ---------------------------------------------------------------- input
def _read_input(data, spatial_key):
    """``(x, coords, object_or_None, n_vars)`` for either input form.

    Duck typing rather than an anndata import: the tool's contract is the three
    attributes, and requiring the file layer to be installed would make the
    array path depend on it too.
    """
    if all(hasattr(data, a) for a in ("obs", "obsm", "layers")):
        if spatial_key not in data.obsm:
            available = sorted(k for k in data.obsm
                               if np.asarray(data.obsm[k]).ndim == 2)
            raise ToolError(
                "missing_spatial",
                f"obsm has no {spatial_key!r} entry; found {available or 'none'}",
                fix="store the spot coordinates in obsm['spatial'], or pass "
                    "spatial_key with the key that holds them",
                retry_with={"spatial_key": available[0]} if available else None,
            )
        coords = np.asarray(data.obsm[spatial_key])
        x = _dense(data.X)
        n_vars = int(getattr(data, "n_vars", 0))  # 0: take the matrix's width
        target = data
    else:
        if not isinstance(data, dict):
            raise ToolError(
                "invalid_data_type",
                f"expected an AnnData-like object or a dict, got {type(data).__name__}",
                fix="pass {'x': counts, 'coords': coordinates}, or an object "
                    "with obs/obsm/layers",
            )
        x = data.get("x")
        coords = data.get("coords", data.get(spatial_key))
        if x is None:
            raise ToolError(
                "invalid_data_type",
                "the array form needs data['x'] (n x G counts)",
                fix="pass the expression matrix under 'x'",
            )
        if coords is None:
            raise ToolError(
                "missing_spatial",
                "the array form needs data['coords'] (n x 2 coordinates)",
                fix="pass the spot coordinates under 'coords'",
            )
        x = _dense(x)
        coords = np.asarray(coords)
        n_vars = 0
        target = None

    x = np.asarray(x, np.float32)
    coords = np.asarray(coords, np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ToolError(
            "too_few_spots", f"expression matrix has shape {x.shape}",
            fix="pass an (n_spots, n_genes) matrix with at least 100 spots",
        )
    if coords.ndim != 2 or coords.shape[0] != x.shape[0] or coords.shape[1] < 2:
        raise ToolError(
            "missing_spatial",
            f"coordinates have shape {coords.shape} for {x.shape[0]} spots; "
            "expected (n_spots, 2)",
            fix="pass one x/y row per spot",
        )
    if not np.isfinite(coords[:, :2]).all():
        raise ToolError(
            "missing_spatial", "coordinates contain NaN or inf",
            fix="drop or impute the missing coordinates before calling",
        )
    if x.shape[0] < 100:
        raise ToolError(
            "too_few_spots",
            f"{x.shape[0]} spots; the tool's precondition is 100",
            fix="pass a section with at least 100 spots (a pilot budget is "
                "n_epochs=10, not fewer spots)",
        )
    if x.shape[1] < 1:
        raise ToolError(
            "too_few_hvgs", "the expression matrix has no genes",
            fix="pass a matrix with at least two genes",
        )
    if not np.isfinite(x).all():
        raise ToolError(
            "invalid_data_type", "the expression matrix contains NaN or inf",
            fix="drop or impute non-finite counts before calling",
        )
    if x.min() < 0:
        raise ToolError(
            "invalid_data_type", "the expression matrix has negative values",
            fix="pass raw or log-normalised non-negative values",
        )
    return x, coords[:, :2], target, n_vars or int(x.shape[1])


def _dense(x):
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x)


# ---------------------------------------------------------------- prep
def _normalise(x):
    """Library-size normalise to 1e4, then log1p -- the tutorial's order."""
    x = np.asarray(x, np.float32)
    total = x.sum(axis=1, keepdims=True)
    total[total == 0] = 1.0  # an empty spot stays all zeros instead of NaN
    return np.log1p(x / total * TARGET_SUM)


def _prepare(x, n_hvg, flavor):
    """``(matrix, gene_index)``: the model's input columns, in gene order."""
    n_genes = x.shape[1]
    if n_genes < 2:
        raise ToolError(
            "too_few_hvgs", f"the matrix has {n_genes} gene(s)",
            fix="pass a matrix with at least two genes",
        )
    k = min(int(n_hvg), n_genes)
    if flavor == "seurat_v3":
        idx = _scanpy_hvg(x, k)
        matrix = _normalise(x[:, idx])
    else:
        normalised = _normalise(x)
        # descending variance, stable, then back to gene order so the selected
        # columns and the written layer line up with the input's columns
        idx = np.sort(np.argsort(-normalised.var(axis=0), kind="stable")[:k])
        matrix = normalised[:, idx]
    if idx.size < 2:
        raise ToolError(
            "too_few_hvgs", f"only {idx.size} gene(s) were selected",
            fix="raise n_hvg or pass a matrix with more genes",
        )
    return np.ascontiguousarray(matrix, np.float32), idx


def _scanpy_hvg(x, k):
    """Top-``k`` genes by scanpy's seurat_v3 fit; the only LOESS dependency."""
    try:
        import scanpy as sc
    except ImportError as exc:
        raise ToolError(
            "hvg_failed",
            "hvg_flavor='seurat_v3' ranks raw counts with scanpy's "
            "mean-variance LOESS fit, and scanpy is not installed",
            fix="pip install statools[prep] (scanpy), or use hvg_flavor='seurat'",
        ) from exc
    try:
        ad = sc.AnnData(X=x)
        sc.pp.highly_variable_genes(ad, flavor="seurat_v3", n_top_genes=int(k))
        mask = np.asarray(ad.var["highly_variable"], bool)
    except Exception as exc:  # scanpy's LOESS can fail on a small gene panel
        raise ToolError(
            "hvg_failed",
            f"scanpy's seurat_v3 fit failed: {type(exc).__name__}: {exc}",
            fix="use hvg_flavor='seurat', which ranks normalised variance and "
                "does not need LOESS",
        ) from exc
    return np.flatnonzero(mask)


# ---------------------------------------------------------------- graph
def _pairwise_chunk(coords, start, stop):
    """Squared distances from ``coords[start:stop]`` to every spot.

    The expanded form (|a|^2 + |b|^2 - 2 a.b) costs one chunk x n temporary
    instead of the chunk x n x 2 a broadcast difference would allocate.
    """
    sq = (coords * coords).sum(axis=1)
    d2 = sq[start:stop, None] + sq[None, :] - 2.0 * (coords[start:stop] @ coords.T)
    # the expansion can round a zero distance slightly negative
    np.maximum(d2, 0.0, out=d2)
    return d2


def _chunk_rows(n):
    # 16 bytes per element: the matmul result and the squared-distance array
    # are both alive at once, so the budget is two float64 temporaries.
    return max(1, min(n, int(CHUNK_BYTES / (16 * max(n, 1)))))


def _nn_spacing(coords):
    """Median nearest-neighbour distance, measured on this slice.

    Chunked for the same reason the graph is: the quantity is a median of n
    rows of an n-column distance matrix, not the matrix.
    """
    n = coords.shape[0]
    best = np.full(n, np.inf)
    for start in range(0, n, _chunk_rows(n)):
        stop = min(start + _chunk_rows(n), n)
        d2 = _pairwise_chunk(coords, start, stop)
        rows = np.arange(stop - start)
        d2[rows, np.arange(start, stop)] = np.inf  # a spot is not its own neighbour
        best[start:stop] = d2.min(axis=1)
    return float(np.median(np.sqrt(best)))


def _radius_edges(coords, radius):
    """Directed neighbour edges ``i -> j`` for ``0 < |i - j| <= radius``.

    Every pair appears in both directions, as ``radius_neighbors`` does for a
    symmetric metric; self-loops are added by the trainer, not here, so the
    degree statistics describe actual neighbours.
    """
    n = coords.shape[0]
    r2 = float(radius) ** 2
    limit = max(EDGE_LIMIT * n, 1_000_000)
    src, dst = [], []
    total = 0
    for start in range(0, n, _chunk_rows(n)):
        stop = min(start + _chunk_rows(n), n)
        d2 = _pairwise_chunk(coords, start, stop)
        ii, jj = np.nonzero(d2 <= r2)
        keep = ii + start != jj
        ii = ii[keep] + start
        jj = jj[keep]
        total += ii.size
        if total > limit:
            return None, None, total
        src.append(ii.astype(np.uint32))
        dst.append(jj.astype(np.uint32))
    return np.concatenate(src), np.concatenate(dst), total


def _resolve_radius(coords, radius):
    """``(radius, nn_p50_or_None)``; None derives it from the measured spacing."""
    if radius is not None:
        return max(1, int(radius)), None
    p50 = _nn_spacing(coords)
    if not np.isfinite(p50) or p50 <= 0:
        raise ToolError(
            "implausible_radius",
            f"nearest-neighbour spacing is {p50!r}; no radius can be derived "
            "because the spots coincide or the coordinates are degenerate",
            fix="supply coordinates in the slice's own unit, or pass radius "
                "explicitly if the spots really sit on one point",
        )
    # ~2x the median spacing: the card's measured window is 1.1-3x, with 2x in
    # the aim [1.5, 2.5]; the truncation matches the product's int cast.
    return max(1, min(1000, round(2.0 * p50))), p50


def _graph(coords, radius):
    """Build and validate the graph, or raise ``empty_graph`` with a radius.

    The retry value is the point of the error: it is measured on this slice by
    actually building the graph at candidate radii, not copied from a constant.
    """
    n = coords.shape[0]
    src, dst, total = _radius_edges(coords, radius)
    if src is None:
        overflow = total
        return _refuse_graph(coords, radius, float(overflow) / n, True, overflow)

    degree = np.bincount(src, minlength=n)
    median_degree = float(np.median(degree))
    if total == 0 or not (2 <= median_degree <= 30):
        return _refuse_graph(coords, radius, median_degree, False, total)

    # The upstream Data object is G + I: a spot always attends to itself, so a
    # spot whose only evidence is its own expression still has a definition.
    loops = np.arange(n, dtype=np.uint32)
    src = np.concatenate([src, loops])
    dst = np.concatenate([dst, loops])
    return src, dst, degree, median_degree


def _refuse_graph(coords, radius, median_degree, overflow, total):
    p50 = _nn_spacing(coords)
    if not np.isfinite(p50) or p50 <= 0:
        raise ToolError(
            "empty_graph",
            f"radius {radius} gives median degree {median_degree:g} and the "
            "spots coincide, so no radius separates them",
            fix="check the coordinate unit; every spot sits on one point",
        )
    retry = _landed_radius(coords, radius, median_degree, p50)
    detail = (f"more than {total} directed edges" if overflow
              else f"median degree {median_degree:g}")
    raise ToolError(
        "empty_graph",
        f"radius {radius} gives {detail}; the admissible window is [2, 30]",
        fix="pass radius in retry_with: it is derived from this slice's "
            f"measured nearest-neighbour spacing (nn_p50 {p50:.4g})",
        retry_with={"radius": retry},
    )


def _landed_radius(coords, radius, median_degree, p50):
    """A radius whose measured median degree is inside [2, 30].

    Degree grows roughly with r^2, so ``r * sqrt(6 / degree)`` aims at six
    neighbours -- what the Visium hex lattice gives and the middle of the
    window -- and each following probe corrects with the degree just measured.
    Every candidate is verified by building the graph, because a retry that
    fails the same check is worse than no retry; only if none converges does
    this return the spacing-derived radius, which the caller's graph stats then
    show to be wrong.
    """
    target, lo, hi = 6.0, 1, 1000
    n = coords.shape[0]
    cand = int(np.clip(round(radius * np.sqrt(target / max(median_degree, 0.25))),
                       lo, hi))
    measured = median_degree
    for _ in range(4):
        src, _, _ = _radius_edges(coords, cand)
        if src is None:  # still far too dense
            measured = float(EDGE_LIMIT)
            nxt = int(np.clip(round(cand * np.sqrt(target / measured)), lo, hi))
        else:
            measured = float(np.median(np.bincount(src, minlength=n)))
            if 2 <= measured <= 30:
                return cand
            nxt = int(np.clip(round(cand * np.sqrt(target / max(measured, 0.25))),
                              lo, hi))
        if nxt == cand:
            break
        cand = nxt
    # The scaling did not converge (a clustered or lattice slice); fall back to
    # the spacing-derived radius and leave it to the caller's audit.
    return int(np.clip(round(2.0 * p50), lo, hi))


# ---------------------------------------------------------------- model
def _train(xs, src, dst, n_epochs, seed):
    """Run the epochs, then read the embedding and decoder output back once."""
    # Imported here so `import statools` (and `schema`) does not pay for wgpu
    # when all the caller wants is the contract.
    from statools.kernels.stagate_epoch import Epoch

    ep = Epoch(xs, src, dst, H=HIDDEN, L=LATENT, seed=seed, lr=LR,
               wd=WEIGHT_DECAY, max_norm=GRAD_CLIP)
    for _ in range(n_epochs):
        ep.epoch()
    z = ep.dev.read("z", (xs.shape[0], LATENT), ep.b).astype(np.float32)
    rec = ep.dev.read("rec", xs.shape, ep.b).astype(np.float32)
    info = getattr(ep.dev.adapter, "info", {})
    device = str(info.get("device")) if hasattr(info, "get") else str(info)
    return z, rec, device


def _denoise(rec, n):
    """The decoder output as the layer upstream writes it: clipped at 0."""
    if not np.isfinite(rec).all():
        raise ToolError(
            "nonfinite_embedding",
            "the decoder output contains NaN or inf",
            fix="training diverged; re-run with fewer epochs or another seed",
            retry_with={"n_epochs": 100},
        )
    out = np.maximum(rec, 0.0)
    if out.shape[0] != n:
        raise ToolError(
            "nonfinite_embedding",
            f"decoder output has {out.shape[0]} rows for {n} spots",
            fix="this is an engine shape mismatch, not an input problem",
        )
    return out


# ------------------------------------------------------------- clustering
def _cluster(z, n_domains, cluster):
    """``(labels, summary)``; a supplied callable replaces the engine."""
    if not np.isfinite(z).all():
        raise ToolError(
            "nonfinite_embedding",
            "the embedding contains NaN or inf",
            fix="training diverged; re-run with fewer epochs or another seed",
            retry_with={"n_epochs": 100},
        )
    n = z.shape[0]
    if cluster is not None:
        labels = cluster(z, int(n_domains))
        labels = np.asarray(labels)
        if labels.ndim != 1 or labels.shape[0] != n:
            raise ToolError(
                "invalid_clustering_method",
                f"the cluster callable returned shape {labels.shape} for {n} spots",
                fix="return one integer label per spot (a 1-D array of length n)",
            )
        return labels.astype(np.int64), {
            "method": "custom", "n_domains_requested": int(n_domains)}
    return _mclust_labels(z, n_domains)


def _mclust_labels(z, n_domains):
    """Fit mclust's EEE model at exactly ``n_domains``.

    Deliberately not a GMM written here: the card names mclust EEE, and a
    different model would make the partition disagree with the tool's own
    documented behaviour. Labels come back 1-based, as R's are.
    """
    try:
        from mclust_py import Mclust, em_control
    except ImportError as exc:
        raise ToolError(
            "unknown_clustering_engine",
            "cluster=None needs the mclust engine and mclust_py is not installed",
            fix="pip install statools[cluster], or pass cluster= with your own "
                "(embedding, n_domains) -> labels callable",
        ) from exc
    # Mclust starts from an agglomerative pass, and that pass -- not the EM --
    # is the cost: minutes on a 3,611-spot embedding versus about a second with
    # the exact closed-form initialisation in `_hcvvv`. It changes no result;
    # it only stops the public entry point from looking like it has hung.
    from statools._hcvvv import install as install_fast_init

    install_fast_init()
    fit = Mclust(np.asarray(z), G=[int(n_domains)], model_names=("EEE",),
                 control=em_control(itmax=200))
    labels = np.asarray(fit.classification).astype(np.int64)
    if labels.shape[0] != z.shape[0]:
        raise ToolError(
            "invalid_clustering_method",
            f"mclust returned {labels.shape[0]} labels for {z.shape[0]} spots",
            fix="this is an engine contract mismatch, not an input problem",
        )
    return labels - 1, {
        "method": "mclust-EEE",
        "n_domains_requested": int(n_domains),
        "converged": getattr(fit, "converged", None),
        "iterations": getattr(fit, "iterations", None),
    }


# ---------------------------------------------------------------- write
def _write(adata, z, denoised, labels, gene_idx, n_vars, provenance):
    """Write the three outputs in place, at the input's own width."""
    if gene_idx.size == n_vars:
        layer = denoised
    else:
        # obsm/layers must match the object's width, so the columns the model
        # did not cover are NaN -- the honest marker for "not computed", and
        # what the docstring promises.
        layer = np.full((z.shape[0], n_vars), np.nan, np.float32)
        layer[:, gene_idx] = denoised
    adata.obsm["STAGATE"] = z
    adata.layers["STAGATE_ReX"] = layer
    adata.obs["domain"] = labels
    adata.uns["statools"] = provenance
