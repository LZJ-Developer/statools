"""STAX's entry point: a dual-head VAE over one spot graph, its domains.

One stage per module: the input contract (``_input``), the features and the
radius graph (``_features``), training and smoothing (``_train``), the ARI
readout (``_readout``), the ruled parameter table (``_record_params``) and the
write-back (``_write``). The design notes live in ``_notes``; this file keeps
the contract: the typed entry point, its ``Result`` and ``WRITES``.
"""
from __future__ import annotations

import time
from typing import Annotated, Any

import numpy as np

from statools import _clustering, _methods
from statools import _runrecord as _record
from statools._numeric import require_finite
from statools._registry import tool
from statools._schema import Param
from statools._version import __version__
from statools.errors import ToolError
from statools.stax._contract import (
    OPTIONAL_WRITES,
    WRITES,
    StaxResult,
)
from statools.stax._features import _build_graph, _prepare
from statools.stax._input import _read_input, _truth_mask
from statools.stax._notes import (
    ALPHA,
    BETA,
    GRAD_CLIP,
    HEADS,
    HIDDEN,
    LATENT,
    LR,
    MULTIPLE,
    N_EPOCHS,
    N_HVG,
    RADIUS,
    SEED,
    SMOOTH_RADIUS,
    UPSTREAM_COMMIT,
    WEIGHT_DECAY,
)
from statools.stax._readout import _score_labels
from statools.stax._record_params import _params_record
from statools.stax._train import _smooth, _train
from statools.stax._write import _write

RESULT = StaxResult

METHOD = _methods.MethodSpec(
    verb="domain",
    method="stax",
    link_inputs={"spatial": {"spatial_key": "source.key",
                              "radius": "params.radius"}},
    result_roles={
        "domain": ("obs", "STAX_domain", False),
        "domain_smoothed": ("obs", "STAX_domain_smoothed", False),
        "embedding": ("obsm", "STAX", False),
        "imputed": ("layers", "STAX_impute", False),
        "summary": ("uns", "STAX_summary", False),
    },
)
_methods.register(METHOD, WRITES, OPTIONAL_WRITES, module=__name__)

__all__ = [
    "ALPHA",
    "BETA",
    "GRAD_CLIP",
    "HEADS",
    "HIDDEN",
    "LATENT",
    "LR",
    "MULTIPLE",
    "N_EPOCHS",
    "N_HVG",
    "OPTIONAL_WRITES",
    "RADIUS",
    "RESULT",
    "SEED",
    "SMOOTH_RADIUS",
    "UPSTREAM_COMMIT",
    "WEIGHT_DECAY",
    "WRITES",
    "StaxResult",
    "_build_graph",
    "_params_record",
    "_prepare",
    "_read_input",
    "_score_labels",
    "_smooth",
    "_train",
    "_truth_mask",
    "_write",
    "stax",
]


@tool
def stax(
    data: Annotated[Any, Param(
        description="AnnData-like object with obs/obsm/layers and spot "
                    "coordinates, or a dict with 'x' (n x G float32 counts), "
                    "'coords' (n x 2), and optionally 'genes' and 'truth'.")],
    *,
    spatial_key: Annotated[str, Param(
        description="obsm key holding the spot coordinates, in the slice's own "
                    "coordinate units. Exactly two columns are used.")] = "spatial",
    n_domains: Annotated[int, Param(
        description="Number of domains the mclust EEE fit is asked for. The "
                    "default is the tutorial's count for eight of its twelve "
                    "DLPFC sections; 151669-151672 use 5, so pass 5 for those "
                    "to reproduce the published per-slice number.",
        ge=2, le=20,
        basis={"kind": "claim", "evidence": [
            "an obs column whose levels you would accept as the answer",
            "the tutorial's count, so an ARI is comparable to a published one",
            "a stated biological prior"]})] = 7,
    radius: Annotated[int, Param(
        description="Radius-graph cutoff in coordinate units. The default is "
                    "the tutorial's rad_cutoff=150 on Visium pixels; a slice in "
                    "another unit whose graph's median degree leaves [2, 30] is "
                    "refused with a radius measured on this slice.",
        ge=1, le=1000, unit="coordinate units",
        basis={"kind": "claim", "evidence": [
            ("tools/run_l2_stax.py builds the twelve DLPFC slices at "
             "cutoff_list=[150], the tutorial's value"),
            ("on DLPFC 151507 the port's graph at 150 is the tutorial's "
             "spatial_net plus one self-loop per spot")]})] = RADIUS,
    n_epochs: Annotated[int, Param(
        description="Training epochs, the tool's whole budget. The model's "
                    "learning-rate schedule is driven by this value (a linear "
                    "warm-up over the first 10% then a linear decay), so a "
                    "pilot cuts it and the schedule shortens with it.",
        ge=10, le=5000,
        basis={"kind": "claim", "evidence": [
            ("tools/run_l2_stax.py's measured protocol: 300 epochs at seed 0 "
             "for the twelve-slice 0.5143 raw / 0.5407 smoothed row"),
            "the tutorial's STA.model.STAX(n_epoch=300)"]})] = N_EPOCHS,
    n_hvg: Annotated[int, Param(
        description="Genes kept before any model work; the latent and the "
                    "imputed matrix cover only these. Clamped to the gene "
                    "count.",
        ge=500, le=10000,
        basis={"kind": "claim", "evidence": [
            ("the tutorial's process_adata(n_top_features=5000) with "
             "seurat_v3 on the raw counts"),
            "tools/run_l2_stax.py prepares 5,000 genes"]})] = N_HVG,
    hvg_flavor: Annotated[str, Param(
        description="'seurat_v3' ranks raw counts with scanpy's LOESS and is "
                    "the tutorial's selection; 'seurat' ranks normalised "
                    "variance and needs only numpy. The two select different "
                    "gene sets, so they are not spellings of one choice.",
        choices=("seurat", "seurat_v3"),
        basis={"kind": "claim", "evidence": [
            ("upstream STA/preprocess/data.py:97 calls "
             "highly_variable_genes(..., flavor='seurat_v3') on the raw "
             "counts"),
            ("tools/run_l2_stax.py measured with 'seurat_v3'; the 0.5143 is "
             "not a 'seurat' number")]})] = "seurat_v3",
    seed: Annotated[int, Param(
        description="Seed for the initial weights and the per-step sampling "
                    "noise; same-seed runs repeat on this device path.",
        basis={"kind": "claim", "evidence": [
            "the tutorial's STA.model.STAX(random_seed=0)",
            "tools/run_l2_stax.py's default is seed 0"]})] = SEED,
    cluster: Annotated[str, Param(
        description="Clustering engine that turns the latent into domains. "
                    "'mclust_eee' is the engine the tutorials use and the L2 "
                    "driver measured. A callable is a test hook only and must "
                    "be named with cluster_name.",
        choices=_clustering.ENGINES)] = _clustering.DEFAULT_ENGINE,
    cluster_name: Annotated[str | None, Param(
        description="Name recorded for a custom cluster callable. Required "
                    "when cluster is callable and refused when cluster names a "
                    "built-in engine.")] = None,
    smooth_radius: Annotated[int, Param(
        description="Neighbours in the majority vote over the partition: each "
                    "spot takes the most common label among this many nearest "
                    "spots, ties to the nearer neighbour. The default is "
                    "mclust_R's radius=50, the readout the tutorial prints; "
                    "the raw partition is returned alongside it, never "
                    "replacing it.",
        ge=1, le=500,
        basis={"kind": "claim", "evidence": [
            ("upstream STA/tools/clustering.py:48 mclust_R(..., radius=50, "
             "smooth=True)"),
            ("tools/run_l2_stax.py smooths with radius 50 and reports both "
             "the raw and the smoothed ARI")]})] = SMOOTH_RADIUS,
    truth_key: Annotated[str | None, Param(
        description="obs column (or dict key) with one label per spot. When "
                    "present, the summary reports the raw and smoothed ARI "
                    "against it; it is never shown to the model.")] = None,
) -> Any:
    """Split one section into spatial domains with STAX's variational graph autoencoder, and read out its latent and imputed expression.

    Use when
        - The user asks to split one section into spatial domains with a
          variational model that keeps a posterior over the latent, and wants
          the 16-d latent mean it clustered.
        - The user asks for the imputed expression the same decoder produces,
          alongside the domains.
        - The user wants the readout the STAX tutorial prints: mclust EEE over
          the latent plus the radius-50 majority smoothing, with both the raw
          and the smoothed partition kept.
        - The input is counts plus x/y coordinates with no other annotation.
    Not for
        - Marker genes per domain: use stamarker.
        - A spot x peak (spatial-ATAC) section: use seareg. LSI features are
          upstream's epigenomics input and are not part of this entry; no
          STAX-on-LSI run has been measured for this port.
        - A 3-D stack or several sections concatenated: this entry is one 2-D
          section with real coordinates, and the tutorial's multi-section
          concatenation and pseudo-coordinates are not used.
        - A section with fewer than 100 spots, or coordinates that collapse
          onto one point: the refusals say which.
        - A single model's partition without a posterior or an imputation:
          stagate is cheaper and reports one model.
    Writes
        - ``data.obs['STAX_domain']``: the raw mclust partition, 0-based.
        - ``data.obs['STAX_domain_smoothed']``: the radius-50 majority vote
          over it -- the tutorial's readout, kept next to the raw partition.
        - ``data.obsm['STAX']``: the ``(n_spots, 16)`` posterior mean (``mu``).
        - ``data.layers['STAX_impute']``: the decoder output clipped at 0, on
          the log-normalised scale, at the input's width; columns outside the
          selected HVG set are NaN, because the model covers only that set.
        - ``data.uns['STAX_summary']``: the summary the array form returns --
          the domain sizes, both ARIs when truth is supplied, the loss trace,
          the graph statistics and what is model-inferred.
        - ``data.uns['statools']``: the provenance and the run record.
        The array form returns the same arrays in a :class:`StaxResult`.

    Measured facts, and what is not claimed
        On the twelve DLPFC sections of tutorial 1 at the driver's protocol
        (5,000 ``seurat_v3`` genes on counts, the whole matrix normalised then
        subset, a Radius-150 graph, 300 epochs at seed 0, seven domains except
        five for 151669-151672, mclust EEE on the 16-d latent mean, radius-50
        smoothing) the port's mean ARI is 0.5143 raw / 0.5407 smoothed against
        the same twelve slices through upstream's ``Model.fit`` at 0.5305 /
        0.5579. The paired mean delta is -0.016 raw and -0.017 smoothed over a
        ``|delta|`` median of 0.054, and the sides cross per slice (151509:
        0.462 vs 0.697; 151670: 0.353 vs 0.255); the tutorial's printed 0.5763
        sits 0.018 above the rerun. The partitions agree at ARI 0.654 raw /
        0.705 smoothed (spread 0.506-0.893), so the 0.8 agreement bar holds on
        two slices, not in general. The honest claim is the same envelope as
        the rerun, not a match to the paper. This entry does not claim a
        held-out correlation for the imputed matrix, a run-to-run envelope
        beyond seeds 0/1/2 on 151507 (the port moved 0.055 there; upstream
        moved 0.02 at one seed), or that the latent beats a PCA.

    The default ``n_domains=7`` is the tutorial's count for eight of the twelve
    sections; 151669-151672 use 5. Radius is the tutorial's Visium-pixel 150
    rather than a derived value, so another platform is refused with a radius
    measured on that slice. Clustering is ``mclust_eee`` through
    ``mclust_py`` (both sides of the L2 row used it), not R's ``mclust_R``.
    The smoothing is the same majority rule reimplemented on the shared chunked
    distance pass where upstream calls sklearn's k-NN; on exact distance ties
    the neighbour order, and so a spot's label, can differ. LSI features are
    not in this entry.

    >>> import numpy as np
    >>> gx, gy = np.meshgrid(np.arange(12) * 100.0, np.arange(10) * 100.0)
    >>> coords = np.stack([gx.ravel(), gy.ravel()], axis=1)
    >>> rng = np.random.RandomState(0)
    >>> x = rng.poisson(2.0, size=(120, 300)).astype(np.float32)
    >>> blob = np.repeat(np.arange(3), 40)
    >>> x[:, :60] += blob[:, None] * 3.0
    >>> res = stax({"x": x, "coords": coords}, n_domains=3, n_epochs=10,
    ...            n_hvg=500, hvg_flavor="seurat",
    ...            cluster=lambda z, k: blob, cluster_name="test_blob")
    >>> res.latent.shape, res.domain.shape, res.impute.shape
    ((120, 16), (120,), (120, 300))
    >>> res.provenance["tool"], res.provenance["seed"]
    ('stax', 0)
    """
    t0 = time.perf_counter()

    # Refuse an unknown engine or an unnamed callable before the training
    # budget is spent on a latent nothing will partition.
    cluster_engine = _clustering.resolve(cluster, name=cluster_name)[1]
    cluster_rule = ("caller-supplied callable" if callable(cluster)
                    else _record.rule_for(stax, "cluster", cluster))
    if radius is None or int(radius) < 1:
        raise ToolError(
            "implausible_radius", f"radius={radius!r} is not positive",
            fix="pass radius=150, the tutorial's Visium-pixel value",
            retry_with={"radius": RADIUS},
        )
    if smooth_radius is None or int(smooth_radius) < 1:
        raise ToolError(
            "implausible_radius",
            f"smooth_radius={smooth_radius!r} is not a positive neighbour "
            "count",
            fix="pass smooth_radius=50, mclust_R's default readout",
            retry_with={"smooth_radius": SMOOTH_RADIUS},
        )
    # A budget that cannot run is refused before the device is built; the
    # signature's ranges catch a normal call, this catches a direct one.
    # ``invalid_experiment`` is the closest existing code (as stamapper
    # documents): the configuration cannot produce a result, and the retry is
    # the tool's default.
    if int(n_epochs) < 1:
        raise ToolError(
            "invalid_experiment", f"n_epochs={n_epochs!r}; the floor is 1",
            fix="pass n_epochs=300, the L2 driver's budget",
            retry_with={"n_epochs": N_EPOCHS},
        )
    if int(n_domains) < 2:
        raise ToolError(
            "invalid_experiment", f"n_domains={n_domains!r}; the floor is 2",
            fix="pass n_domains=7, the tutorial's count",
            retry_with={"n_domains": 7},
        )

    x, coords, target, n_vars, _gene_names, truth = _read_input(
        data, spatial_key, truth_key)

    xs, gene_idx = _prepare(x, int(n_hvg), hvg_flavor)
    k = int(gene_idx.size)

    src, dst, degree, median_degree = _build_graph(coords, int(radius))
    graph_stats = {
        "radius": int(radius),
        "edges": int(src.size),
        "median_degree": float(median_degree),
        "isolated_spots": int((degree == 0).sum()),
        "nn_p50": None,
    }

    latent, rec, tracers, device = _train(
        xs, src, dst, int(n_epochs), int(seed))
    retry = {"n_epochs": 10} if int(n_epochs) > 10 else None
    require_finite(latent, "the STAX latent", retry_with=retry)
    require_finite(rec, "the STAX decoder output", retry_with=retry)
    impute = np.ascontiguousarray(np.maximum(rec, 0.0))

    domain, clustering = _clustering.cluster(
        latent, int(n_domains), cluster, name=cluster_name)
    domain = np.asarray(domain, np.int64)
    domain_smoothed, changed = _smooth(
        domain, coords, int(smooth_radius))
    ari = _score_labels(domain, domain_smoothed, truth)

    summary = {
        "n_spot": int(x.shape[0]),
        "n_gene_used": k,
        "n_gene_input": int(x.shape[1]),
        "domains": {str(int(v)): int((domain == v).sum())
                    for v in np.unique(domain)},
        "domains_smoothed": {str(int(v)): int((domain_smoothed == v).sum())
                             for v in np.unique(domain_smoothed)},
        "labels_changed_by_smoothing": int(changed),
        "clustering": clustering,
        "ari": ari,
        "graph": graph_stats,
        "training": {
            "epochs": int(n_epochs),
            "latent_shape": [int(x.shape[0]), LATENT],
            "recon_loss_first": round(float(tracers["recon_first"]), 6),
            "recon_loss_last": round(float(tracers["recon_last"]), 6),
            "kl_first": round(float(tracers["kl_first"]), 6),
            "kl_last": round(float(tracers["kl_last"]), 6),
            "schedule": "linear warm-up over the first 10% then linear decay",
            "loss_note": "the 'first' values are the untrained model after "
                         "one forward; kl_first is the initial log-variance "
                         "head and can be large before it settles",
        },
        "impute": {
            "layer": "STAX_impute",
            "shape": [int(v) for v in impute.shape],
            "all_finite": bool(np.isfinite(impute).all()),
            "clipped_at_zero": True,
            "min": float(impute.min()),
            "max": float(impute.max()),
        },
        "evidence": {
            "input": "measured counts and coordinates; the input is not "
                     "imputed into X",
            "graph": "measured radius graph on this slice",
            "latent": "model-inferred (STAX encoder posterior mean, mu)",
            "impute": "model-inferred (STAX decoder, clipped at 0); no "
                      "held-out correlation for this matrix has been measured",
            "domain": "model-inferred (mclust EEE over the latent, not over "
                      "expression)",
            "domain_smoothed": "model-inferred (radius-majority vote over the "
                               "raw partition; the tutorial's readout)",
        },
        "device": device,
    }
    # One ruled table: the record carries it, and ``params`` below is its
    # values only, so a default and its rule cannot drift apart.
    record_params = _params_record(
        spatial_key, n_domains, radius, graph_stats, tracers, n_epochs,
        n_hvg, hvg_flavor, k, seed, cluster_engine, smooth_radius, changed,
        cluster_rule)
    provenance = {
        "tool": "stax",
        "version": __version__,
        "seed": int(seed),
        "params": _record.flat(record_params),
        "model": {"h_dim": HIDDEN, "multiple": MULTIPLE, "heads": HEADS,
                  "latent": LATENT, "lr": LR, "weight_decay": WEIGHT_DECAY,
                  "grad_clip": GRAD_CLIP, "alpha": ALPHA, "beta": BETA},
        "device": device,
        "upstream_commit": UPSTREAM_COMMIT,
        "graph": graph_stats,
        "smoothing": "radius-majority vote (mclust_R's default readout)",
        "runtime_s": round(time.perf_counter() - t0, 3),
    }
    provenance["record"] = _record.build(
        tool="stax",
        params=record_params,
        inputs={"x": _record.digest(x), "coords": _record.digest(coords),
                **({"truth": _record.digest(np.asarray(truth))}
                   if truth is not None else {})},
        outputs={
            "latent": _record.digest(latent),
            "impute": _record.digest(impute),
            "domain": _record.digest(domain),
            "domain_smoothed": _record.digest(domain_smoothed),
        },
        device=device,
        model_inferred=("latent", "impute", "domain", "domain_smoothed"),
        determinism={
            "class": "seed_sensitive",
            "note": "one RandomState(seed) draws the weights; the kernel "
                    "draws a fresh sampling noise per forward from seed+1, as "
                    "upstream's ambient torch RNG does. The L2 driver measured "
                    "the twelve-slice mean ARI at 0.5143 raw / 0.5407 "
                    "smoothed at seed 0 (upstream Model.fit 0.5305 / 0.5579); "
                    "the port moved 0.055 across seeds 0/1/2 on 151507 and "
                    "upstream 0.02 run to run, and no wider envelope has been "
                    "measured",
        },
        upstream_commit=UPSTREAM_COMMIT,
    )

    if target is None:  # the array form
        return StaxResult(
            latent=latent, impute=impute, domain=domain,
            domain_smoothed=domain_smoothed, gene_index=gene_idx,
            summary=summary, provenance=provenance)
    _write(target, latent, impute, domain, domain_smoothed, gene_idx,
           n_vars, summary, provenance)
    return target

