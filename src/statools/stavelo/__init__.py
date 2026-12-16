"""STAVELO's entry point: a rate head, two cosines, a velocity field.

One stage per module: the inputs (``_input``), the preprocessing and graph
(``_features``), the observed moments and the model (``_train``), the readouts
(``_readout``) and the write-back (``_write``). The design notes live in
``_notes``; this file keeps the contract: the typed entry point, its ``Result``
and ``WRITES``.
"""
from __future__ import annotations

import time
from typing import Annotated, Any

import numpy as np

from statools import _methods
from statools import _runrecord as _record
from statools._numeric import require_finite
from statools._registry import tool
from statools._schema import Param
from statools._version import __version__
from statools.errors import ToolError
from statools.stavelo._contract import (
    OPTIONAL_WRITES,
    WRITES,
    StaveloResult,
)
from statools.stavelo._features import (
    _build_graph,
    _equal_width_bins,
    _integer_valued,
    _prepare,
    _seurat_dispersion,
    _shared_counts,
)
from statools.stavelo._input import _read_input
from statools.stavelo._notes import (
    GRAD_CLIP,
    HIDDEN,
    LR,
    TERM_W,
    UPSTREAM_COMMIT,
    WEIGHT_DECAY,
)
from statools.stavelo._readout import _cos_rows, _fit_summary
from statools.stavelo._record_params import _params_record
from statools.stavelo._train import _moments, _neighbour_mean, _train
from statools.stavelo._write import _write

RESULT = StaveloResult

METHOD = _methods.MethodSpec(
    verb="dynamics",
    method="stavelo",
    link_inputs={"spatial": {"spatial_key": "source.key",
                              "radius": "params.radius"}},
    result_roles={
        "velocity": ("layers", "STAVelo_velocity", False),
        "rates": ("obsm", "STAVelo_rates", False),
        "latent": ("obsm", "STAVelo_latent", False),
        "genes": ("uns", "STAVelo_genes", False),
        "summary": ("uns", "STAVelo_summary", False),
    },
)
_methods.register(METHOD, WRITES, OPTIONAL_WRITES, module=__name__)

__all__ = [
    "OPTIONAL_WRITES",
    "RESULT",
    "WRITES",
    "StaveloResult",
    "_build_graph",
    "_cos_rows",
    "_equal_width_bins",
    "_integer_valued",
    "_moments",
    "_neighbour_mean",
    "_params_record",
    "_prepare",
    "_read_input",
    "_seurat_dispersion",
    "_shared_counts",
    "_write",
    "stavelo",
]


@tool
def stavelo(
    data: Annotated[Any, Param(
        description="AnnData-like object with obs/obsm/layers, spot "
                    "coordinates in obsm[spatial_key] and raw counts in "
                    "layers['spliced'] and layers['unspliced'], or a dict with "
                    "'spliced', 'unspliced' (n x G counts), 'coords' (n x 2) "
                    "and optionally 'genes'.")],
    *,
    spatial_key: Annotated[str, Param(
        description="obsm key holding the spot coordinates, in the slice's own "
                    "coordinate units. Exactly two columns are used; the "
                    "radial graph is built from them.")] = "spatial",
    n_hvg: Annotated[int, Param(
        description="Genes the model, the rates and the velocity cover. The "
                    "shared-count filter runs first, so the subset is drawn "
                    "from the genes that survive it; clamped to that count.",
        ge=100, le=10000,
        basis={"kind": "claim", "evidence": [
            ("the tutorial calls filter_and_normalize(min_shared_counts=2, "
             "n_top_genes=1000)"),
            ("tools/run_l2_stavelo.py prepares 1,000 genes, which is the "
             "tutorial's own gene count")]})] = 1000,
    min_shared_counts: Annotated[int, Param(
        description="A gene survives when its spliced+unspliced total over "
                    "the spots where both layers are positive reaches this "
                    "(scvelo's filter_genes sums the two layers on the "
                    "intersection of their >0 masks, not each total alone). 2 "
                    "is the Visium and slide-seq tutorials' value; the "
                    "Stereo-seq tutorials pass 1. It is a per-platform prior, "
                    "not a measurement of this slice, so name the tutorial you "
                    "followed.",
        ge=1, le=100,
        basis={"kind": "claim", "evidence": [
            ("stavelo/T1_Human_DLPFC_Visium_151676.md:86 passes "
             "min_shared_counts=2"),
            ("the Stereo-seq tutorials pass 1; the card keeps 2 as the default "
             "so earlier runs reproduce")]})] = 2,
    radius: Annotated[float, Param(
        description="Radius-graph cutoff in coordinate units. The default is "
                    "the tutorial's rad_cutoff=150 on Visium pixels, where the "
                    "L2 run's graph is the tutorial's own 19,954 edges; on "
                    "another platform 150 may be the wrong unit, and a graph "
                    "whose median degree leaves [2, 30] is refused with a "
                    "radius measured on this slice instead.",
        ge=1.0, le=2000.0, unit="coordinate units",
        basis={"kind": "scale", "from": "nn_p50", "factor": [1.1, 3],
               "aim": [1.5, 2.5]})] = 150.0,
    n_epochs: Annotated[int, Param(
        description="Velocity-model epochs; each epoch is one full-batch "
                    "forward, backward and Adam step. The default is the "
                    "authors' 1000, which is also the budget the L2 row was "
                    "measured at; a pilot run cuts it to the floor.",
        ge=10, le=5000,
        basis={"kind": "claim", "evidence": [
            ("the tutorial's train_STAVelo call passes no n_epochs, so it runs "
             "the 1000 the signature declares"),
            ("tools/run_l2_stavelo.py measured the row at 1000 epochs in "
             "6.9 s")]})] = 1000,
    lr: Annotated[float, Param(
        description="Adam learning rate for the velocity model.",
        ge=1e-5, le=1.0,
        basis={"kind": "claim", "evidence": [
            ("train_STAVelo's lr default is 1e-3 and the tutorial does not "
             "override it")]})] = LR,
    seed: Annotated[int, Param(
        description="Seed for the encoder's initial weights. Every step is "
                    "full-batch with no dropout, so a same-seed repeat draws "
                    "the same weights and the steps carry no further "
                    "randomness.",
        basis={"kind": "claim", "evidence": [
            "stavelo/T1_Human_DLPFC_Visium_151676.md:118 passes random_seed=1234",
            "tools/run_l2_stavelo.py constructs the model with seed 1234"]})] = 1234,
) -> Any:
    """Infer a spatial RNA velocity field: a rate head and two cosine terms on a spot graph.

    Use when
        - The user asks in which direction cells move across a section and the
          data carries spliced and unspliced counts in two aligned layers.
        - The user wants the gene-space velocity, not a summary score: the
          predicted ``ds`` is written per gene, next to the ``alpha``/``beta``/
          ``gamma`` rates that produce it.
        - The user wants to re-run the tutorial's model on their own section:
          the defaults are the tutorial's parameters and the graph is the
          tutorial's radius graph.
    Not for
        - Arrows, a transition matrix, pseudotime, terminal states or latent
          time: those are scvelo's downstream (``velocity_graph``,
          ``velocity_pseudotime``, ``terminal_states``, ``STAVelo.temporal``)
          and are not ported here; this entry ends at the velocity.
        - A section without both layers: ``layers['spliced']`` and
          ``layers['unspliced']`` are the model's two inputs, so its
          absence is refused rather than replaced by an expression-only path.
        - Spatial domains, marker genes or a cell-type call: use stagate,
          stamarker or stascan.
        - A gene axis far wider than the selected set: both layers are
          densified at the input's gene width before the shared-count filter,
          so peak memory grows with the input rather than with the model. The
          spot axis is linear now (the moments accumulate along the edge
          list), not quadratic.
    Writes
        - ``data.layers['STAVelo_velocity']``: ``(n_spots, n_vars)`` predicted
          ``ds`` at the input's width; columns outside the selected gene set
          are NaN, because the model covers only that set. Upstream's own
          velocity layer.
        - ``data.obsm['STAVelo_rates']``: ``(n_spots, 3*n_gene)`` --
          ``alpha | beta | gamma`` as three blocks, upstream's rate
          embedding, on the selected genes in
          ``uns['STAVelo_genes']`` order.
        - ``data.obsm['STAVelo_latent']``: the ``(n_spots, 30)`` encoder
          bottleneck (upstream's rep_2 embedding).
        - ``data.uns['STAVelo_genes']``: the selected genes' labels, or their
          column indices when the object carries no ``var_names``.
        - ``data.uns['STAVelo_summary']``: the same summary the array form
          returns -- the gene filter, the losses, the fit, the graph and what
          is model-inferred.
        The array form returns the same arrays in a :class:`StaveloResult`.

    Measured facts, and what is not claimed
        On the tutorial's DLPFC 151676 slice the structural bar is met exactly
        (``tools/run_l2_stavelo.py``): 3,430 spots, 19,954 directed edges at
        ``rad_cutoff=150`` and 1,000 genes, which are the tutorial's own
        3430 / 19954 / 1000, in 1,000 epochs in 9.4 s of epoch loop (36.7 s
        when the GPU was shared; the fit is unchanged). The fit is a mean cosine
        of 0.660 on ``ds`` and 0.942 on ``du`` against the observed moments, and
        the field's smoothness (the velocity against its neighbourhood mean) is
        0.618; this entry at the defaults below gives 0.655 / 0.943 / 0.612 on
        the same spot set, the residual being its float32 training path -- the
        observed moments are now the driver's own arithmetic (float64, edge by
        edge), and the two targets agree to float32 rounding. The tutorial prints
        no accuracy -- it draws the velocity field and a ``velocity_graph`` --
        so this entry does not claim
        one: the cosines are the quantity the loss optimises and the smoothness
        is a property it does not ask for, and neither is an independent
        accuracy. No arrow direction, pseudotime, transition matrix or stage
        comparison is claimed; no run-to-run envelope has been measured.

        The spot set is yours: the tutorial's run starts from its loom
        intersected with the annotated Visium spots (3,430 of the file's 3,455
        rows), while this entry trains on every row passed and keeps the input's
        order. Passing the file's raw 3,455 rows reproduces neither the graph
        nor the fit, and the spots whose layers are all zero are counted in the
        summary rather than dropped.

    >>> import numpy as np
    >>> gx, gy = np.meshgrid(np.arange(12) * 100.0, np.arange(10) * 100.0)
    >>> coords = np.stack([gx.ravel(), gy.ravel()], axis=1)
    >>> rng = np.random.RandomState(0)
    >>> s = rng.poisson(2.0, size=(120, 300)).astype(np.float32)
    >>> u = rng.poisson(1.0, size=(120, 300)).astype(np.float32)
    >>> s[:, :30] += 3.0
    >>> res = stavelo({"spliced": s, "unspliced": u, "coords": coords},
    ...               n_epochs=10, n_hvg=500)
    >>> res.velocity.shape, res.rates.shape, res.latent.shape
    ((120, 300), (120, 900), (120, 30))
    >>> res.provenance["tool"], res.provenance["seed"]
    ('stavelo', 1234)
    """
    t0 = time.perf_counter()

    # Refuse a radius that cannot be a distance before any device work: a
    # negative or null cutoff builds no graph and the message pass has nothing
    # to attend to.
    if radius is None or not np.isfinite(radius) or float(radius) <= 0:
        raise ToolError(
            "implausible_radius",
            f"radius={radius!r}; a radius graph needs a positive, finite cutoff",
            fix="pass radius=150, the tutorial's Visium-pixel value",
            retry_with={"radius": 150.0},
        )

    spliced, unspliced, coords, target, n_vars, gene_names = _read_input(
        data, spatial_key)
    n = int(spliced.shape[0])

    s, u, gene_idx, genes_passing = _prepare(
        spliced, unspliced, int(n_hvg), int(min_shared_counts))
    k = int(gene_idx.size)

    radius_used = float(radius)
    src, dst, degree, median_degree = _build_graph(coords, radius_used)
    ds_obs, du_obs, moment_stats = _moments(s, u, src, dst, coords)

    # Upstream's X_concatenated is [unspliced | spliced] (utils.py,
    # Transfer_pytorch_Data): the first F columns are u, so w1's first F rows
    # are the unspliced block. The order is part of the model's input.
    x = np.concatenate([u, s], axis=1)

    velocity, du_pred, rates, latent, losses, device = _train(
        x, src, dst, s, u, ds_obs, du_obs, n, k, int(n_epochs), int(seed),
        float(lr))

    retry = {"n_epochs": 10} if int(n_epochs) > 10 else {"seed": int(seed) + 1}
    require_finite(velocity, "the predicted ds", retry_with=retry)
    require_finite(du_pred, "the predicted du", retry_with=retry)
    require_finite(rates, "the alpha/beta/gamma rates", retry_with=retry)
    require_finite(latent, "the encoder latent", retry_with=retry)

    fit = _fit_summary(velocity, du_pred, ds_obs, du_obs, src, dst)
    zero_spots = int((~np.any(spliced != 0, axis=1)
                      & ~np.any(unspliced != 0, axis=1)).sum())
    graph_stats = {
        "radius": float(radius_used),
        "edges": int(src.size),
        "edges_without_loops": int((src != dst).sum()),
        "median_degree": float(median_degree),
        "isolated_spots": int((degree == 0).sum()),
    }
    summary = {
        "n_spot": n,
        "n_gene": k,
        "n_gene_input": int(spliced.shape[1]),
        "input": {
            "integer_valued": bool(_integer_valued(spliced)
                                   and _integer_valued(unspliced)),
            "zero_layer_spots": zero_spots,
            "note": "the shared-count filter and the per-layer median scaling "
                    "run on the layers as given; a matrix that was already "
                    "normalised is scaled again, and its "
                    "integer_valued=false is the only trace of that",
        },
        "gene_filter": {
            "min_shared_counts": int(min_shared_counts),
            "genes_passing": int(genes_passing),
            "genes_selected": k,
            "rule": "sum of spliced+unspliced over spots where both layers are "
                    "positive >= min_shared_counts, then the top n_hvg by "
                    "Seurat dispersion on the unlogged spliced matrix scaled "
                    "to its median pre-filter library size (log(var/mean), "
                    "20 equal-width bins over log1p(mean), z-score per bin)",
        },
        "training": {
            "epochs": int(n_epochs),
            "loss_first": round(float(losses[0]), 6),
            "loss_last": round(float(losses[-1]), 6),
            "loss_last5_mean": round(float(np.mean(losses[-5:])), 6),
            "hidden": list(HIDDEN),
            "lr": float(lr),
            "weight_decay": WEIGHT_DECAY,
            "grad_clip": GRAD_CLIP,
            "term_weights": list(TERM_W),
        },
        "fit": fit,
        "moments": moment_stats,
        "graph": graph_stats,
        "evidence": {
            "input": "measured counts and coordinates in two layers; the "
                     "input is not imputed",
            "graph": "measured radius graph on this slice",
            "observed_moments": "measured from the input: W @ X - X with W the "
                                "row-normalised inverse-distance neighbour mean "
                                "over the radius edges without self-loops",
            "velocity": "model-inferred (STAVelo's rate head); not a measured "
                        "derivative",
            "rates": "model-inferred (softplus of the decoder's output, split "
                     "into alpha|beta|gamma)",
            "latent": "model-inferred (the encoder's 30-d bottleneck)",
            "fit": "measured against the observed moments in this run; the "
                   "loss optimises it, so it is not an independent accuracy",
            "smoothness": "measured; the objective does not ask for it, and "
                          "the neighbourhood mean includes the spot's own "
                          "self-loop",
            "downstream": "not computed: velocity_graph, pseudotime, terminal "
                          "states and latent time are scvelo's and are not "
                          "ported",
        },
        "device": device,
    }
    params = _params_record(
        spatial_key, radius_used, graph_stats, n_epochs, losses, fit,
        n_hvg, min_shared_counts, genes_passing, spliced.shape[1], k,
        seed, lr)
    provenance = {
        "tool": "stavelo",
        "version": __version__,
        "seed": int(seed),
        "params": _record.flat(params),
        "model": {"hidden": list(HIDDEN), "loss": "cosine",
                  "w1": TERM_W[0], "w2": TERM_W[1],
                  "weight_decay": WEIGHT_DECAY, "grad_clip": GRAD_CLIP},
        "device": device,
        "upstream_commit": UPSTREAM_COMMIT,
        "graph": graph_stats,
        "runtime_s": round(time.perf_counter() - t0, 3),
    }
    provenance["record"] = _record.build(
        tool="stavelo",
        params=params,
        inputs={"spliced": _record.digest(spliced),
                "unspliced": _record.digest(unspliced),
                "coords": _record.digest(coords)},
        outputs={"velocity": _record.digest(velocity),
                 "rates": _record.digest(rates),
                 "latent": _record.digest(latent)},
        device=device,
        model_inferred=("velocity", "rates", "latent"),
        determinism={
            "class": "seed_sensitive",
            "note": "the encoder's weights are drawn from RandomState(seed) and "
                    "every step is full-batch with no dropout, so a same-seed "
                    "repeat on this device path is bit-exact; the L2 driver "
                    "measured one seed at 1000 epochs (cos_ds 0.660, cos_du "
                    "0.942, smoothness 0.618) and no run-to-run envelope has "
                    "been measured beyond that",
        },
        upstream_commit=UPSTREAM_COMMIT,
    )

    if target is None:  # the array form
        return StaveloResult(
            velocity=velocity, rates=rates, latent=latent, spliced=s,
            unspliced=u, gene_index=gene_idx, summary=summary,
            provenance=provenance)
    _write(target, velocity, rates, latent, gene_idx, n_vars, gene_names,
           summary, provenance)
    return target
