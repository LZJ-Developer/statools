"""STAVelo as a public entry point: a rate head, two cosines, a velocity field.

The authors' pipeline is one model and one prepended block
(``STAVelo/Train_STAVelo.py``, ``STAVelo/STAVelo.py``):

1. ``scvelo.pp.filter_and_normalize(min_shared_counts, n_top_genes)`` — keep the
   genes that appear in both layers, normalise each spot to 1e4, ``log1p``
   *both* layers, then keep the top genes by spliced dispersion. The L2 driver
   transcribed that block (``pick_genes``) because scvelo is a torch-era
   dependency this package does not take;
2. ``Cal_Spatial_Net(rad_cutoff)`` — a radius graph on the spot coordinates —
   plus ``utils.Transfer_pytorch_Data``'s ``G + I`` for message passing, and its
   ``_obs_deriv`` — ``W @ X - X`` with ``W`` the row-normalised
   inverse-distance matrix over the radius edges alone — as the target;
3. ``STAVelo.STAVelo``: conv1 attention, conv2 **plain** (``attention=False``
   returns the projection before the message pass, ``gat_conv.py:155-156``),
   conv3 tied-attention, conv4 plain, then ``softplus(x) + 1e-6`` split into
   ``alpha``/``beta``/``gamma`` and composed into ``ds = beta*u - gamma*s`` and
   ``du = alpha - beta*u``;
4. ``train_STAVelo``'s loop: Adam(``lr``, ``weight_decay``),
   ``clip_grad_norm_(5)``, and ``w1*(1 - cos(ds, ds_obs)) + w2*(1 - cos(du,
   du_obs))`` summed over spots and averaged;
5. the readout: ``layers['velocity']`` (``ds``), ``obsm['rate']`` (the
   ``alpha|beta|gamma`` triple) and ``obsm['rep_2']`` (the 30-d bottleneck).

Measured facts (``docs/acceptance.md``, ``tools/run_l2_stavelo.py``)
-------------------------------------------------------------------
On the tutorial's DLPFC 151676 slice the structural bar is met exactly: 3,430
spots, 19,954 directed edges at ``rad_cutoff=150`` and 1,000 genes -- the
tutorial's own 3430 / 19954 / 1000 -- in 1,000 epochs in 6.9 s. With them
aligned the run reports a mean cosine of 0.875 on ``ds`` and 0.926 on ``du``
against the observed moments, and a velocity-field smoothness of 0.402. Two
causes of the earlier 3,455 / 23,495 mismatch were ours and both are the
caller's to repeat: the file's 3,455 spots include 25 with no layer (the
tutorial's loom-and-annotation intersection drops them), and the 19,954 excludes
the self-loops ``Cal_Spatial_Net`` removes before printing.

This entry at its defaults, on that same spot set, reproduces them: 3,430 spots,
19,954 loop-free edges of 23,384, median degree 6.0 (5.82 per spot), 1,000 genes
from 12,273 that pass ``min_shared_counts=2``, and cos 0.875 / 0.929 / 0.400 --
the driver's three numbers within 0.003 -- in 15.7 s end to end (19.6 s on a
cold first run), where the driver's 6.9 s is the epoch loop alone.

What the tutorial does not print, and this entry does not claim
--------------------------------------------------------------
The T1 notebook prints no accuracy: it draws the velocity field and a
``velocity_graph``. This tool reports what the objective optimises (mean cosine
of the predicted ``ds``/``du`` against the observed moments) and one property it
does not ask for (spatial smoothness of the field). Neither is an independent
accuracy -- there is no anchor, and a cosine against the derivative the loss was
trained on is a fit, not a validation. It does not claim: arrow direction, a
transition matrix, pseudotime, terminal states, latent time, a cell-type call,
or any comparison with a later stage. Those are scvelo's downstream (through
``STAVelo/velocity.py`` and ``STAVelo/temporal.py``) and are not ported: this
entry ends at the gene-space velocity. No run-to-run envelope has been measured;
the L2 row is one seed's numbers.

The spot set is the caller's. The tutorial's run starts from its loom
intersected with the annotated Visium spots (3,430 of the file's 3,455); this
entry trains on every row it is given, in the input's order, so passing the
file's raw 3,455 rows reproduces neither the 19,954-edge graph nor the 0.875.

Deviations from the authors' configuration, all recorded
-------------------------------------------------------
* the two layers are read from ``adata.layers['spliced']``/``['unspliced']``,
  not from a Velocyto loom (``sc.read_loom``); producing them is the caller's
  step, and the tutorial's loom-and-annotation spot filter is not applied;
* every spot keeps a row: upstream's ``train_STAVelo`` drops spots absent from
  ``Spatial_Net`` and ``Transfer_pytorch_Data`` refuses a cell with no
  neighbour, while this entry keeps the input's rows aligned and records the
  spots whose layers are all zero;
* ``moments`` (``Ms``/``Mu``, the smoothed moments scvelo's velocity graph
  walks) is not computed: the model trains on ``utils._obs_deriv`` of the
  normalised layers, which is what upstream's own trainer feeds it;
* the observed moments' weight matrix is dense (``n x n`` float32, 47 MB at the
  tutorial's 3,430 spots) where the driver used a sparse one: same arithmetic,
  and the price is quadratic memory, so a slice far above 10,000 spots does not
  fit;
* the two layers are densified at the input's full gene width before the
  shared-count filter, where the driver filtered sparse matrices: peak memory is
  ``n_spots x n_genes_in`` float32 per layer -- 962 MB each on the tutorial
  file's 70,116 genes, of which the model keeps 1,000 -- and the velocity layer
  is written at that width again;
* ``prep.normalise`` divides by the row total and scales by 1e4 in float32 where
  the driver multiplied by the reciprocal in float64; the difference is
  float32's last bit (4.8e-7 on a Poisson(2) matrix) and it reaches the fit
  through training;
* ``loss_type='mse'`` and ``model='KNN'`` are not ported: the port implements
  the cosine objective and the radius graph, which are the tutorial's and the
  only ones with a measured run. A KNN graph would be an unmeasured protocol.

Two input forms, one result, as in every other entry point: an AnnData-like
object (``obs``/``obsm``/``layers``, duck-typed) is written in place; a dict of
arrays with ``spliced``, ``unspliced`` and ``coords`` returns a
:class:`StaveloResult`. There is no ``n_domains``: this tool does not cluster.
"""
from __future__ import annotations

import inspect
import time
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Annotated, Any

import numpy as np

from statools import _graph
from statools import _runrecord as _record
from statools import prep as _prep
from statools._registry import tool
from statools._schema import Param
from statools.errors import ToolError

# ``train_STAVelo(hidden_dims=[512, 30, 512])``: the encoder is four layers and
# upstream prepends the gene count, so the model sees F -> 512 -> 30 -> 512 ->
# 3F (STAVelo/STAVelo.py:17-27). The L2 driver passes the same triple.
HIDDEN = (512, 30, 512)

# ``train_STAVelo``'s optimiser defaults, which the tutorial call does not
# override and the L2 driver passes unchanged: Adam lr 1e-3, weight_decay 1e-4,
# clip_grad_norm_(5), and the two cosine terms weighted 1 and 1 (w1, w2).
LR = 1e-3
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 5.0
TERM_W = (1.0, 1.0)

# scvelo's ``filter_and_normalize`` target sum, the same 1e4 the rest of the
# package normalises to.
TARGET_SUM = 1e4

# The two layers upstream's trainer refuses to run without
# (Train_STAVelo.py:83-84) and the card names (config/tools/stavelo.json).
SPLICED = "spliced"
UNSPLICED = "unspliced"

# A ratio of |ds| to |s| below this means the neighbour mean collapsed onto the
# spot itself and the target is cancellation noise. The L2 driver refuses a run
# at this ratio; the constant is its guard.
NOISE_RATIO = 1e-3

# The commit the vendored, patched source is pinned to (upstream/MANIFEST.json).
UPSTREAM_COMMIT = "26af281f07aff0c90bc95336acdbae4211b31041"


@dataclass
class StaveloResult:
    """What the array form returns: the velocity, its rates, and what it saw.

    ``velocity`` is ``(n, k)`` -- ``ds = beta*u - gamma*s``, the matrix upstream
    writes as ``layers['velocity']``. ``rates`` is ``(n, 3k)``: ``alpha`` in the
    first ``k`` columns, ``beta`` in the next, ``gamma`` in the last, which is
    upstream's ``obsm['rate']`` layout. ``latent`` is the encoder's ``(n, 30)``
    bottleneck (``obsm['rep_2']``). ``spliced``/``unspliced`` are the
    log-normalised matrices the model trained on, so ``beta*u - gamma*s`` can be
    recomputed from the result; ``gene_index`` maps their columns to the input's
    own gene positions.
    """

    velocity: np.ndarray
    rates: np.ndarray
    latent: np.ndarray
    spliced: np.ndarray
    unspliced: np.ndarray
    gene_index: np.ndarray
    summary: dict
    provenance: dict


def _package_version() -> str:
    try:
        return version("statools")
    except PackageNotFoundError:  # a checkout that was never installed
        return "0+unknown"


def _rule(name, value) -> str:
    """Whether ``value`` is the signature's default, carried through unchanged."""
    dflt = inspect.signature(stavelo).parameters[name].default
    return "tool default (unchanged)" if value == dflt else "caller"


def _radius_rule(radius) -> str:
    """150 is the tutorial's Visium-pixel cutoff unless the caller changed it."""
    dflt = inspect.signature(stavelo).parameters["radius"].default
    return ("the tutorial's rad_cutoff=150 on Visium pixels"
            if radius == dflt else "caller")


def _epochs_rule(n_epochs) -> str:
    """Here the default is the row's budget, not a tracer: the row is at 1000."""
    dflt = inspect.signature(stavelo).parameters["n_epochs"].default
    return ("the authors' default and the L2 row's budget (1000 epochs); the "
            "row's 0.875/0.926 is at this value"
            if n_epochs == dflt else "caller")


def _shared_counts_rule(min_shared_counts) -> str:
    """The filter value is a per-platform prior, so name where it came from."""
    dflt = inspect.signature(stavelo).parameters["min_shared_counts"].default
    return ("the tutorials' value for Visium and slide-seq "
            "filter_and_normalize(min_shared_counts=2); the Stereo-seq "
            "tutorials pass 1" if min_shared_counts == dflt else "caller")


def _seed_rule(seed) -> str:
    dflt = inspect.signature(stavelo).parameters["seed"].default
    return ("the tutorial's random_seed=1234 / the L2 driver's "
            "RandomState(1234)" if seed == dflt else "caller")


def _lr_rule(lr) -> str:
    dflt = inspect.signature(stavelo).parameters["lr"].default
    return ("the authors' Adam lr (train_STAVelo's default)"
            if lr == dflt else "caller")


def _params_record(spatial_key, radius, graph_stats, n_epochs, losses, fit,
                   n_hvg, min_shared_counts, genes_passing, genes_in, selected,
                   seed, lr) -> dict:
    """The params half of the record, each value next to the rule behind it.

    The evidence next to each budget is what was measured *in this run*: losing
    one spot changes the edge count, and a changed radius changes the degree.
    """
    return {
        "spatial_key": _record.param(spatial_key,
                                     _rule("spatial_key", spatial_key)),
        "radius": _record.param(
            float(radius), _radius_rule(radius),
            {"edges": int(graph_stats["edges"]),
             "median_degree": float(graph_stats["median_degree"]),
             "isolated_spots": int(graph_stats["isolated_spots"])}),
        "n_hvg": _record.param(
            int(n_hvg), _rule("n_hvg", n_hvg),
            {"selected": int(selected),
             "genes_passing_min_shared": int(genes_passing)}),
        "min_shared_counts": _record.param(
            int(min_shared_counts), _shared_counts_rule(min_shared_counts),
            {"genes_passing": int(genes_passing),
             "genes_in": int(genes_in)}),
        "n_epochs": _record.param(
            int(n_epochs), _epochs_rule(n_epochs),
            {"loss_first": round(float(losses[0]), 6),
             "loss_last": round(float(losses[-1]), 6),
             "cos_ds": round(float(fit["cos_ds"]), 6),
             "cos_du": round(float(fit["cos_du"]), 6)}),
        "lr": _record.param(float(lr), _lr_rule(lr)),
        "seed": _record.param(int(seed), _seed_rule(seed)),
        "model": _record.param(
            {"hidden": list(HIDDEN), "loss": "cosine",
             "w1": TERM_W[0], "w2": TERM_W[1],
             "weight_decay": WEIGHT_DECAY, "grad_clip": GRAD_CLIP},
            "train_STAVelo's own defaults, which its tutorial call does not "
            "override and the L2 driver passes unchanged"),
    }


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
        description="A gene survives when the smaller of its spliced and "
                    "unspliced totals reaches this. 2 is the Visium and "
                    "slide-seq tutorials' value; the Stereo-seq tutorials pass "
                    "1. It is a per-platform prior, not a measurement of this "
                    "slice, so name the tutorial you followed.",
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
        - A slice far above 10,000 spots, or a gene axis far wider than the
          selected set: the observed moments carry a dense ``n x n`` weight
          matrix and the two layers are densified at the input's gene width, so
          both grow with the input rather than with the model.
    Writes
        - ``data.layers['STAVelo_velocity']``: ``(n_spots, n_vars)`` predicted
          ``ds`` at the input's width; columns outside the selected gene set
          are NaN, because the model covers only that set. Upstream's
          ``layers['velocity']``.
        - ``data.obsm['STAVelo_rates']``: ``(n_spots, 3*n_gene)`` --
          ``alpha | beta | gamma`` as three blocks, upstream's
          ``obsm['rate']``, on the selected genes in
          ``uns['STAVelo_genes']`` order.
        - ``data.obsm['STAVelo_latent']``: the ``(n_spots, 30)`` encoder
          bottleneck (upstream's ``obsm['rep_2']``).
        - ``data.uns['STAVelo_genes']``: the selected genes' labels, or their
          column indices when the object carries no ``var_names``.
        - ``data.uns['STAVelo_summary']``: the same summary the array form
          returns -- the gene filter, the losses, the fit, the graph and what
          is model-inferred.
        - ``data.uns['statools']``: the provenance and the run record.
        The array form returns the same arrays in a :class:`StaveloResult`.

    Measured facts, and what is not claimed
        On the tutorial's DLPFC 151676 slice the structural bar is met exactly
        (``tools/run_l2_stavelo.py``): 3,430 spots, 19,954 directed edges at
        ``rad_cutoff=150`` and 1,000 genes, which are the tutorial's own
        3430 / 19954 / 1000, in 1,000 epochs in 6.9 s. The fit is a mean cosine
        of 0.875 on ``ds`` and 0.926 on ``du`` against the observed moments, and
        the field's smoothness (the velocity against its neighbourhood mean) is
        0.402; this entry at the defaults below gives 0.875 / 0.929 / 0.400 on
        the same spot set. The tutorial prints no accuracy -- it draws the
        velocity field and a ``velocity_graph`` -- so this entry does not claim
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
    _require_finite(velocity, "the predicted ds", retry_with=retry)
    _require_finite(du_pred, "the predicted du", retry_with=retry)
    _require_finite(rates, "the alpha/beta/gamma rates", retry_with=retry)
    _require_finite(latent, "the encoder latent", retry_with=retry)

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
            "note": "the shared-count filter and the per-cell normalisation "
                    "run on the layers as given; a matrix that was already "
                    "normalised is normalised again, and its "
                    "integer_valued=false is the only trace of that",
        },
        "gene_filter": {
            "min_shared_counts": int(min_shared_counts),
            "genes_passing": int(genes_passing),
            "genes_selected": k,
            "rule": "min(spliced.sum, unspliced.sum) >= min_shared_counts, then "
                    "the top n_hvg by spliced dispersion (var/mean) after "
                    "per-spot normalisation to 1e4 and log1p on both layers",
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
    provenance = {
        "tool": "stavelo",
        "version": _package_version(),
        "seed": int(seed),
        "params": {
            "spatial_key": spatial_key,
            "radius": radius_used,
            "n_hvg": k,
            "min_shared_counts": int(min_shared_counts),
            "n_epochs": int(n_epochs),
            "lr": float(lr),
            "seed": int(seed),
        },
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
        params=_params_record(
            spatial_key, radius_used, graph_stats, n_epochs, losses, fit,
            n_hvg, min_shared_counts, genes_passing, spliced.shape[1], k,
            seed, lr),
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
                    "measured one seed at 1000 epochs (cos_ds 0.875, cos_du "
                    "0.926, smoothness 0.402) and no run-to-run envelope has "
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


# ---------------------------------------------------------------- input
def _read_input(data, spatial_key):
    """``(spliced, unspliced, coords, object_or_None, n_vars, gene_names)``.

    Duck typing rather than an anndata import, as in stagate. This is the one
    entry point whose input is two matrices of the same gene axis, so the
    contract is checked on both: a width mismatch is a refusal, never a
    truncation, because the two layers' columns must name the same genes.
    """
    if all(hasattr(data, a) for a in ("obs", "obsm", "layers")):
        missing = [name for name in (SPLICED, UNSPLICED)
                   if name not in data.layers]
        if missing:
            raise ToolError(
                "missing_velocity_layers",
                f"layers has no {', '.join(repr(m) for m in missing)}; it has "
                f"{sorted(str(k) for k in data.layers) or 'none'}. This model's "
                f"two inputs are raw counts in layers['{SPLICED}'] and "
                f"layers['{UNSPLICED}']",
                fix="produce the two layers (scvelo's loom output, or the "
                    "workbench's stavelo runner) and store them on the object; "
                    "there is no expression-only path here, use stagate for "
                    "domains",
            )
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
        spliced = _prep.dense(data.layers[SPLICED])
        unspliced = _prep.dense(data.layers[UNSPLICED])
        n_vars = int(getattr(data, "n_vars", 0))  # 0: take the layers' width
        var_names = getattr(data, "var_names", None)
        gene_names = None if var_names is None else np.asarray(var_names, str)
        target = data
    else:
        if not isinstance(data, dict):
            raise ToolError(
                "invalid_data_type",
                f"expected an AnnData-like object or a dict, got "
                f"{type(data).__name__}",
                fix="pass {'spliced': counts, 'unspliced': counts, "
                    "'coords': xy}, or an object with obs/obsm/layers",
            )
        missing = [name for name in (SPLICED, UNSPLICED) if name not in data]
        if missing:
            raise ToolError(
                "missing_velocity_layers",
                f"the dict has no {', '.join(repr(m) for m in missing)}; it "
                f"has {sorted(data)}. This model's two inputs are raw counts "
                f"under '{SPLICED}' and '{UNSPLICED}'",
                fix=f"pass the two count matrices under {SPLICED!r} and "
                    f"{UNSPLICED!r} on the same gene axis",
            )
        coords = data.get("coords", data.get(spatial_key))
        if coords is None:
            raise ToolError(
                "missing_spatial",
                "the array form needs data['coords'] (n x 2 coordinates)",
                fix="pass the spot coordinates under 'coords'",
            )
        spliced = _prep.dense(data[SPLICED])
        unspliced = _prep.dense(data[UNSPLICED])
        n_vars = 0
        names = data.get("genes")
        gene_names = None if names is None else np.asarray(names, str)
        target = None

    spliced = np.asarray(spliced, np.float32)
    unspliced = np.asarray(unspliced, np.float32)
    coords = np.asarray(coords, np.float64)
    for name, matrix in ((SPLICED, spliced), (UNSPLICED, unspliced)):
        if matrix.ndim != 2:
            raise ToolError(
                "invalid_data_type",
                f"the {name} layer is {matrix.ndim}-d; expected spots x genes",
                fix="pass a 2-D count matrix per layer",
            )
    if spliced.shape != unspliced.shape:
        raise ToolError(
            "invalid_data_type",
            f"spliced is {spliced.shape} and unspliced is {unspliced.shape}; "
            "the two layers must share one spot set and one gene axis",
            fix="pass both layers on the same rows and columns (the order of "
                "your object's obs and var)",
        )
    if coords.ndim != 2 or coords.shape[0] != spliced.shape[0] or coords.shape[1] < 2:
        raise ToolError(
            "missing_spatial",
            f"coordinates have shape {coords.shape} for {spliced.shape[0]} "
            "spots; expected (n_spots, 2)",
            fix="pass one x/y row per spot",
        )
    if coords.shape[1] > 2:
        raise ToolError(
            "invalid_data_type",
            f"coordinates have {coords.shape[1]} columns; this entry's card is "
            "the 2-D section",
            fix="pass obsm['spatial'] with exactly two columns; a 3-D stack "
                "needs the workbench's 3-D card",
        )
    if not np.isfinite(coords).all():
        raise ToolError(
            "missing_spatial", "coordinates contain NaN or inf",
            fix="drop or impute the missing coordinates before calling",
        )
    if spliced.shape[0] < 100:
        raise ToolError(
            "too_few_spots",
            f"{spliced.shape[0]} spots; the tool's precondition is 100",
            fix="pass a section with at least 100 spots (a pilot budget is "
                "fewer epochs, not fewer spots)",
        )
    if spliced.shape[1] < 2:
        raise ToolError(
            "too_few_hvgs",
            f"the layers carry {spliced.shape[1]} gene(s)",
            fix="pass at least two genes that appear in both layers",
        )
    for name, matrix in ((SPLICED, spliced), (UNSPLICED, unspliced)):
        if not np.isfinite(matrix).all():
            raise ToolError(
                "invalid_data_type",
                f"the {name} layer contains NaN or inf",
                fix="drop or impute non-finite counts before calling",
            )
        if matrix.min() < 0:
            raise ToolError(
                "invalid_data_type",
                f"the {name} layer contains negative values",
                fix="pass raw counts; the shared-count filter and the "
                    "normalisation are defined on non-negative counts",
            )
    if gene_names is not None and gene_names.size != spliced.shape[1]:
        raise ToolError(
            "invalid_data_type",
            f"gene names has {gene_names.size} entries for "
            f"{spliced.shape[1]} columns",
            fix="pass one gene name per column, or leave the names out",
        )
    if n_vars and n_vars != spliced.shape[1]:
        raise ToolError(
            "invalid_data_type",
            f"n_vars is {n_vars} but the layers carry {spliced.shape[1]} "
            "genes; a layer narrower than the object would misalign the write",
            fix="store the layers on the object's own gene axis",
        )
    return (spliced, unspliced, coords[:, :2], target,
            n_vars or int(spliced.shape[1]), gene_names)


def _integer_valued(matrix) -> bool:
    """Whether every value is a whole number -- the card's counts precondition."""
    return bool(np.all(matrix == np.rint(matrix)))


# ---------------------------------------------------------------- prep
def _prepare(spliced, unspliced, n_hvg, min_shared_counts):
    """``(s, u, gene_index, genes_passing)``: scvelo's own filter and order.

    The order is ``filter_and_normalize``'s and each step changes the matrix:
    the shared-count filter runs on **raw** counts, both layers are normalised
    per spot to 1e4 and ``log1p``'d, and only then is the top ``n_hvg`` taken by
    spliced dispersion (``var/mean``). Ranking before normalising, or
    normalising the subset, is a different gene set on the same slice.

    The shared steps delegate to ``statools.prep``; the selection does not,
    because ``prep.select_hvg`` ranks variance and this ranking is scvelo's
    dispersion -- the L2 row's 1,000 genes are this rule's.
    """
    s = np.asarray(spliced, np.float32)
    u = np.asarray(unspliced, np.float32)
    shared = np.minimum(s.sum(axis=0), u.sum(axis=0))
    keep = np.flatnonzero(shared >= int(min_shared_counts))
    if keep.size < 2:
        raise ToolError(
            "too_few_hvgs",
            f"{keep.size} gene(s) have min(spliced.sum, unspliced.sum) >= "
            f"{int(min_shared_counts)}; nothing is left to train on",
            fix="lower min_shared_counts (the Stereo-seq tutorials use 1), or "
                "pass genes that appear in both layers",
            retry_with={"min_shared_counts": 1} if min_shared_counts > 1 else None,
        )
    s_n = _prep.normalise(s[:, keep], TARGET_SUM)
    u_n = _prep.normalise(u[:, keep], TARGET_SUM)
    mean = s_n.mean(axis=0)
    var = (s_n * s_n).mean(axis=0) - mean ** 2
    dispersion = np.where(var > 0,
                          var / np.maximum(mean, 1e-9), 0.0)
    k = min(int(n_hvg), int(keep.size))
    if k < 2:
        raise ToolError(
            "too_few_hvgs", f"n_hvg={k} selects fewer than two genes",
            fix="raise n_hvg; the encoder needs at least two input columns",
            retry_with={"n_hvg": 2},
        )
    # The driver keeps the ranking's own order (`argsort(-disp)`), and the
    # initial weights are drawn gene by gene, so the order is part of the run
    # the row measured. `gene_index` carries the mapping back to the input.
    top = np.argsort(-dispersion)[:k]
    return (np.ascontiguousarray(s_n[:, top]), np.ascontiguousarray(u_n[:, top]),
            keep[top].astype(np.intp), int(keep.size))


# ---------------------------------------------------------------- graph
def _build_graph(coords, radius):
    """Build and validate the radius graph, or raise ``empty_graph``.

    The retry radius is measured on this slice by building candidate graphs, not
    copied from a constant. Self-loops are appended, as upstream's
    ``Transfer_pytorch_Data`` adds ``G + I`` for message passing; the degree
    statistics are computed before them, so they describe real neighbours.
    """
    n = coords.shape[0]
    src, dst, total = _graph.radius_edges(coords, radius)
    if src is None:
        return _refuse_graph(coords, radius, float(total) / n, True, total)

    degree = np.bincount(src, minlength=n)
    median_degree = float(np.median(degree))
    if total == 0 or not (2 <= median_degree <= 30):
        return _refuse_graph(coords, radius, median_degree, False, total)

    loops = np.arange(n, dtype=np.uint32)
    src = np.concatenate([src, loops])
    dst = np.concatenate([dst, loops])
    return src, dst, degree, median_degree


def _refuse_graph(coords, radius, median_degree, overflow, total):
    p50 = _graph.nn_spacing(coords)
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
        retry_with={"radius": float(retry)},
    )


def _landed_radius(coords, radius, median_degree, p50):
    """A radius whose measured median degree is inside [2, 30].

    Degree grows roughly with r^2, so ``r * sqrt(6 / degree)`` aims at six
    neighbours -- the Visium hex lattice's count -- and each probe corrects with
    the degree just measured. Every candidate is verified by building the graph,
    because a retry that fails the same check is worse than no retry.
    """
    target, lo, hi = 6.0, 1, 2000
    n = coords.shape[0]
    cand = int(np.clip(round(radius * np.sqrt(target / max(median_degree, 0.25))),
                       lo, hi))
    measured = median_degree
    for _ in range(4):
        src, _, _ = _graph.radius_edges(coords, cand)
        if src is None:  # still far too dense
            measured = float(_graph.EDGE_LIMIT)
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
    return int(np.clip(round(2.0 * p50), lo, hi))


# ---------------------------------------------------------------- moments
def _moments(s, u, src, dst, coords):
    """``(ds, du, stats)``: upstream's ``_obs_deriv`` -- ``W @ X - X``.

    ``W`` is the row-normalised inverse-distance matrix over the radius edges
    **without** the self-loops: a loop's distance is 0, so its weight is 1e9,
    row normalisation leaves ``W ~ I`` and the target becomes cancellation noise
    (measured |ds| 1.9e-10 against |s| 4.3). Upstream builds it from the
    Cell1/Cell2 rows alone for the same reason.

    The matrix is dense (``n x n`` float32). The arithmetic is the driver's
    sparse one, but the memory is quadratic: 47 MB at the tutorial's 3,430 spots
    and 400 MB at 10,000. The alternative is a scipy dependency, which the
    package's two-dependency contract does not take.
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
    # bincount rather than np.add.at: the flat index puts the whole (n, n)
    # matrix in one pass, so the cost is the allocation, not 20M scatter calls.
    flat = np.bincount(rows * n + cols, weights=weights, minlength=n * n)
    w = flat.reshape(n, n).astype(np.float32)
    row_sum = w.sum(axis=1, dtype=np.float64)
    w = (w / np.where(row_sum > 0, row_sum, 1.0)[:, None]).astype(np.float32)
    ds = np.ascontiguousarray(w @ s - s, np.float32)
    du = np.ascontiguousarray(w @ u - u, np.float32)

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


# ---------------------------------------------------------------- model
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
    for _ in range(int(n_epochs)):
        losses.append(float(model.step()))
    model.forward()
    dev = model.dev
    velocity = np.asarray(dev.read("ds", (n, k)), np.float32)
    du_pred = np.asarray(dev.read("du", (n, k)), np.float32)
    rates = np.asarray(dev.read("out", (n, 3 * k)), np.float32)
    latent = np.asarray(dev.read("h2", (n, HIDDEN[1])), np.float32)
    info = getattr(dev.adapter, "info", {})
    device = str(info.get("device")) if hasattr(info, "get") else str(info)
    return velocity, du_pred, rates, latent, losses, device


def _cos_rows(a, b):
    """Row-wise cosine with the denominator clamped at 1e-8.

    Torch's ``cosine_similarity`` -- what the kernel's COSG computes and what
    the loss optimises -- keeps every row and scores a zero row as 0. A helper
    that skipped zero rows would print a different number (0.86 against 0.017 on
    the L2 driver's first run), so the convention travels with the readout.
    """
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    na = np.maximum(np.linalg.norm(a, axis=1), 1e-8)
    nb = np.maximum(np.linalg.norm(b, axis=1), 1e-8)
    return (a * b).sum(axis=1) / (na * nb)


def _fit_summary(velocity, du_pred, ds_obs, du_obs, src, dst):
    """``{cos_ds, cos_du, smooth}``: the fit and one property it does not ask for.

    ``smooth`` is the mean cosine between each spot's velocity and its
    neighbours' mean velocity. The neighbourhood is the driver's, which is the
    graph with ``G + I``, so a spot's own velocity is part of its neighbourhood
    mean; that pulls the number toward 1 and is why it is reported as a
    diagnostic, never as a score.
    """
    neighbour_mean = _neighbour_mean(velocity, src, dst)
    return {
        "cos_ds": round(float(_cos_rows(velocity, ds_obs).mean()), 6),
        "cos_du": round(float(_cos_rows(du_pred, du_obs).mean()), 6),
        "smooth": round(float(_cos_rows(velocity, neighbour_mean).mean()), 6),
        "note": "cos_ds/cos_du are the quantity the loss optimises (mean over "
                "spots of the cosine between predicted and observed "
                "derivatives), not an independent accuracy; smooth is the "
                "velocity against its neighbourhood mean with the self-loop "
                "included, which the objective does not ask for",
    }


def _neighbour_mean(values, src, dst):
    """Plain mean of each spot's neighbours plus the spot itself.

    The edge list is the graph **with** ``G + I``, which is the driver's
    neighbourhood: the loop-free edges are counted once and the spot's own row
    is added back, so no (edges x genes) gather is ever materialised -- the
    tutorial's 20M edges against 1,000 genes would be 80 GB.
    """
    n = values.shape[0]
    nl = src != dst
    if not nl.any():
        return np.asarray(values, np.float64).copy()
    rows = src[nl].astype(np.int64)
    cols = dst[nl].astype(np.int64)
    adj = np.bincount(rows * n + cols, minlength=n * n).reshape(n, n)
    degree = np.bincount(rows, minlength=n) + 1.0
    summed = adj.astype(np.float64) @ np.asarray(values, np.float64)
    return (summed + np.asarray(values, np.float64)) / degree[:, None]


def _require_finite(array, what, *, fix="training diverged; re-run with fewer "
                                        "epochs or another seed",
                   retry_with=None):
    """A diverged model is a refusal, not a matrix of NaNs downstream."""
    if not np.isfinite(array).all():
        raise ToolError(
            "nonfinite_embedding", f"{what} contains NaN or inf",
            fix=fix, retry_with=retry_with,
        )


# ---------------------------------------------------------------- write
def _write(adata, velocity, rates, latent, gene_idx, n_vars, gene_names,
           summary, provenance):
    """Write the velocity at the input's width, the rates and the bottleneck."""
    if np.array_equal(gene_idx, np.arange(n_vars)):
        layer = np.asarray(velocity, np.float32)
    else:
        # The model covers only the selected genes, and its columns are in the
        # dispersion ranking's order -- a permutation even when every gene
        # survived, so the write scatters by `gene_idx` rather than assuming
        # column j is gene j. NaN outside the set is the honest marker for
        # "not computed", as in stagate's decoder layer.
        layer = np.full((velocity.shape[0], n_vars), np.nan, np.float32)
        layer[:, gene_idx] = velocity
    adata.layers["STAVelo_velocity"] = layer
    adata.obsm["STAVelo_rates"] = np.asarray(rates, np.float32)
    adata.obsm["STAVelo_latent"] = np.asarray(latent, np.float32)
    adata.uns["STAVelo_genes"] = [
        str(gene_names[g]) if gene_names is not None else int(g)
        for g in gene_idx]
    adata.uns["STAVelo_summary"] = summary
    adata.uns["statools"] = provenance
