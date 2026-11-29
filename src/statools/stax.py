"""STAX as a public entry point: a dual-head VAE over one spot graph, its domains.

The authors' pipeline (``STAX/STA``, upstream ``a5af4dac``) is three stages:

1. ``STA.pp.process_adata`` selects ``n_top_features`` genes by ``seurat_v3``
   on the **raw counts**, then normalises the whole matrix (``normalize_total``
   to 1e4, ``log1p``) and subsets it; ``STA.pp.process_graph`` builds the
   radius graph on the coordinates and stores ``G + I``. LSI is upstream's
   separate epigenomics input (``STA.pp.lsi``); this entry's measured protocol
   is expression.
2. ``STA.model.STAX`` -> ``Model.fit`` trains a variational graph autoencoder.
   The encoder is one attention head over the input, two heads for a residual
   hidden layer, and two heads each for the posterior mean and log variance
   (dgl ``GATConv`` with ``leaky_relu(0.2)`` scores; ``mean(-2)`` is a mean
   over heads). ``z`` is reparameterised from ``mu`` and ``var``; the decoder
   averages two attention heads into a batch-normed ``leaky_relu(0.01)``
   layer, then one output attention pass and ``relu``. The loss is
   ``alpha * mse(rec, x) + beta * KL(N(mu, var) || N(0, 1))``. Adam runs at
   1e-3 with weight decay 5e-4, the batch-norm parameters at 10x that rate, a
   linear warm-up over the first 10% of the epochs then a linear decay, and a
   gradient-norm clip of 10. ``h_dim=16`` and ``multiple=8`` make 128-wide
   hidden layers and a 16-d latent.
3. ``encode_batch(out='latent')`` returns the posterior mean (``mu``), which
   ``STA.tl.mclust_R`` partitions at the domain count with mclust EEE and then
   smooths with ``refine_label``: every spot takes the majority label among its
   50 nearest neighbours. ``encode_batch(out='impute')`` returns the decoder
   output clipped at 0.

Measured facts (``docs/acceptance.md``; ``tools/run_l2_stax.py all 300 0``)
--------------------------------------------------------------------------
On the twelve DLPFC sections of tutorial 1, at the driver's protocol -- 5,000
genes by ``seurat_v3`` on counts, the whole matrix normalised then subset, a
Radius-150 graph, 300 epochs at seed 0, seven domains except five for
151669-151672, mclust EEE on the 16-d latent mean, and ``mclust_R``'s
radius-50 smoothing -- this port's mean ARI is **0.5143 raw / 0.5407
smoothed** against the same twelve slices through upstream's ``Model.fit`` on
the same matrix, graph and engine at **0.5305 / 0.5579**. The paired mean
delta is -0.016 raw and -0.017 smoothed over a ``|delta|`` median of 0.054,
and the two sides cross per slice in both directions (151509: 0.462 vs 0.697;
151670: 0.353 vs 0.255). The tutorial's printed 0.5763 sits 0.018 above the
rerun. The optimisation dominates at this budget: upstream moves 0.02 at one
seed and the port 0.055 across seeds 0/1/2 on 151507. The partitions the two
implementations produce agree at ARI 0.654 raw / 0.705 smoothed across the
twelve (spread 0.506-0.893), so the plan's 0.8 agreement bar holds on two
slices, not in general. The honest claim is the same envelope as the rerun,
not a match to the paper.

What the tutorial does not print, and this entry does not claim
--------------------------------------------------------------
The tutorial prints the smoothed ARI and a domain map. This entry also reports
the raw partition, the latent and the imputed matrix, but no held-out
correlation for the imputed matrix has been measured for this port (the plan's
5% generation bar is not established here), and no run-to-run envelope beyond
the seeds named above exists. The default ``n_domains=7`` is the tutorial's
count for eight of the twelve sections; 151669-151672 use 5, so a 12-slice mean
at seven is not that row's number for those four. It does not claim the latent
beats a PCA, and it does not claim the imputed matrix is better than the input.

Deviations from the authors' configuration, all recorded
--------------------------------------------------------
* radius is fixed at 150, the tutorial's Visium-pixel ``cutoff_list``; a slice
  in another unit that leaves the graph's median degree outside [2, 30] is
  refused with a radius measured on that slice, not silently re-scaled;
* clustering is ``mclust_eee`` through ``mclust_py`` rather than R's
  ``mclust_R`` through rpy2. Both sides of the L2 row used this engine, so the
  comparison is engine-matched, not a reproduction of the tutorial's R fit;
* smoothing is the same radius-50 majority rule, reimplemented on the shared
  chunked distance pass, where upstream calls sklearn's k-NN. On exact distance
  ties the neighbour order -- and therefore a spot's label -- can differ;
* the tutorial's ``process_data`` also concatenates several sections, writes
  pseudo-coordinates for a section without them and carries ``spot_quality``;
  this entry is one section with real coordinates, and none of that is used;
* LSI features are not part of this entry: ``prep.reduce_lsi`` reproduces
  upstream's LSI bit for bit (``tests/check_lsi.py``), but no STAX-on-LSI run
  has been measured, so the entry would be presenting an unmeasured path as if
  it were this tool's protocol.

Two input forms, one result, as in every other entry point: an AnnData-like
object (``obs``/``obsm``/``layers``, duck-typed) is written in place; a dict of
arrays returns a :class:`StaxResult`. The defaults are the L2 driver's
protocol, which is the only protocol this port has measured end to end.
"""
from __future__ import annotations

import inspect
import time
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Annotated, Any

import numpy as np

from statools import _clustering, _graph, _state
from statools import _runrecord as _record
from statools import prep as _prep
from statools._registry import tool
from statools._schema import Param
from statools.errors import ToolError

# The vendored trainer's shape (upstream trainer.py:15-27, model.py:17-27,137-144):
# h_dim=16, multiple=8 (a 128-wide hidden layer), two attention heads, a 16-d
# latent; Adam lr 1e-3 / weight_decay 5e-4, the batch-norm group at 10x the
# rate, alpha=beta=1 and a gradient-norm clip of 10. The L2 driver passes the
# kernel's same defaults and only sets n_epoch and the seed.
HIDDEN = 16
MULTIPLE = 8
HEADS = 2
LATENT = HIDDEN
LR = 1e-3
WEIGHT_DECAY = 5e-4
GRAD_CLIP = 10.0
ALPHA = 1.0
BETA = 1.0

# The tutorial's readout (STA/tools/clustering.py:48-73): mclust_R's default
# smooth=True, radius=50 -- the majority label among the 50 nearest spots.
SMOOTH_RADIUS = 50

# The tutorial's protocol on Visium pixels (tools/run_l2_stax.py:42-52):
# n_top_features=5000 (seurat_v3 on counts), cutoff_list=[150].
N_HVG = 5000
RADIUS = 150
N_EPOCHS = 300
SEED = 0

# The commit the vendored source is pinned to (upstream/MANIFEST.json).
UPSTREAM_COMMIT = "a5af4dac59774fadfea2197c108375c23bbe7c04"


@dataclass
class StaxResult:
    """What the array form returns: the latent, the imputation and the domains.

    ``latent`` is the 16-d encoder mean (``mu``) every spot was clustered on,
    ``impute`` is the decoder output clipped at 0 on the selected gene columns,
    ``domain`` is the mclust partition and ``domain_smoothed`` is the radius-50
    majority vote over it (the tutorial's readout). ``gene_index`` holds the
    input's column positions for ``impute``'s columns.
    """

    latent: np.ndarray
    impute: np.ndarray
    domain: np.ndarray
    domain_smoothed: np.ndarray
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
    dflt = inspect.signature(stax).parameters[name].default
    return "tool default (unchanged)" if value == dflt else "caller"


def _domains_rule(n_domains) -> str:
    """The count is the tutorial's unless someone changed it; say which."""
    dflt = inspect.signature(stax).parameters["n_domains"].default
    return ("the tutorial's count on its seven-domain sections; it uses five "
            "on 151669-151672" if n_domains == dflt else "caller")


def _radius_rule(radius) -> str:
    """The radius is the tutorial's Visium cutoff unless the caller changed it."""
    dflt = inspect.signature(stax).parameters["radius"].default
    return ("the tutorial's rad_cutoff=150 on Visium pixels "
            "(tools/run_l2_stax.py)" if radius == dflt else "caller")


def _epochs_rule(n_epochs) -> str:
    """The default is the L2 driver's own budget, which is also the tutorial's."""
    dflt = inspect.signature(stax).parameters["n_epochs"].default
    return ("the L2 driver's measured protocol (tools/run_l2_stax.py, 300 "
            "epochs at seed 0)" if n_epochs == dflt else "caller")


def _seed_rule(seed) -> str:
    """The default is the tutorial's random_seed=0, the driver's own seed."""
    dflt = inspect.signature(stax).parameters["seed"].default
    return ("the tutorial's random_seed=0 (tools/run_l2_stax.py's default)"
            if seed == dflt else "caller")


def _smooth_rule(smooth_radius) -> str:
    """The default is mclust_R's smoothing radius, the tutorial's readout."""
    dflt = inspect.signature(stax).parameters["smooth_radius"].default
    return ("mclust_R's default radius-50 majority vote (the tutorial's "
            "readout)" if smooth_radius == dflt else "caller")


def _params_record(spatial_key, n_domains, radius_used, graph_stats, tracers,
                   n_epochs, n_hvg, hvg_flavor, selected_hvgs, seed,
                   cluster_engine, smooth_radius, changed, cluster_rule=None
                   ) -> dict:
    """The params half of the record, each value next to the rule behind it.

    The evidence next to a budget is this run's measurement, not the row's
    number: a reader can then see whether a changed parameter moved the
    quantity it was meant to move. The model block names the vendored
    trainer's constants, because a latent at another ``multiple`` or head count
    is a different model with the same field name.
    """
    radius = _record.param(
        int(radius_used), _radius_rule(radius_used),
        {"edges": int(graph_stats["edges"]),
         "median_degree": float(graph_stats["median_degree"])})
    epochs = _record.param(
        int(n_epochs), _epochs_rule(n_epochs),
        {"epochs": int(n_epochs),
         "recon_loss_first": round(float(tracers["recon_first"]), 6),
         "recon_loss_last": round(float(tracers["recon_last"]), 6),
         "kl_first": round(float(tracers["kl_first"]), 6),
         "kl_last": round(float(tracers["kl_last"]), 6)})
    return {
        "spatial_key": _record.param(spatial_key,
                                     _rule("spatial_key", spatial_key)),
        "n_domains": _record.param(int(n_domains),
                                   _domains_rule(n_domains)),
        "radius": radius,
        "n_epochs": epochs,
        "n_hvg": _record.param(int(n_hvg), _rule("n_hvg", n_hvg),
                               {"selected": int(selected_hvgs)}),
        "hvg_flavor": _record.param(hvg_flavor,
                                    _rule("hvg_flavor", hvg_flavor)),
        "seed": _record.param(int(seed), _seed_rule(seed)),
        "cluster": _record.param(
            cluster_engine,
            cluster_rule or _rule("cluster", cluster_engine)),
        "smooth_radius": _record.param(
            int(smooth_radius), _smooth_rule(smooth_radius),
            {"labels_changed": int(changed)}),
        "model": _record.param(
            {"h_dim": HIDDEN, "multiple": MULTIPLE, "heads": HEADS,
             "latent": LATENT, "lr": LR, "weight_decay": WEIGHT_DECAY,
             "grad_clip": GRAD_CLIP, "alpha": ALPHA, "beta": BETA},
            "the vendored trainer's constants (upstream a5af4da, "
            "trainer.py:15-27 and model.py:137-144)"),
    }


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
                    else _rule("cluster", cluster))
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
    _require_finite(latent, "the STAX latent", retry_with=retry)
    _require_finite(rec, "the STAX decoder output", retry_with=retry)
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
    provenance = {
        "tool": "stax",
        "version": _package_version(),
        "seed": int(seed),
        "params": {
            "spatial_key": spatial_key,
            "n_domains": int(n_domains),
            "radius": int(radius),
            "n_epochs": int(n_epochs),
            "n_hvg": k,
            "hvg_flavor": hvg_flavor,
            "seed": int(seed),
            "cluster": cluster_engine,
            "smooth_radius": int(smooth_radius),
            "truth_key": truth_key,
        },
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
        params=_params_record(
            spatial_key, n_domains, radius, graph_stats, tracers, n_epochs,
            n_hvg, hvg_flavor, k, seed, cluster_engine, smooth_radius, changed,
            cluster_rule),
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


# ---------------------------------------------------------------- input
def _read_input(data, spatial_key, truth_key):
    """``(x, coords, object_or_None, n_vars, gene_names, truth)``.

    Duck typing rather than an anndata import, as in stagate: the contract is
    the three attributes, and the array path must not depend on the file layer.
    ``truth`` is never passed to the model; it is only scored against. A
    coordinate frame with more than two columns is refused rather than
    truncated: the graph is the 2-D card, and silently dropping a column would
    change which spots are neighbours.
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
        x = _prep.dense(data.X)
        n_vars = int(getattr(data, "n_vars", 0))  # 0: take the matrix's width
        var_names = getattr(data, "var_names", None)
        gene_names = None if var_names is None else np.asarray(var_names, str)
        truth = None
        if truth_key is not None:
            if truth_key not in data.obs:
                raise ToolError(
                    "missing_labels_key",
                    f"obs has no {truth_key!r}; it has {sorted(data.obs)}",
                    fix="pass truth_key= with the column holding the labels, "
                        "or leave it out to skip the ARI report",
                )
            truth = _as_labels(data.obs[truth_key])
        target = data
    else:
        if not isinstance(data, dict):
            raise ToolError(
                "invalid_data_type",
                f"expected an AnnData-like object or a dict, got "
                f"{type(data).__name__}",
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
        x = _prep.dense(x)
        coords = np.asarray(coords)
        n_vars = 0
        names = data.get("genes")
        gene_names = None if names is None else np.asarray(names, str)
        truth = None
        if truth_key is not None:
            if truth_key not in data:
                raise ToolError(
                    "missing_labels_key",
                    f"the dict has no {truth_key!r}; it has {sorted(data)}",
                    fix="pass truth_key= with the key holding the labels, or "
                        "leave it out to skip the ARI report",
                )
            truth = data[truth_key]
        elif "truth" in data:
            truth = data["truth"]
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
    if coords.shape[1] > 2:
        raise ToolError(
            "invalid_data_type",
            f"coordinates have {coords.shape[1]} columns; this entry is the "
            "2-D card",
            fix="pass obsm['spatial'] with exactly two columns; a 3-D stack "
                "needs the workbench's 3-D card",
        )
    if not np.isfinite(coords).all():
        raise ToolError(
            "missing_spatial", "coordinates contain NaN or inf",
            fix="drop or impute the missing coordinates before calling",
        )
    if x.shape[0] < 100:
        raise ToolError(
            "too_few_spots",
            f"{x.shape[0]} spots; the tool's precondition is 100",
            fix="pass a section with at least 100 spots (a pilot budget is "
                "fewer epochs, not fewer spots)",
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
    if gene_names is not None and gene_names.size != x.shape[1]:
        raise ToolError(
            "invalid_data_type",
            f"gene names has {gene_names.size} entries for {x.shape[1]} columns",
            fix="pass one gene name per column, or leave the names out",
        )
    if truth is not None:
        truth = np.asarray(getattr(truth, "values", truth))
        if truth.ndim != 1 or truth.shape[0] != x.shape[0]:
            raise ToolError(
                "invalid_data_type",
                f"truth has shape {truth.shape} for {x.shape[0]} spots; "
                "expected (n_spots,)",
                fix="pass one label per spot, or leave truth_key out",
            )
    return x, coords, target, n_vars or int(x.shape[1]), gene_names, truth


def _as_labels(column):
    """One string per row, from a pandas Series or a plain array."""
    return np.asarray(getattr(column, "values", column)).astype(str)


# ---------------------------------------------------------------- prep
def _prepare(x, n_hvg, flavor):
    """``(matrix, gene_index)``: the model's input columns, in gene order.

    STAX's own order, which differs from stamarker's: ``process_adata`` ranks
    the HVGs on the raw counts (`seurat_v3`) and only then normalises the
    **whole** matrix and subsets it. Normalising the subset instead divides
    every gene by the subset's library total and is a different matrix -- the
    L2 row's earlier 0.4394 came from the STAGATE helper's matrix and defaults,
    five protocol differences, not a port defect.
    """
    x = np.asarray(x, np.float32)
    idx = _prep.select_hvg(x, int(n_hvg), flavor)
    if idx.size < 2:
        raise ToolError(
            "too_few_hvgs", f"only {idx.size} gene(s) were selected",
            fix="raise n_hvg or pass a matrix with more genes",
        )
    matrix = np.ascontiguousarray(_prep.normalise(x)[:, idx])
    return matrix, idx


# ---------------------------------------------------------------- graph
def _build_graph(coords, radius):
    """Build and validate the graph, or raise ``empty_graph`` with a radius.

    The retry value is measured on this slice by building candidate graphs, not
    copied from a constant. Self-loops are appended, as upstream's
    ``process_graph`` stores ``G + I``: a spot whose only evidence is its own
    expression still has a definition, and the GAT's softmax denominator is
    never zero.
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
        retry_with={"radius": retry},
    )


def _landed_radius(coords, radius, median_degree, p50):
    """A radius whose measured median degree is inside [2, 30].

    Degree grows roughly with r^2, so ``r * sqrt(6 / degree)`` aims at six
    neighbours -- the Visium hex lattice -- and each following probe corrects
    with the degree just measured. Every candidate is verified by building the
    graph; only if none converges does this fall back to the spacing-derived
    radius, which the caller's graph stats then show to be a guess.
    """
    target, lo, hi = 6.0, 1, 1000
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


# ---------------------------------------------------------------- model
def _train(xs, src, dst, n_epochs, seed):
    """``(latent, rec, tracers, device)``: run the epochs once, read back twice.

    ``n_epoch`` is passed to the kernel because it drives the upstream
    warm-up/decay schedule: left unset it is 1, every learning rate below it
    collapses to 0, and the model never trains. The latent is the posterior
    mean (``mu``), which is what the tutorial clusters and what the L2 driver
    reads; the loss trace is sampled after the first and the last step, never
    once per step (each read is a queue sync, and it was most of a run).
    """
    from statools.kernels.stax import Stax

    model = Stax(xs, src, dst, h=HIDDEN, multiple=MULTIPLE, heads=HEADS,
                 seed=int(seed), lr=LR, wd=WEIGHT_DECAY, max_norm=GRAD_CLIP,
                 alpha=ALPHA, beta=BETA, n_epoch=int(n_epochs))
    tracers = {}
    for epoch in range(int(n_epochs)):
        model.step()
        if epoch in (0, int(n_epochs) - 1):
            mse, kl = model.loss()
            prefix = "first" if epoch == 0 else "last"
            tracers[f"recon_{prefix}"] = float(mse)
            tracers[f"kl_{prefix}"] = float(kl)
    if "recon_first" not in tracers:  # a one-epoch run: that step is both ends
        tracers["recon_first"] = tracers["recon_last"]
        tracers["kl_first"] = tracers["kl_last"]
    latent = model.dev.read("mu", (xs.shape[0], model.HL)).astype(np.float32)
    rec = model.dev.read("rec", xs.shape).astype(np.float32)
    info = getattr(model.dev.adapter, "info", {})
    device = str(info.get("device")) if hasattr(info, "get") else str(info)
    return latent, rec, tracers, device


def _require_finite(array, what, *, fix="training diverged; re-run with "
                                        "fewer epochs or another seed",
                   retry_with=None):
    """A diverged half is a refusal, not a matrix of NaNs downstream."""
    if not np.isfinite(array).all():
        raise ToolError(
            "nonfinite_embedding", f"{what} contains NaN or inf",
            fix=fix, retry_with=retry_with,
        )


# ---------------------------------------------------------------- smoothing
def _smooth(labels, coords, radius):
    """``(labels, changed)``: upstream ``refine_label``, on chunked distances.

    Every spot takes the majority label among its ``radius`` nearest spots,
    self excluded. Ties keep the label of the nearer neighbour -- upstream's
    ``max(neigh, key=neigh.count)`` -- which is the first label, in neighbour
    order, to reach the maximum count. The pass reuses the shared chunked
    distance helper so it never materialises the n x n matrix; upstream calls
    sklearn's ``NearestNeighbors`` for the same k+1 neighbours, and on exact
    distance ties the two orderings can differ.
    """
    labels = np.asarray(labels)
    n = int(labels.size)
    k = min(int(radius), n - 1)
    if n < 2 or k < 1:
        return labels.copy(), 0
    codes, inverse = np.unique(labels, return_inverse=True)
    chosen = np.empty(n, np.int64)
    step = _graph.chunk_rows(n)
    for start in range(0, n, step):
        stop = min(start + step, n)
        d2 = _graph.pairwise_chunk(coords, start, stop)
        rows = np.arange(stop - start)
        d2[rows, np.arange(start, stop)] = np.inf  # a spot is not its own neighbour
        part = np.argpartition(d2, k - 1, axis=1)[:, :k]
        near = np.argsort(np.take_along_axis(d2, part, axis=1), axis=1,
                          kind="stable")
        neigh = np.take_along_axis(part, near, axis=1)  # nearest first
        neigh_labels = inverse[neigh]
        counts = np.zeros((stop - start, codes.size), np.int32)
        np.add.at(counts,
                  (np.repeat(np.arange(stop - start), k), neigh_labels.ravel()),
                  1)
        best = counts[rows[:, None], neigh_labels] \
            == counts.max(axis=1)[:, None]
        chosen[start:stop] = neigh_labels[rows, best.argmax(axis=1)]
    out = codes[chosen]
    return out, int((out != labels).sum())


# ---------------------------------------------------------------- scoring
def _ari(a, b):
    """Adjusted Rand index, 1.0 for two identical one-class partitions.

    The formula is sklearn's; kept here so a truth column can be scored without
    making the package's result depend on an optional dependency. It is checked
    against sklearn in the host tests.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape or a.ndim != 1 or a.size < 2:
        raise ValueError("ARI needs two equally long 1-D labellings")
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    table = np.zeros((int(ai.max()) + 1, int(bi.max()) + 1), np.int64)
    np.add.at(table, (ai, bi), 1)

    def comb(x):
        x = np.asarray(x, np.float64)
        return float((x * (x - 1.0) / 2.0).sum())

    cells = comb(table)
    rows = comb(table.sum(axis=1))
    cols = comb(table.sum(axis=0))
    total = comb(np.array([a.size]))
    expected = rows * cols / total
    maximum = 0.5 * (rows + cols)
    denom = maximum - expected
    if denom == 0:
        # Both partitions are one class, so they agree completely; sklearn
        # returns 1.0 for this case rather than an undefined ratio.
        return 1.0
    return float((cells - expected) / denom)


def _truth_mask(truth):
    """Spots whose truth label is present; a blank label is not a class."""
    t = np.asarray(getattr(truth, "values", truth))
    if t.dtype.kind in "fc":
        return np.isfinite(t)
    return ~np.isin(t.astype(str), ("", "nan", "NaN", "None", "NA"))


def _score_labels(domain, domain_smoothed, truth):
    """Both the raw and the smoothed ARI, or a reason they are absent.

    The tutorial prints the smoothed value; reporting only that would hide
    which half the number describes, so both travel together.
    """
    if truth is None:
        return {"truth": None, "raw": None, "smoothed": None,
                "note": "no truth labels supplied; pass truth_key= to score "
                        "the raw and the smoothed partition"}
    t = np.asarray(getattr(truth, "values", truth))
    keep = _truth_mask(t)
    n_scored = int(keep.sum())
    if n_scored < 2 or np.unique(t[keep]).size < 2:
        return {"truth": "supplied", "n_scored": n_scored,
                "raw": None, "smoothed": None,
                "note": "fewer than two labelled classes; an ARI is undefined"}
    return {
        "truth": "supplied",
        "n_scored": n_scored,
        "n_truth_classes": int(np.unique(t[keep]).size),
        "raw": float(_ari(np.asarray(domain)[keep], t[keep])),
        "smoothed": float(_ari(np.asarray(domain_smoothed)[keep], t[keep])),
    }


# ---------------------------------------------------------------- write
def _write(adata, latent, impute, domain, domain_smoothed, gene_idx, n_vars,
           summary, provenance):
    """Write the latent, the imputation and both partitions, at the input width."""
    adata.obs["STAX_domain"] = np.asarray(domain, np.int64)
    adata.obs["STAX_domain_smoothed"] = np.asarray(domain_smoothed, np.int64)
    adata.obsm["STAX"] = np.asarray(latent, np.float32)
    if gene_idx.size == n_vars:
        layer = np.asarray(impute, np.float32)
    else:
        # The decoder covers only the selected genes; NaN is the honest marker
        # for "not computed", as in stagate's decoder layer.
        layer = np.full((impute.shape[0], n_vars), np.nan, np.float32)
        layer[:, gene_idx] = impute
    adata.layers["STAX_impute"] = layer
    adata.uns["STAX_summary"] = summary
    _state.publish(adata, "stax", provenance, obsm=("STAX",),
                   obs=("STAX_domain", "STAX_domain_smoothed"),
                   uns=("STAX_summary",))
