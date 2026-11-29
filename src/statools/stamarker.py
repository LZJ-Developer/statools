"""STAMarker as a public entry point: an ensemble of domains, and their markers.

The authors' pipeline is three stages (``stamarker/pipeline.py``):

1. train ``n_members`` leaky-attention graph autoencoders, each on the same
   spot graph, and cluster every member's 30-d embedding into ``n_domains``;
2. combine the member partitions with a co-association matrix -- the share of
   members that put a pair of spots together -- and cut it into ``n_domains``
   by average linkage;
3. for each member, train the plain-linear MLP classifier on that member's
   embedding and the consensus labels, then backpropagate the selected class
   logits to the expression matrix. The mean, relu-clipped gradient is the
   saliency map, and a domain's marker genes are the columns whose L2 norm
   across that domain's spots is above ``mean + alpha * std`` of its log
   scores.

The consensus is *not* assumed to improve on the members. The measured L2 run
(``tools/run_l2_stamarker.py``, DLPFC 151507, five members, 400 epochs) gives a
member mean ARI of 0.5232 against the tutorial's 0.5282, and a co-association
consensus of 0.5180 -- below the member mean. The summary reports every member's
ARI and the consensus ARI separately, so that fact stays visible.

Two input forms, one result, as in every other entry point: an AnnData-like
object (``obs``/``obsm``/``layers``, duck-typed) is written in place; a dict of
arrays returns a :class:`StamarkerResult`. The defaults are the L2 driver's
protocol, which is the only protocol this port has measured end to end. The
authors' tutorial configuration differs in five places, all recorded here and
next to the relevant parameters: ``seurat_v3`` rather than ``seurat`` for the
HVG ranking, a fixed ``rad_cutoff=150`` rather than the derived radius, 1000
rather than 400 autoencoder epochs, the encoder's
``lr=1e-4``/``weight_decay=1e-4`` rather than the driver's ``1e-3``/``0``, and
a ``min_cells=50``/``min_counts=20`` filter before the HVGs that this port
does not apply (every spot and gene is kept so rows stay aligned with the
input object). The measured 0.5232 belongs to the defaults below, not to the
tutorial's configuration.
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

# The autoencoder the L2 driver ran: the four-layer attention encoder with
# leaky_relu(0.2) on the score. The tutorial's model.yaml asks for lr=1e-4 and
# weight_decay=1e-4; the L2 driver used 1e-3 and 0, and the measured number is
# the driver's, so those are the defaults here.
HIDDEN = 512
LATENT = 30
LR = 1e-3
WEIGHT_DECAY = 0.0
GRAD_CLIP = 5.0
TARGET_SUM = 1e4

# The tutorial's classifier: one hidden layer of 30 (StackClassifier's default
# hidden_dims, models.py:137), Adam at 1e-3 with decay 1e-4, StepLR(250, 0.5).
# The L2 driver stops before this stage, so this stage is the tutorial's, not a
# measured port result.
CLASSIFIER_HIDDEN = (30,)
CLASSIFIER_LR = 1e-3
CLASSIFIER_WEIGHT_DECAY = 1e-4
CLASSIFIER_STEP = 250
CLASSIFIER_GAMMA = 0.5

# Upstream's SVG rule: norm the saliency over a domain's spots, take
# log(score + 1e-3), and keep scores above mean + alpha*std. alpha=1.5 is the
# tutorial notebook's cell and utils.select_svgs' default.
MARKER_ALPHA = 1.5

# The commit the vendored, patched source is pinned to (upstream/MANIFEST.json).
UPSTREAM_COMMIT = "0ef279ac90af8ac6921cf3d45e43a5c0c7da7bf8"


@dataclass
class StamarkerResult:
    """What the array form returns: the domains, every member, and the markers.

    ``labels`` is the consensus partition, ``member_labels`` is ``(n_members,
    n_spots)`` so no member is hidden behind the consensus, and ``embeddings``
    is ``(n_members, n_spots, 30)``. ``saliency`` is the mean relu-clipped
    gradient of each member's classifier on the selected genes, so its columns
    are ``gene_index`` -- the original column positions of the input matrix.
    ``markers`` maps each domain to those original column positions, and is
    empty when ``n_marker_epochs=0``.
    """

    labels: np.ndarray
    member_labels: np.ndarray
    embeddings: np.ndarray
    saliency: np.ndarray | None
    gene_index: np.ndarray
    markers: dict
    summary: dict
    provenance: dict


def _package_version() -> str:
    try:
        return version("statools")
    except PackageNotFoundError:  # a checkout that was never installed
        return "0+unknown"


def _rule(name, value) -> str:
    """Whether ``value`` is the signature's default, carried through unchanged."""
    dflt = inspect.signature(stamarker).parameters[name].default
    return "tool default (unchanged)" if value == dflt else "caller"


def _domains_rule(n_domains) -> str:
    """The count is the tutorial's unless someone changed it; say which."""
    dflt = inspect.signature(stamarker).parameters["n_domains"].default
    return ("the tutorial's count (comparable to a published ARI)"
            if n_domains == dflt else "caller")


def _marker_loss_rule(marker_loss) -> str:
    """Which loss the marker table came from, and which direction the deviation is.

    The rule is the loss's own identity, not whether it was the default: a
    reader comparing two records needs to tell the authors' composition from
    the deviation even when neither call named the parameter.
    """
    return ("upstream's batch-axis softmax (the authors' table collapses)"
            if marker_loss == "batch" else
            "class-axis cross-entropy, a deviation that keeps the classifier "
            "from collapsing")


def _params_record(spatial_key, n_domains, n_members, n_epochs, n_hvg,
                   hvg_flavor, radius_used, p50, seed, cluster_engine,
                   selected_hvgs, n_marker_epochs, marker_alpha, marker_loss,
                   cluster_rule=None) -> dict:
    """The params half of the record, each value next to the rule behind it.

    ``radius`` separates a radius measured on this slice from one copied out of
    a tutorial, and ``cluster`` carries the resolved engine name rather than a
    bare callable, because the engine is part of the result.
    """
    radius = (_record.param(int(radius_used), "caller") if p50 is None else
              _record.param(int(radius_used), "2 x median NN spacing",
                            {"nn_p50": round(float(p50), 6)}))
    return {
        "spatial_key": _record.param(spatial_key,
                                     _rule("spatial_key", spatial_key)),
        "n_domains": _record.param(int(n_domains),
                                   _domains_rule(n_domains)),
        "n_members": _record.param(int(n_members),
                                   _rule("n_members", n_members)),
        "radius": radius,
        "n_epochs": _record.param(int(n_epochs), _rule("n_epochs", n_epochs)),
        "n_hvg": _record.param(int(n_hvg), _rule("n_hvg", n_hvg),
                               {"selected": int(selected_hvgs)}),
        "hvg_flavor": _record.param(hvg_flavor,
                                    _rule("hvg_flavor", hvg_flavor)),
        "seed": _record.param(int(seed), _rule("seed", seed)),
        "member_seeds": _record.param(
            [int(seed) + m for m in range(int(n_members))],
            "seed + member index (the L2 driver's rule)"),
        "cluster": _record.param(
            cluster_engine,
            cluster_rule or _rule("cluster", cluster_engine)),
        "n_marker_epochs": _record.param(
            int(n_marker_epochs), _rule("n_marker_epochs", n_marker_epochs)),
        "marker_alpha": _record.param(
            float(marker_alpha), _rule("marker_alpha", marker_alpha)),
        "marker_loss": _record.param(
            marker_loss, _marker_loss_rule(marker_loss)),
        "model": _record.param(
            {"hidden": [HIDDEN, LATENT], "activation": "leaky",
             "lr": LR, "weight_decay": WEIGHT_DECAY, "grad_clip": GRAD_CLIP},
            "the L2 driver's encoder (tools/run_l2_stamarker.py)"),
        "classifier": _record.param(
            {"hidden": list(CLASSIFIER_HIDDEN), "lr": CLASSIFIER_LR,
             "weight_decay": CLASSIFIER_WEIGHT_DECAY,
             "step_size": CLASSIFIER_STEP, "gamma": CLASSIFIER_GAMMA},
            "the tutorial's model.yaml (stamarker/tutorial/_params)"),
    }


@tool
def stamarker(
    data: Annotated[Any, Param(
        description="AnnData-like object with obs/obsm/layers and spot "
                    "coordinates, or a dict with 'x' (n x G float32 counts), "
                    "'coords' (n x 2), and optionally 'genes' and 'truth'.")],
    *,
    spatial_key: Annotated[str, Param(
        description="obsm key holding the spot coordinates, in the slice's own "
                    "coordinate units.")] = "spatial",
    n_domains: Annotated[int, Param(
        description="Number of domains the consensus and every member are cut "
                    "into. The default is the count the authors' tutorial "
                    "uses -- every member and the consensus must share one "
                    "count, so this cannot be swept per member.",
        ge=2, le=20,
        basis={"kind": "claim", "evidence": [
            "an obs column whose levels you would accept as the answer",
            "the tutorial's count, so an ARI is comparable to a published one",
            "a stated biological prior"]})] = 7,
    n_members: Annotated[int, Param(
        description="Number of autoencoders in the ensemble and classifiers in "
                    "the marker stage. The tutorial's DLPFC notebook uses 5; "
                    "the paper used 20.",
        ge=1, le=50,
        basis={"kind": "claim", "evidence": [
            ("the tutorial notebook's STAMarker(5, ...)('set number of "
             "autoencoders to 5 to save the training time; in the paper, we "
             "used 20')"),
            ("the L2 driver on 151507: five members, mean ARI 0.5232, "
             "consensus 0.5180")]})] = 5,
    radius: Annotated[int | None, Param(
        description="Radius-graph cutoff in coordinate units. None derives it "
                    "from the measured nearest-neighbour spacing (~2x nn_p50); "
                    "a radius leaving the graph's median degree outside [2, 30] "
                    "is refused with the radius to retry. The authors' tutorial "
                    "uses rad_cutoff=150 on Visium pixels; the L2 driver used "
                    "the derived 274 on 151507.",
        ge=1, le=1000, unit="coordinate units",
        basis={"kind": "scale", "from": "nn_p50", "factor": [1.1, 3],
               "aim": [1.5, 2.5]})] = None,
    n_epochs: Annotated[int, Param(
        description="Autoencoder epochs per member; this is the whole domain "
                    "budget, spent once per member. The L2 driver measured 400; "
                    "the authors' trainer.yaml asks for 1000.",
        ge=10, le=5000,
        basis={"kind": "claim", "evidence": [
            ("tools/run_l2_stamarker.py's measured protocol: 400 epochs, 39.7 s "
             "for five members on DLPFC 151507"),
            ("stamarker/tutorial/_params/trainer.yaml: stagate_trainer."
             "max_epochs=1000 ('We used max_epochs: 1000 in all the "
             "experiments')")]})] = 400,
    n_hvg: Annotated[int, Param(
        description="Genes kept before any model work; the saliency and the "
                    "marker lists cover only these. Clamped to the gene count.",
        ge=500, le=10000,
        basis={"kind": "claim", "evidence": [
            ("the tutorial calls prepare_data(n_top_genes=3000), and the "
             "upstream SpatialDataModule's default is 3000"),
            "tools/run_l2_stamarker.py prepares 3000 genes"]})] = 3000,
    hvg_flavor: Annotated[str, Param(
        description="'seurat' ranks normalised variance and needs only numpy; "
                    "'seurat_v3' ranks raw counts with scanpy's LOESS and needs "
                    "statools[prep]. The two select different gene sets, so "
                    "they are not spellings of one choice.",
        choices=("seurat", "seurat_v3"),
        basis={"kind": "claim", "evidence": [
            ("upstream stamarker/dataset.py:86 hardcodes "
             "highly_variable_genes(flavor='seurat_v3', n_top_genes=3000)"),
            ("tools/run_l2_stamarker.py measured with 'seurat'; its 0.5232 is "
             "not a seurat_v3 number")]})] = "seurat",
    seed: Annotated[int, Param(
        description="Base seed; member m is seeded with seed + m, so the "
                    "ensemble and its consensus are repeatable.",
        basis={"kind": "claim", "evidence": [
            "tools/run_l2_stamarker.py seeds member m with 42 + m",
            "upstream trains with seeds 0..n_members-1"]})] = 42,
    cluster: Annotated[str, Param(
        description="Clustering engine that turns each member's embedding into "
                    "domains. 'mclust_eee' is the engine the tutorials use and "
                    "the L2 driver measured. A callable is a test hook only and "
                    "must be named with cluster_name.",
        choices=_clustering.ENGINES)] = _clustering.DEFAULT_ENGINE,
    cluster_name: Annotated[str | None, Param(
        description="Name recorded for a custom cluster callable. Required "
                    "when cluster is callable and refused when cluster names a "
                    "built-in engine.")] = None,
    n_marker_epochs: Annotated[int, Param(
        description="Epochs for each member's classifier, the model whose "
                    "gradient is the saliency map. 0 skips the marker stage; "
                    "the tutorial's classifier_trainer asks for 300.",
        ge=0, le=2000,
        basis={"kind": "claim", "evidence": [
            ("stamarker/tutorial/_params/trainer.yaml: classifier_trainer."
             "max_epochs=300"),
            ("no marker readout has been measured for this port, so 300 is the "
             "tutorial's budget, not a reproduced number")]})] = 300,
    marker_alpha: Annotated[float, Param(
        description="The SVG cut: a gene is a marker of a domain when, after "
                    "norming its saliency over the domain's spots and taking "
                    "log(score + 1e-3), it lies above mean + marker_alpha*std.",
        ge=0.0, le=10.0,
        basis={"kind": "claim", "evidence": [
            "the tutorial's Human-DLPFC notebook uses alpha=1.5",
            "upstream utils.select_svgs defaults to alpha=1.5"]})] = MARKER_ALPHA,
    marker_loss: Annotated[str, Param(
        description="The marker classifier's loss. 'batch' is upstream's: a "
                    "softmax down the batch axis, then a class-axis "
                    "cross-entropy on that probability matrix. It collapses -- "
                    "the classifier predicts one class for nearly every spot, "
                    "so the authors' marker table lists the same genes for "
                    "every domain. 'class' feeds the logits straight to a "
                    "class-axis cross-entropy, the standard classifier head; it "
                    "is a deviation from upstream that keeps the classifier "
                    "from collapsing. The default is upstream's, so a run that "
                    "does not name the loss stays comparable to the authors'.",
        choices=("batch", "class"),
        basis={"kind": "claim", "evidence": [
            ("upstream stamarker/models.py feeds "
             "F.cross_entropy(StackMLPModule's softmax(dim=0) score, y); the "
             "authors' table lists the same genes for every domain"),
            ("tools/run_l2_stamarker_markers.py scores both losses on DLPFC "
             "151507 at the tutorial's 300 classifier epochs, against "
             "truth-derived layer markers")]})] = "batch",
    truth_key: Annotated[str | None, Param(
        description="obs column (or dict key) with one label per spot. When "
                    "present, the summary reports every member's ARI and the "
                    "consensus ARI against it; it is never shown to the "
                    "model.")] = None,
) -> Any:
    """Identify spatial domains with an ensemble of autoencoders, then per-domain marker genes.

    Use when
        - The user asks to split one section into spatial domains and wants
          the ensemble's consensus *and* each member's partition, rather than
          one model's answer.
        - The user asks which genes mark each domain: the classifier's
          saliency map gives a per-domain, per-gene score and a marker list.
        - The user wants to see whether the ensemble consensus actually agrees
          with its members before trusting it.
    Not for
        - A single deterministic partition or a denoised expression matrix:
          use stagate, which is cheaper and reports one model.
        - A spatial-ATAC section (spots x peaks): use seareg.
        - Cross-section or cross-species correspondence: use stacame.
        - A section with fewer than 100 spots, or coordinates that collapse
          onto one point: the graph refusal says which.
    Writes
        - ``data.obs['domain']``: the consensus domain id per spot, 0-based.
        - ``data.obsm['STAMarker_member_labels']``: ``(n_spots, n_members)``,
          each member's partition, in member order.
        - ``data.obsm['STAMarker_members']``: ``(n_spots, n_members*30)``, the
          member embeddings concatenated in member order.
        - ``data.layers['STAMarker_saliency']``: the mean relu-clipped saliency
          at the input's width; columns outside the selected HVG set are NaN,
          because no member's classifier covers them.
        - ``data.uns['STAMarker_markers']``: ``{domain: [gene label, ...]}``;
          gene labels when the object carries ``var_names``, column indices
          otherwise.
        - ``data.uns['STAMarker_summary']``: the same summary the array form
          returns -- every member's ARI, the consensus ARI, the domain sizes,
          the marker counts, the marker loss, and each member's classifier
          argmax class counts -- so the object form does not lose it.
        The array form returns the same arrays in a :class:`StamarkerResult`.

    The consensus is not assumed to be better than its members. On DLPFC
    151507 the five-member mean ARI is 0.5124 (spread 0.4920-0.5237) against
    the tutorial's 0.5282, while the co-association consensus reaches 0.5229.
    The consensus is above the member mean and inside the member spread, so
    neither reading is called an improvement without a separate comparison.

    The defaults are the L2 driver's protocol, with one exception:
    ``n_domains`` has none, because every member and the consensus must be
    cut at one count and only the caller knows where that count came from.
    The authors' tutorial
    configuration differs in five places: ``seurat_v3`` rather than ``seurat``
    for the HVG ranking, a fixed ``rad_cutoff=150`` rather than the derived
    radius, 1000 rather than 400 autoencoder epochs, the encoder's
    ``lr=1e-4``/``weight_decay=1e-4`` rather than ``1e-3``/``0``, and a
    ``min_cells=50``/``min_counts=20`` filter before the HVGs where this port
    keeps every spot and gene so the output stays row-aligned with the input
    object. The measured 0.5232 member mean and 0.5180 consensus belong to the
    defaults below at ``n_domains=7``, not to that configuration.

    The marker stage trains each classifier on all spots, as the saliency
    path needs a classifier for every spot; upstream instead holds out 10% and
    samples it class-balanced. That difference changes the marker list, not
    the domains. With ``n_marker_epochs=0`` the domain half still runs and the
    marker half is absent, not silently replaced.

    The classifier's loss is a real fork, because the authors' is degenerate.
    ``marker_loss="batch"`` (the default) is upstream's composition -- a
    softmax down the batch axis, then a class-axis cross-entropy on that
    probability matrix. Its classifier predicts one class for nearly every
    spot, so every domain's gradient is the same and the authors' table lists
    the same genes for every domain. ``marker_loss="class"`` feeds the logits
    straight to a class-axis cross-entropy, the standard classifier head: a
    deviation from upstream, and the reading under which the marker list can
    distinguish the domains. The default is unchanged, so a run that does not
    name the loss stays comparable to the authors'; the summary and the record
    say which one produced the table, and the summary carries the classifier's
    argmax class counts next to it as the collapse check.

    >>> import numpy as np
    >>> rng = np.random.RandomState(0)
    >>> centres = np.array([[0.0, 0.0], [200.0, 0.0], [100.0, 170.0]])
    >>> blob = np.repeat(np.arange(3), 40)
    >>> coords = centres[blob] + rng.normal(scale=12.0, size=(120, 2))
    >>> x = rng.poisson(2.0, size=(120, 300)).astype(np.float32)
    >>> x[:, :60] += blob[:, None] * 3.0
    >>> res = stamarker({"x": x, "coords": coords}, n_domains=3, n_members=1,
    ...                 n_epochs=10, n_hvg=500, n_marker_epochs=0,
    ...                 cluster=lambda z, k: blob, cluster_name="test_blob")
    >>> res.labels.shape, res.member_labels.shape, res.embeddings.shape
    ((120,), (1, 120), (1, 120, 30))
    >>> res.provenance["tool"], res.provenance["seed"]
    ('stamarker', 42)
    """
    t0 = time.perf_counter()

    # Refuse an unknown engine or an unnamed callable before any member is
    # trained: the engine name is part of every domain number the tool reports.
    cluster_engine = _clustering.resolve(cluster, name=cluster_name)[1]
    cluster_rule = ("caller-supplied callable" if callable(cluster)
                    else _rule("cluster", cluster))
    if not np.isfinite(marker_alpha) or marker_alpha < 0:
        raise ToolError(
            "invalid_marker_alpha",
            f"marker_alpha={marker_alpha!r}; the threshold multiplier must be "
            "finite and non-negative",
            fix="pass marker_alpha=1.5, the tutorial's threshold",
        )
    from statools.kernels.stamarker import LOSSES
    if marker_loss not in LOSSES:
        raise ToolError(
            "invalid_clustering_method",
            f"marker_loss={marker_loss!r}; the marker stage implements "
            f"{', '.join(LOSSES)}",
            fix="pass marker_loss='batch' for the authors' loss, or "
                "marker_loss='class' for the class-axis cross-entropy",
            retry_with={"marker_loss": "batch"},
        )

    x, coords, target, n_vars, gene_names, truth = _read_input(
        data, spatial_key, truth_key)

    xs, gene_idx = _prepare(x, int(n_hvg), hvg_flavor)
    k = int(gene_idx.size)

    radius_used, p50 = _resolve_radius(coords, radius)
    src, dst, degree, median_degree = _build_graph(coords, radius_used)

    member_labels, member_z, member_params, device = _train_members(
        xs, src, dst, int(n_members), int(n_epochs), int(seed), int(n_domains),
        cluster, cluster_name)
    consensus, _agree = _consensus(member_labels, int(n_domains))

    saliency, markers, argmax_counts = _marker_stage(
        xs, src, dst, member_z, member_params, consensus, int(n_members),
        int(n_marker_epochs), int(seed), int(n_domains), gene_idx,
        float(marker_alpha), marker_loss, device)
    embeddings = np.stack(member_z)

    ari = _score_labels(member_labels, consensus, truth,
                        [int(seed) + m for m in range(int(n_members))])
    if ari.get("truth") == "supplied":
        ari["source"] = truth_key if truth_key is not None else "dict['truth']"
    graph_stats = {
        "radius": int(radius_used),
        "edges": int(src.size),
        "median_degree": float(median_degree),
        "isolated_spots": int((degree == 0).sum()),
        "nn_p50": None if p50 is None else round(float(p50), 6),
    }
    marker_counts = {d: len(v) for d, v in markers.items()}
    summary = {
        "domains": {str(int(v)): int((consensus == v).sum())
                    for v in np.unique(consensus)},
        "member_domains": [
            {str(int(v)): int((lab == v).sum()) for v in np.unique(lab)}
            for lab in member_labels],
        "ari": ari,
        "markers": {
            "alpha": float(marker_alpha),
            "per_domain": marker_counts,
            "n": int(sum(marker_counts.values())),
            "rule": "log(norm(saliency) + 1e-3) > mean + alpha*std per domain",
            "skipped": int(n_marker_epochs) == 0,
            "loss": marker_loss,
            # The collapse check next to the table it explains: a classifier
            # that puts nearly every spot in one class gives every domain the
            # same gradient, whatever the threshold then selects.
            "classifier_argmax": _argmax_summary(argmax_counts),
        },
        "graph": graph_stats,
        "training": {
            "members": int(n_members),
            "epochs": int(n_epochs),
            "member_seeds": [int(seed) + m for m in range(int(n_members))],
            "classifier_epochs": int(n_marker_epochs),
        },
        "device": _device_name(device),
    }
    provenance = {
        "tool": "stamarker",
        "version": _package_version(),
        "seed": int(seed),
        "params": {
            "spatial_key": spatial_key,
            "n_domains": int(n_domains),
            "n_members": int(n_members),
            "radius": int(radius_used),
            "n_epochs": int(n_epochs),
            "n_hvg": k,
            "hvg_flavor": hvg_flavor,
            "seed": int(seed),
            "cluster": cluster_engine,
            "n_marker_epochs": int(n_marker_epochs),
            "marker_alpha": float(marker_alpha),
            "marker_loss": marker_loss,
            "truth_key": truth_key,
        },
        "model": {"hidden": [HIDDEN, LATENT], "activation": "leaky",
                  "lr": LR, "weight_decay": WEIGHT_DECAY,
                  "grad_clip": GRAD_CLIP},
        "classifier": {"hidden": list(CLASSIFIER_HIDDEN),
                       "lr": CLASSIFIER_LR,
                       "weight_decay": CLASSIFIER_WEIGHT_DECAY,
                       "loss": marker_loss,
                       "training_on": "all spots (upstream: 90/10 split)"},
        "device": _device_name(device),
        "upstream_commit": UPSTREAM_COMMIT,
        "graph": graph_stats,
        "consensus": "co-association average linkage"
                     if int(n_members) > 1 else "one member; no combination",
        "runtime_s": round(time.perf_counter() - t0, 3),
    }
    marker_table = np.asarray(
        [(int(d), int(g)) for d in range(int(n_domains))
         for g in markers.get(str(d), [])], np.int64)
    if marker_table.size == 0:
        marker_table = marker_table.reshape(0, 2)
    else:
        marker_table = marker_table.reshape(-1, 2)
    inferred = ("member_labels", "consensus_labels", "embeddings")
    if saliency is not None:
        inferred += ("saliency", "markers")
    record_params = _params_record(
        spatial_key, n_domains, n_members, n_epochs, n_hvg, hvg_flavor,
        radius_used, p50, seed, cluster_engine, k, n_marker_epochs,
        marker_alpha, marker_loss, cluster_rule)
    record_params["truth_key"] = _record.param(
        truth_key, _rule("truth_key", truth_key))
    record_inputs = {"x": _record.digest(x), "coords": _record.digest(coords)}
    if truth is not None:
        # The ARI numbers are computed against this array; the model never sees
        # it, but a record that omitted it could not be re-scored.
        record_inputs["truth"] = _record.digest(np.asarray(truth))
    provenance["record"] = _record.build(
        tool="stamarker",
        params=record_params,
        inputs=record_inputs,
        outputs={
            "consensus_labels": _record.digest(
                np.asarray(consensus, np.int64)),
            "member_labels": _record.digest(
                np.asarray(member_labels, np.int64)),
            "embeddings": _record.digest(embeddings),
            "saliency": (None if saliency is None
                         else _record.digest(saliency)),
            "markers": _record.digest(marker_table),
        },
        device=_device_name(device),
        model_inferred=inferred,
        determinism={
            "class": "seed_sensitive",
            "note": "member m is seeded with seed+m; the L2 driver measured "
                    "five members on DLPFC 151507 at mean ARI 0.5232 (spread "
                    "0.4974-0.5656) and consensus 0.5180, and no run-to-run "
                    "envelope beyond that has been measured for this tool",
        },
        upstream_commit=UPSTREAM_COMMIT,
    )

    if target is None:  # the array form
        return StamarkerResult(
            labels=consensus, member_labels=np.asarray(member_labels),
            embeddings=embeddings, saliency=saliency, gene_index=gene_idx,
            markers=markers, summary=summary, provenance=provenance)
    _write(target, consensus, member_labels, embeddings, saliency, gene_idx,
           n_vars, gene_names, markers, summary, provenance)
    return target


# ---------------------------------------------------------------- input
def _read_input(data, spatial_key, truth_key):
    """``(x, coords, object_or_None, n_vars, gene_names, truth)``.

    Duck typing rather than an anndata import, as in stagate: the contract is
    the three attributes, and the array path must not depend on the file layer.
    ``truth`` is never passed to the model; it is only scored against.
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
    coords, _ = _prep.spatial_coords(coords, x.shape[0], "stamarker")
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

    Upstream ranks the HVGs on raw counts, subsets, then normalises that
    subset (dataset.py:86-94) -- that is the ``seurat_v3`` order. For
    ``seurat`` the variance ranking is taken on the normalised full matrix, so
    the model's columns are a slice of *that* matrix; normalising the subset
    instead divides by a smaller library total and is a different matrix (see
    ``stagate._prepare`` for the measurement).
    """
    x = np.asarray(x, np.float32)
    idx = _prep.select_hvg(x, int(n_hvg), flavor)
    if idx.size < 2:
        raise ToolError(
            "too_few_hvgs", f"only {idx.size} gene(s) were selected",
            fix="raise n_hvg or pass a matrix with more genes",
        )
    matrix = np.ascontiguousarray(
        _prep.normalise(x[:, idx]) if flavor == "seurat_v3"
        else _prep.normalise(x)[:, idx])
    return matrix, idx


# ---------------------------------------------------------------- graph
def _resolve_radius(coords, radius):
    """``(radius, nn_p50_or_None)``; None derives it from the measured spacing."""
    if radius is not None:
        return max(1, int(radius)), None
    p50 = _graph.nn_spacing(coords)
    if not np.isfinite(p50) or p50 <= 0:
        raise ToolError(
            "implausible_radius",
            f"nearest-neighbour spacing is {p50!r}; no radius can be derived "
            "because the spots coincide or the coordinates are degenerate",
            fix="supply coordinates in the slice's own unit, or pass radius "
                "explicitly if the spots really sit on one point",
        )
    # ~2x the median spacing, the same scale stagate and SEAREG use.
    return max(1, min(1000, round(2.0 * p50))), p50


def _build_graph(coords, radius):
    """Build and validate the graph, or raise ``empty_graph`` with a radius.

    The retry value is measured on this slice by building the graph at candidate
    radii, not copied from a constant. Self-loops are appended, as upstream's
    ``compute_edge_list`` adds ``G + I``: a spot whose only evidence is its own
    expression still has a definition.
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
    graph, because a retry that fails the same check is worse than no retry.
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
    # The scaling did not converge (a clustered or lattice slice); fall back to
    # the spacing-derived radius and leave it to the caller's audit.
    return int(np.clip(round(2.0 * p50), lo, hi))


# ---------------------------------------------------------------- model
def _train_members(xs, src, dst, n_members, n_epochs, seed, n_domains,
                   cluster, cluster_name):
    """Train each member, cluster its embedding, and keep its final encoder.

    One device for every member: a device per member would hold every set of
    weights and every activation buffer at once. Only the four encoder arrays
    are kept on the host; the classifier stage rebuilds one member at a time
    from them, so five members do not triple the peak memory.
    """
    from statools.kernels.stagate_epoch import Epoch

    n, G = xs.shape
    labels, embeddings, params = [], [], []
    device = None
    for m in range(n_members):
        ep = Epoch(xs, src, dst, H=HIDDEN, L=LATENT, seed=int(seed) + m,
                   lr=LR, wd=WEIGHT_DECAY, max_norm=GRAD_CLIP,
                   activation="leaky", dev=device)
        device = ep.dev
        for _ in range(n_epochs):
            ep.epoch()
        ep.bind()
        z = ep.dev.read("z", (n, LATENT), ep.b).astype(np.float32)
        member, _summary = _clustering.cluster(
            z, int(n_domains), cluster, name=cluster_name)
        labels.append(member)
        embeddings.append(z)
        params.append({
            "w1": ep.dev.read("w1", (G, HIDDEN), ep.p),
            "a1s": ep.dev.read("a1s", (HIDDEN,), ep.p),
            "a1d": ep.dev.read("a1d", (HIDDEN,), ep.p),
            "w2": ep.dev.read("w2", (HIDDEN, LATENT), ep.p),
        })
        del ep
    return labels, embeddings, params, device


def _consensus(member_labels, n_domains):
    """``(labels, agreement)``: co-association, then average linkage.

    A pair's agreement is the share of members that put it together. The
    ``1 - agreement`` matrix is cut by average linkage into exactly
    ``n_domains`` -- the construction both the tutorial's consensus step and the
    L2 driver use. With one member there is nothing to combine, so the member's
    own partition is returned.
    """
    labels = np.asarray(member_labels)
    m, n = labels.shape
    agree = np.zeros((n, n), dtype=np.float64)
    for row in labels:
        agree += (row[:, None] == row[None, :])
    agree /= m
    if m == 1:
        return labels[0].astype(np.int64).copy(), agree
    try:
        from sklearn.cluster import AgglomerativeClustering
    except ImportError as exc:
        raise ToolError(
            "unknown_clustering_engine",
            "the co-association consensus needs scikit-learn's average "
            "linkage and it is not installed",
            fix="pip install statools[knn], or run with n_members=1 to keep "
                "one member's partition",
        ) from exc
    model = AgglomerativeClustering(
        n_clusters=int(n_domains), metric="precomputed", linkage="average")
    return model.fit_predict(1.0 - agree).astype(np.int64), agree


def _marker_stage(xs, src, dst, member_z, member_params, consensus, n_members,
                  n_marker_epochs, seed, n_domains, gene_idx, alpha, marker_loss,
                  device):
    """``(saliency, markers, argmax_counts)``; ``(None, {}, None)`` when skipped.

    Each member's classifier is rebuilt from the final encoder arrays and trained
    on that member's own embedding and the consensus labels. The saliency map is
    the gradient of the summed argmax class logits to the expression matrix, as
    upstream's ``get_saliency_map`` computes it; members are relu-clipped before
    the mean, which is upstream's order in ``_compute_smap``/``compute_smaps``.

    ``marker_loss`` is the classifier's loss ('batch' upstream, 'class' the
    deviation). ``argmax_counts`` is the argmax class of every spot for every
    member at the trained weights -- the same argmax the saliency map gathers,
    read before it is discarded, so the collapse check costs nothing.
    """
    if n_marker_epochs == 0:
        return None, {}, None
    from statools.kernels.stagate_epoch import Epoch
    from statools.kernels.stamarker import Classifier, saliency

    n, G = xs.shape
    total = np.zeros((n, G), np.float64)
    counts = []
    for m in range(n_members):
        ep = Epoch(xs, src, dst, H=HIDDEN, L=LATENT, seed=int(seed) + m,
                   lr=LR, wd=WEIGHT_DECAY, max_norm=GRAD_CLIP,
                   activation="leaky", dev=device)
        device = ep.dev
        for name, arr in member_params[m].items():
            ep.dev.queue.write_buffer(
                ep.p[name], 0, np.ascontiguousarray(arr, np.float32).tobytes())
        z = np.asarray(member_z[m], np.float32)
        clf = Classifier(ep.dev, z, np.asarray(consensus, np.uint32),
                         hidden=CLASSIFIER_HIDDEN, n_class=int(n_domains),
                         seed=int(seed) + m, lr=CLASSIFIER_LR,
                         wd=CLASSIFIER_WEIGHT_DECAY, loss=marker_loss)
        for e in range(int(n_marker_epochs)):
            clf.lr = CLASSIFIER_LR * (CLASSIFIER_GAMMA
                                      ** (e // CLASSIFIER_STEP))
            # The loss is not used by the marker path; read it every 25 epochs
            # only to keep the queue bounded, not once per step (the sync was
            # most of a 300-epoch run's wall time).
            clf.step(z, read_loss=(e % 25 == 0))
        clf.dev.read("loss", (1,), clf.b)        # drain the final submissions
        # The saliency backward reuses the encoder's forward activations, so
        # they must be the activations of these classifier weights and this
        # expression matrix -- not the ones training happened to leave behind.
        ep.forward()
        clf.forward_only(z)
        dx, logits = saliency(ep, clf)
        counts.append(np.bincount(logits.argmax(1), minlength=int(n_domains)))
        total += np.maximum(dx, 0.0)
        del clf, ep
    smap = np.ascontiguousarray((total / n_members).astype(np.float32))
    markers = _select_markers(smap, consensus, int(n_domains), gene_idx, alpha)
    if not any(markers.values()):
        raise ToolError(
            "no_markers",
            f"no gene passed marker_alpha={alpha:g} in any of the "
            f"{n_domains} domains",
            fix="lower marker_alpha; 1.5 is the tutorial's threshold and a "
                "higher value is a stricter cut",
            retry_with={"marker_alpha": 0.5} if alpha > 0.5 else None,
        )
    return smap, markers, counts


def _argmax_summary(counts):
    """The trained classifier's argmax class counts, per member, for the summary.

    A collapsed classifier puts nearly every spot in one class column; then
    every domain's saliency is the gradient of that one class and the tables
    cannot be domain-specific. ``max_share`` is the mean over members of the
    largest class's share: 1.0 is total collapse, ~1/n_domains is a classifier
    that uses every class equally.
    """
    if counts is None:
        return None
    per_member = [[int(v) for v in row] for row in counts]
    return {
        "per_member": per_member,
        "max_share": float(np.mean(
            [max(row) / max(sum(row), 1) for row in per_member])),
    }


def _select_markers(saliency, labels, n_domains, gene_idx, alpha):
    """``{domain: [original gene column, ...]}`` by the tutorial's SVG rule.

    The score is the L2 norm of a gene's saliency over the domain's spots. The
    cut is taken on ``log(score + 1e-3)`` and the *original* scores are returned
    above it, which is the tutorial notebook's cell 16, not merely the raw-score
    helper in utils.select_svgs (the two pick different sets because the log
    compresses the high tail).
    """
    labels = np.asarray(labels)
    out = {}
    for d in range(n_domains):
        rows = labels == d
        if not rows.any():
            out[str(d)] = []
            continue
        scores = np.linalg.norm(np.asarray(saliency)[rows], axis=0)
        logs = np.log(scores + 1e-3)
        mu, sd = float(logs.mean()), float(logs.std())
        keep = np.flatnonzero(logs > mu + float(alpha) * sd)
        out[str(d)] = [int(gene_idx[i]) for i in keep]
    return out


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


def _score_labels(member_labels, consensus, truth, seeds):
    """Every member's ARI and the consensus's, or a reason they are absent.

    Reporting only the consensus would hide the L2 result this tool was built
    around: the consensus came out below the member mean. The caller gets all
    five member numbers, their spread, and the consensus next to them.
    """
    if truth is None:
        return {"truth": None, "members": None, "consensus": None,
                "note": "no truth labels supplied; pass truth_key= to score "
                        "the members and the consensus"}
    t = np.asarray(getattr(truth, "values", truth))
    keep = _truth_mask(t)
    n_scored = int(keep.sum())
    if n_scored < 2 or np.unique(t[keep]).size < 2:
        return {"truth": "supplied", "n_scored": n_scored,
                "members": None, "consensus": None,
                "note": "fewer than two labelled classes; an ARI is undefined"}
    member_aris = [_ari(np.asarray(lab)[keep], t[keep])
                   for lab in member_labels]
    return {
        "truth": "supplied",
        "n_scored": n_scored,
        "n_truth_classes": int(np.unique(t[keep]).size),
        "members": [{"seed": int(s), "ari": float(v)}
                    for s, v in zip(seeds, member_aris)],
        "member_mean": float(np.mean(member_aris)),
        "member_min": float(np.min(member_aris)),
        "member_max": float(np.max(member_aris)),
        "consensus": float(_ari(np.asarray(consensus)[keep], t[keep])),
    }


# ---------------------------------------------------------------- write
def _device_name(dev) -> str:
    """The adapter's own name, recorded so a timing can be traced to a card."""
    info = getattr(dev.adapter, "info", {})
    return str(info.get("device")) if hasattr(info, "get") else str(info)


def _write(adata, consensus, member_labels, embeddings, saliency, gene_idx,
           n_vars, gene_names, markers, summary, provenance):
    """Write the domains, every member, the saliency, the markers and summary."""
    adata.obs["domain"] = np.asarray(consensus, np.int64)
    adata.obsm["STAMarker_member_labels"] = np.asarray(
        member_labels, np.int64).T
    adata.obsm["STAMarker_members"] = np.concatenate(
        [np.asarray(e, np.float32) for e in embeddings], axis=1)
    if saliency is None:
        layer = np.full((np.asarray(consensus).size, n_vars), np.nan, np.float32)
    elif gene_idx.size == n_vars:
        layer = saliency
    else:
        # The classifier only covers the selected genes; NaN is the honest
        # marker for "not computed", as in stagate's decoder layer.
        layer = np.full((saliency.shape[0], n_vars), np.nan, np.float32)
        layer[:, gene_idx] = saliency
    adata.layers["STAMarker_saliency"] = layer
    adata.uns["STAMarker_markers"] = {
        str(d): ([str(gene_names[g]) if gene_names is not None else int(g)
                  for g in genes])
        for d, genes in markers.items()}
    adata.uns["STAMarker_summary"] = summary
    _state.publish(adata, "stamarker", provenance,
                   obsm=("STAMarker_member_labels", "STAMarker_members"),
                   obs=("domain",),
                   uns=("STAMarker_markers", "STAMarker_summary"))
