"""STAMarker's entry point: an ensemble of domains, and their markers.

One stage per module: the inputs (``_input``), the HVGs and the graph
(``_features``), the ensemble and consensus (``_train``), the readouts
(``_readout``) and the write-back (``_write``). The design notes live in
``_notes``; this file keeps the contract: the typed entry point, its ``Result``
and ``WRITES``.
"""
from __future__ import annotations

import time
from typing import Annotated, Any

import numpy as np

from statools import _clustering, _methods
from statools import _runrecord as _record
from statools._device import device_name
from statools._registry import tool
from statools._schema import Param
from statools._version import __version__
from statools.errors import ToolError
from statools.stamarker._contract import (
    OPTIONAL_WRITES,
    WRITES,
    StamarkerResult,
)
from statools.stamarker._features import _build_graph, _prepare
from statools.stamarker._input import _read_input, _resolve_radius, _truth_mask
from statools.stamarker._notes import (
    CLASSIFIER_GAMMA,
    CLASSIFIER_HIDDEN,
    CLASSIFIER_LR,
    CLASSIFIER_STEP,
    CLASSIFIER_WEIGHT_DECAY,
    GRAD_CLIP,
    HIDDEN,
    LATENT,
    LR,
    MARKER_ALPHA,
    TARGET_SUM,
    UPSTREAM_COMMIT,
    WEIGHT_DECAY,
)
from statools.stamarker._readout import (
    _argmax_summary,
    _score_labels,
    _select_markers,
)
from statools.stamarker._record_params import _marker_loss_rule, _params_record
from statools.stamarker._train import _consensus, _marker_stage, _train_members
from statools.stamarker._write import _write

RESULT = StamarkerResult

METHOD = _methods.MethodSpec(
    verb="domain",
    method="stamarker",
    link_inputs={"spatial": {"spatial_key": "source.key",
                              "radius": "params.radius"}},
    result_roles={
        "domain": ("obs", "domain", False),
        "member_labels": ("obsm", "STAMarker_member_labels", False),
        "members": ("obsm", "STAMarker_members", False),
        "saliency": ("layers", "STAMarker_saliency", False),
        "markers": ("uns", "STAMarker_markers", False),
        "summary": ("uns", "STAMarker_summary", False),
    },
)
_methods.register(METHOD, WRITES, OPTIONAL_WRITES, module=__name__)

__all__ = [
    "CLASSIFIER_GAMMA",
    "CLASSIFIER_HIDDEN",
    "CLASSIFIER_LR",
    "CLASSIFIER_STEP",
    "CLASSIFIER_WEIGHT_DECAY",
    "GRAD_CLIP",
    "HIDDEN",
    "LATENT",
    "LR",
    "MARKER_ALPHA",
    "OPTIONAL_WRITES",
    "RESULT",
    "TARGET_SUM",
    "UPSTREAM_COMMIT",
    "WEIGHT_DECAY",
    "WRITES",
    "StamarkerResult",
    "_argmax_summary",
    "_build_graph",
    "_consensus",
    "_marker_loss_rule",
    "_marker_stage",
    "_params_record",
    "_prepare",
    "_read_input",
    "_resolve_radius",
    "_score_labels",
    "_select_markers",
    "_train_members",
    "_truth_mask",
    "_write",
    "stamarker",
]

@tool
def stamarker(
    data: Annotated[Any, Param(
        description="AnnData-like object with obs/obsm/layers and spot "
                    "coordinates, or a dict with 'x' (n x G float32 counts), "
                    "'coords' (n x 2 or n x 3), and optionally 'genes' and "
                    "'truth'.")],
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
        - ``data.uns['statools']``: provenance.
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
                    else _record.rule_for(stamarker, "cluster", cluster))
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
        "device": device_name(device),
    }
    provenance = {
        "tool": "stamarker",
        "version": __version__,
        "seed": int(seed),
        "model": {"hidden": [HIDDEN, LATENT], "activation": "leaky",
                  "lr": LR, "weight_decay": WEIGHT_DECAY,
                  "grad_clip": GRAD_CLIP},
        "classifier": {"hidden": list(CLASSIFIER_HIDDEN),
                       "lr": CLASSIFIER_LR,
                       "weight_decay": CLASSIFIER_WEIGHT_DECAY,
                       "loss": marker_loss,
                       "training_on": "all spots (upstream: 90/10 split)"},
        "device": device_name(device),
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
        truth_key, _record.rule_for(stamarker, "truth_key", truth_key))
    # One ruled table: the record carries it, and ``params`` is its values
    # only, so a default and its rule cannot drift apart.
    provenance["params"] = _record.flat(record_params)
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
        device=device_name(device),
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
