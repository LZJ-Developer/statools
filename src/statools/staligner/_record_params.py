"""Host-side helpers for :mod:`statools.staligner` (moved verbatim)."""
from __future__ import annotations

import inspect

from statools import _runrecord as _record
from statools.staligner._notes import (
    ACTIVATION,
    GRAD_CLIP,
    HIDDEN,
    LATENT,
    LR,
    WEIGHT_DECAY,
)


def _staligner():
    """The registered entry point, imported at call time (the entry imports us)."""
    from statools.staligner import staligner

    return staligner


def _radius_rule(radius) -> str:
    """A fixed cutoff is the tutorial's number; None is derived per section."""
    if radius is None:
        return "2 x median NN spacing, derived per section"
    dflt = inspect.signature(_staligner()).parameters["radius"].default
    return ("the tutorial's fixed rad_cutoff=150 (Tutorial_DLPFC.md:66)"
            if radius == dflt else "caller")


def _epochs_rule(n_epochs) -> str:
    dflt = inspect.signature(_staligner()).parameters["n_epochs"].default
    return ("the L2 driver's 1000 (500 plain + 500 triplet)"
            if n_epochs == dflt else "caller")


def _pretrain_rule(pretrain_epochs) -> str:
    dflt = inspect.signature(_staligner()).parameters["pretrain_epochs"].default
    return ("the L2 driver's 500 plain epochs (train_STAligner.py:170)"
            if pretrain_epochs == dflt else "caller")


def _hvg_rule(n_hvg, hvg_flavor) -> str:
    dflt = inspect.signature(_staligner()).parameters["n_hvg"].default
    dflt_flavor = inspect.signature(_staligner()).parameters["hvg_flavor"].default
    if n_hvg != dflt:
        return "caller"
    return ("the tutorial's per-section seurat_v3 top-5000 (Tutorial_DLPFC.md:70)"
            if hvg_flavor == dflt_flavor else
            "the tutorial's per-section top-5000, ranked by a caller-chosen "
            "flavor")


def _knn_rule(k_mnn) -> str:
    dflt = inspect.signature(_staligner()).parameters["k_mnn"].default
    return ("the tutorial's knn_neigh=50 (Tutorial_DLPFC.md:117)"
            if k_mnn == dflt else "caller")


def _rebuild_rule(rebuild_every) -> str:
    dflt = inspect.signature(_staligner()).parameters["rebuild_every"].default
    return ("the tutorial's 100-epoch rebuild (train_STAligner.py:186)"
            if rebuild_every == dflt else "caller")


def _margin_rule(margin) -> str:
    dflt = inspect.signature(_staligner()).parameters["margin"].default
    return ("upstream's TripletMarginLoss default 1.0" if margin == dflt
            else "caller")


def _params_record(spatial_key, slice_key, n_domains, radius, graph_stats,
                   n_epochs, pretrain_epochs, n_hvg, hvg_flavor, k_mnn,
                   rebuild_every, margin, seed, cluster_engine, per_section_hvg,
                   shared_hvg, cluster_rule=None) -> dict:
    """The params half of the record, each value next to the rule behind it.

    ``radius`` separates the tutorial's fixed cutoff from a radius derived from
    each section's measured spacing, and carries this run's measured
    ``nn_p50``/median degree rather than the row's 150. ``n_hvg`` carries both
    the per-section request and the intersection the model actually saw.
    """
    p50 = {s: g["nn_p50"] for s, g in graph_stats.items()}
    degree = {s: g["median_degree"] for s, g in graph_stats.items()}
    radius_param = _record.param(
        None if radius is None else int(radius), _radius_rule(radius),
        {"nn_p50": p50, "median_degree": degree})
    return {
        "spatial_key": _record.param(
            spatial_key, _record.rule_for(_staligner(), "spatial_key",
                                          spatial_key)),
        "slice_key": _record.param(
            slice_key, _record.rule_for(_staligner(), "slice_key", slice_key)),
        "n_domains": _record.param(
            int(n_domains), _record.domains_rule(_staligner(), n_domains)),
        "radius": radius_param,
        "radius_by_section": _record.param(
            {s: int(g["radius"]) for s, g in graph_stats.items()},
            "measured per section from this run's graph"),
        "n_epochs": _record.param(int(n_epochs), _epochs_rule(n_epochs)),
        "pretrain_epochs": _record.param(
            int(pretrain_epochs), _pretrain_rule(pretrain_epochs)),
        "n_hvg": _record.param(
            int(n_hvg), _hvg_rule(n_hvg, hvg_flavor),
            {"per_section": per_section_hvg, "shared": int(shared_hvg)}),
        "hvg_flavor": _record.param(
            hvg_flavor, _record.rule_for(_staligner(), "hvg_flavor",
                                         hvg_flavor)),
        "k_mnn": _record.param(int(k_mnn), _knn_rule(k_mnn)),
        "rebuild_every": _record.param(
            int(rebuild_every), _rebuild_rule(rebuild_every)),
        "margin": _record.param(float(margin), _margin_rule(margin)),
        "seed": _record.param(int(seed), _record.rule_for(_staligner(), "seed",
                                                          seed)),
        "cluster": _record.param(
            cluster_engine,
            cluster_rule or _record.rule_for(_staligner(), "cluster",
                                             cluster_engine)),
        "model": _record.param(
            {"hidden": [HIDDEN, LATENT], "lr": LR,
             "weight_decay": WEIGHT_DECAY, "grad_clip": GRAD_CLIP,
             "activation": ACTIVATION},
            "the vendored Trainer's constants (upstream 7ccad57)"),
    }
