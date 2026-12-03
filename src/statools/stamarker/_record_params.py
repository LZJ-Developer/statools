"""The ruled parameter table STAMarker's record carries.

Each rule names where its value came from: the graph radius, the ensemble
budget, the HVGs, the engine and the two model stages. One table, projected
back to bare values for ``provenance['params']``.
"""
from __future__ import annotations

from statools import _runrecord as _record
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
    WEIGHT_DECAY,
)


def _stamarker():
    """The registered entry point, imported at call time (the entry imports us)."""
    from statools.stamarker import stamarker

    return stamarker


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
        "spatial_key": _record.param(
            spatial_key, _record.rule_for(_stamarker(), "spatial_key",
                                          spatial_key)),
        "n_domains": _record.param(
            int(n_domains), _record.domains_rule(_stamarker(), n_domains)),
        "n_members": _record.param(
            int(n_members), _record.rule_for(_stamarker(), "n_members",
                                             n_members)),
        "radius": radius,
        "n_epochs": _record.param(
            int(n_epochs), _record.rule_for(_stamarker(), "n_epochs", n_epochs)),
        "n_hvg": _record.param(
            int(n_hvg), _record.rule_for(_stamarker(), "n_hvg", n_hvg),
            {"selected": int(selected_hvgs)}),
        "hvg_flavor": _record.param(
            hvg_flavor,
            _record.rule_for(_stamarker(), "hvg_flavor", hvg_flavor)),
        "seed": _record.param(
            int(seed), _record.rule_for(_stamarker(), "seed", seed)),
        "member_seeds": _record.param(
            [int(seed) + m for m in range(int(n_members))],
            "seed + member index (the L2 driver's rule)"),
        "cluster": _record.param(
            cluster_engine,
            cluster_rule
            or _record.rule_for(_stamarker(), "cluster", cluster_engine)),
        "n_marker_epochs": _record.param(
            int(n_marker_epochs),
            _record.rule_for(_stamarker(), "n_marker_epochs", n_marker_epochs)),
        "marker_alpha": _record.param(
            float(marker_alpha),
            _record.rule_for(_stamarker(), "marker_alpha", marker_alpha)),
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
