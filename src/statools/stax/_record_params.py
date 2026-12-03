"""The ruled parameter table STAX's record carries.

Each rule names where its value came from: the radius, the epoch and seed
budgets, the smoothing radius and the fixed model constants. One table,
projected back to bare values for ``provenance['params']``.
"""
from __future__ import annotations

import inspect

from statools import _runrecord as _record
from statools.stax._notes import (
    ALPHA,
    BETA,
    GRAD_CLIP,
    HEADS,
    HIDDEN,
    LATENT,
    LR,
    MULTIPLE,
    WEIGHT_DECAY,
)


def _stax():
    """The registered entry point, imported at call time (the entry imports us)."""
    from statools.stax import stax

    return stax


def _radius_rule(radius) -> str:
    """The radius is the tutorial's Visium cutoff unless the caller changed it."""
    dflt = inspect.signature(_stax()).parameters["radius"].default
    return ("the tutorial's rad_cutoff=150 on Visium pixels "
            "(tools/run_l2_stax.py)" if radius == dflt else "caller")


def _epochs_rule(n_epochs) -> str:
    """The default is the L2 driver's own budget, which is also the tutorial's."""
    dflt = inspect.signature(_stax()).parameters["n_epochs"].default
    return ("the L2 driver's measured protocol (tools/run_l2_stax.py, 300 "
            "epochs at seed 0)" if n_epochs == dflt else "caller")


def _seed_rule(seed) -> str:
    """The default is the tutorial's random_seed=0, the driver's own seed."""
    dflt = inspect.signature(_stax()).parameters["seed"].default
    return ("the tutorial's random_seed=0 (tools/run_l2_stax.py's default)"
            if seed == dflt else "caller")


def _smooth_rule(smooth_radius) -> str:
    """The default is mclust_R's smoothing radius, the tutorial's readout."""
    dflt = inspect.signature(_stax()).parameters["smooth_radius"].default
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
        "spatial_key": _record.param(
            spatial_key, _record.rule_for(_stax(), "spatial_key", spatial_key)),
        "n_domains": _record.param(
            int(n_domains), _record.domains_rule(
                _stax(), n_domains,
                tutorial="the tutorial's count on its seven-domain sections",
                detail="it uses five on 151669-151672")),
        "radius": radius,
        "n_epochs": epochs,
        "n_hvg": _record.param(
            int(n_hvg), _record.rule_for(_stax(), "n_hvg", n_hvg),
            {"selected": int(selected_hvgs)}),
        "hvg_flavor": _record.param(
            hvg_flavor, _record.rule_for(_stax(), "hvg_flavor", hvg_flavor)),
        "seed": _record.param(int(seed), _seed_rule(seed)),
        "cluster": _record.param(
            cluster_engine,
            cluster_rule or _record.rule_for(_stax(), "cluster", cluster_engine)),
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
