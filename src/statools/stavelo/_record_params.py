"""The ruled parameter table STAVELO's record carries.

Each rule names where its value came from: the radius graph, the gene filter,
the epoch and learning-rate budgets, and the seed. One table, projected back to
bare values for ``provenance['params']``.
"""
from __future__ import annotations

import inspect

from statools import _runrecord as _record
from statools.stavelo._notes import GRAD_CLIP, HIDDEN, TERM_W, WEIGHT_DECAY


def _stavelo():
    """The registered entry point, imported at call time (the entry imports us)."""
    from statools.stavelo import stavelo

    return stavelo


def _radius_rule(radius) -> str:
    """150 is the tutorial's Visium-pixel cutoff unless the caller changed it."""
    dflt = inspect.signature(_stavelo()).parameters["radius"].default
    return ("the tutorial's rad_cutoff=150 on Visium pixels"
            if radius == dflt else "caller")


def _epochs_rule(n_epochs) -> str:
    """Here the default is the row's budget, not a tracer: the row is at 1000."""
    dflt = inspect.signature(_stavelo()).parameters["n_epochs"].default
    return ("the authors' default and the L2 row's budget (1000 epochs); the "
            "row's 0.660/0.942 is at this value"
            if n_epochs == dflt else "caller")


def _shared_counts_rule(min_shared_counts) -> str:
    """The filter value is a per-platform prior, so name where it came from."""
    dflt = inspect.signature(_stavelo()).parameters["min_shared_counts"].default
    return ("the tutorials' value for Visium and slide-seq "
            "filter_and_normalize(min_shared_counts=2); the Stereo-seq "
            "tutorials pass 1" if min_shared_counts == dflt else "caller")


def _seed_rule(seed) -> str:
    dflt = inspect.signature(_stavelo()).parameters["seed"].default
    return ("the tutorial's random_seed=1234 / the L2 driver's "
            "RandomState(1234)" if seed == dflt else "caller")


def _lr_rule(lr) -> str:
    dflt = inspect.signature(_stavelo()).parameters["lr"].default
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
        "spatial_key": _record.param(
            spatial_key, _record.rule_for(_stavelo(), "spatial_key", spatial_key)),
        "radius": _record.param(
            float(radius), _radius_rule(radius),
            {"edges": int(graph_stats["edges"]),
             "median_degree": float(graph_stats["median_degree"]),
             "isolated_spots": int(graph_stats["isolated_spots"])}),
        # The count that ran, not the one requested: the shared-count filter
        # runs first, and a record saying 500 for a 487-gene fit travels.
        "n_hvg": _record.param(
            int(selected),
            ("the shared-count filter leaves fewer genes than n_hvg"
             if int(selected) < int(n_hvg)
             else _record.rule_for(_stavelo(), "n_hvg", n_hvg)),
            {"requested": int(n_hvg), "selected": int(selected),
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
