"""The ruled parameter table STAGE's record carries.

Each rule names where its value came from: the coordinate divisor, the split,
the epoch and batch budgets, the seed, and the model's constants. One table,
projected back to bare values for ``provenance['params']``.
"""
from __future__ import annotations

import inspect

from statools import _runrecord as _record
from statools.stage._notes import (
    DEC,
    ENC,
    LR,
    N_PROJ,
    W_L1,
    W_RECON,
    W_W,
    XD,
)


def _stage():
    """The registered entry point, imported at call time (the entry imports us)."""
    from statools.stage import stage

    return stage


def _coord_rule(coord_sf) -> str:
    """The divisor is the tutorial's 77 unless someone changed it."""
    dflt = inspect.signature(_stage()).parameters["coord_sf"].default
    return ("the tutorial's coord_sf=77 on the 10x array grid"
            if coord_sf == dflt else "caller")


def _split_rule(down_ratio) -> str:
    dflt = inspect.signature(_stage()).parameters["down_ratio"].default
    return ("the tutorial's down_ratio=0.5" if down_ratio == dflt else "caller")


def _batch_rule(batch_size) -> str:
    dflt = inspect.signature(_stage()).parameters["batch_size"].default
    return ("the tutorial's batch_size=512" if batch_size == dflt else "caller")


def _epochs_rule(n_epochs) -> str:
    """The default is the L2 row's 600-step protocol, not a tracer budget."""
    dflt = inspect.signature(_stage()).parameters["n_epochs"].default
    return ("the L2 row's 600-step protocol (200 epochs x 3 batches of 512); "
            "the driver's argv fallback is 30 and the tutorial asks for 2000"
            if n_epochs == dflt else "caller")


def _seed_rule(seed) -> str:
    dflt = inspect.signature(_stage()).parameters["seed"].default
    return "the tutorial's seed=1234" if seed == dflt else "caller"


def _params_record(spatial_key, coord_sf, coord_stats, down_ratio, n_epochs,
                   batch_size, batch_used, n_hvg, hvg_flavor, selected_hvgs,
                   seed, steps, per_epoch, loss_first, loss_last, trained,
                   held_out) -> dict:
    """The params half of the record, each value next to the rule behind it.

    The evidence carried next to each budget is what was measured *in this
    run* -- the split size, the graph-free coordinate span, the loss endpoints
    -- not the row's number, so a reader can see whether a changed parameter
    moved the quantity it was supposed to move.
    """
    return {
        "spatial_key": _record.param(
            spatial_key, _record.rule_for(_stage(), "spatial_key", spatial_key)),
        "coord_sf": _record.param(
            float(coord_sf), _coord_rule(coord_sf),
            {"span": coord_stats["span"],
             "span_scaled": coord_stats["span_scaled"],
             "max_abs_scaled": coord_stats["max_abs_scaled"]}),
        "down_ratio": _record.param(
            float(down_ratio), _split_rule(down_ratio),
            {"trained": int(trained), "held_out": int(held_out)}),
        "n_epochs": _record.param(
            int(n_epochs), _epochs_rule(n_epochs),
            {"steps": int(steps), "batches_per_epoch": int(per_epoch),
             "loss_first": round(float(loss_first), 6),
             "loss_last": round(float(loss_last), 6)}),
        "batch_size": _record.param(
            int(batch_size), _batch_rule(batch_size),
            {"batch_used": int(batch_used)}),
        "n_hvg": _record.param(
            int(n_hvg), _record.rule_for(_stage(), "n_hvg", n_hvg),
            {"selected": int(selected_hvgs)}),
        "hvg_flavor": _record.param(
            hvg_flavor, _record.rule_for(_stage(), "hvg_flavor", hvg_flavor)),
        "seed": _record.param(int(seed), _seed_rule(seed)),
        "model": _record.param(
            {"encoder": list(ENC) + [XD],
             "decoder": [XD] + list(DEC),
             "activation": "relu on every block and both heads",
             "batch_norm": "batch statistics; no running estimates",
             "lr": LR, "w_recon": W_RECON, "w_w": W_W, "w_l1": W_L1,
             "projections": N_PROJ},
            "the vendored model.py/loss.py constants (STAGE()'s defaults)",
        ),
    }
