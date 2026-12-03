"""The ruled parameter table STASCAN's record carries.

Each rule names where its value came from: the patch geometry, the epoch and
batch budgets, the split and the weights. One table, projected back to bare
values for ``provenance['params']``.
"""
from __future__ import annotations

import inspect

import numpy as np

from statools import _runrecord as _record
from statools.stascan._notes import DROP, HIDDEN, MOMENTUM


def _stascan():
    """The registered entry point, imported at call time (the entry imports us)."""
    from statools.stascan import stascan

    return stascan


def _crop_rule(crop_size) -> str:
    dflt = inspect.signature(_stascan()).parameters["crop_size"].default
    return ("the tutorial's crop_size=40 (demo1.md:36)"
            if crop_size == dflt else "caller")


def _patch_rule(patch_size) -> str:
    dflt = inspect.signature(_stascan()).parameters["patch_size"].default
    return ("the tutorial's PIL NEAREST resize to 224" if patch_size == dflt
            else "caller (a reduced kernel shape, not the tutorial's)")


def _epochs_rule(n_epochs) -> str:
    dflt = inspect.signature(_stascan()).parameters["n_epochs"].default
    return ("the L2 driver's measured budget (200); the row's 0.8596 is at 200"
            if n_epochs == dflt else "caller")


def _batch_rule(batch_size) -> str:
    dflt = inspect.signature(_stascan()).parameters["batch_size"].default
    return ("the L2 driver's batch (32; upstream's DataLoader batch_size)"
            if batch_size == dflt else "caller")


def _lr_rule(lr) -> str:
    dflt = inspect.signature(_stascan()).parameters["lr"].default
    return ("the L2 driver's SGD lr=1e-3 (BuildModel.base_model)"
            if lr == dflt else "caller")


def _validation_rule(fraction) -> str:
    dflt = inspect.signature(_stascan()).parameters[
        "validation_fraction"].default
    return ("the tutorial's per-class 20% test split "
            "(preparation.Shuffler.Dataset_divider)"
            if fraction == dflt else "caller")


def _seed_rule(seed) -> str:
    dflt = inspect.signature(_stascan()).parameters["seed"].default
    return ("the authors' tutorial seed (1234)" if seed == dflt else "caller")


def _split_rule(split_seed) -> str:
    dflt = inspect.signature(_stascan()).parameters["split_seed"].default
    return ("the L2 driver's split and shuffle RandomState(0)"
            if split_seed == dflt else "caller")


def _scale_rule(image_scale) -> str:
    dflt = inspect.signature(_stascan()).parameters["image_scale"].default
    return ("the coordinates are already in image pixels (1.0)"
            if image_scale == dflt else "caller")


def _prior_rule(prior_key) -> str:
    if prior_key is None:
        return "dict form: prior_labels (there is no obs column)"
    dflt = inspect.signature(_stascan()).parameters["prior_key"].default
    return "tool default (unchanged)" if prior_key == dflt else "caller"


def _num(value):
    """A JSON-safe float: a diverged trace's NaN/None is None, not NaN."""
    if value is None:
        return None
    v = float(value)
    return None if not np.isfinite(v) else round(v, 6)


def _params_record(spatial_key, prior_key, crop_size, patch_size, n_epochs,
                   batch_size, lr, validation_fraction, seed, split_seed,
                   image_scale, weights_source, weights_file, frame_stats,
                   split_stats, history, kernels) -> dict:
    """The params half of the record, each value next to the rule behind it.

    The evidence carried next to each budget is what was measured *in this
    run*, not the row's number, so a reader can see whether a changed
    parameter moved the quantity it was supposed to move. A weight file is
    recorded by source and basename, not by an absolute local path.
    """
    train = sum(row["train"] for row in split_stats.values())
    validation = sum(row["validation"] for row in split_stats.values())
    epochs_seen = len(history["loss"])
    return {
        "spatial_key": _record.param(
            spatial_key, _record.rule_for(_stascan(), "spatial_key", spatial_key)),
        "prior_key": _record.param(prior_key, _prior_rule(prior_key)),
        "crop_size": _record.param(
            int(crop_size), _crop_rule(crop_size),
            {"patch_px": 2 * int(crop_size), "resized_to": int(patch_size)}),
        "patch_size": _record.param(
            int(patch_size), _patch_rule(patch_size),
            {"resized_to": int(patch_size),
             "head_fan_in": int(512 * (int(patch_size) // 32) ** 2)}),
        "n_epochs": _record.param(
            int(n_epochs), _epochs_rule(n_epochs),
            {"epochs_seen": epochs_seen,
             "loss_first": _num(history["loss"][0] if epochs_seen else None),
             "loss_last": _num(history["loss"][-1] if epochs_seen else None),
             "accuracy_last": _num(
                 history["accuracy"][-1] if epochs_seen else None),
             "val_accuracy_last": _num(
                 history["val_accuracy"][-1] if epochs_seen else None)}),
        "batch_size": _record.param(
            int(batch_size), _batch_rule(batch_size),
            {"batches_per_epoch": int(np.ceil(train / max(int(batch_size), 1)))}),
        "lr": _record.param(float(lr), _lr_rule(lr)),
        "validation_fraction": _record.param(
            float(validation_fraction), _validation_rule(validation_fraction),
            {"train": int(train), "validation": int(validation),
             "per_class": split_stats}),
        "seed": _record.param(int(seed), _seed_rule(seed)),
        "split_seed": _record.param(
            int(split_seed), _split_rule(split_seed),
            {"train": int(train), "validation": int(validation)}),
        "image_scale": _record.param(
            float(image_scale), _scale_rule(image_scale),
            {"x_range": frame_stats["x_range"],
             "y_range": frame_stats["y_range"],
             "image_wh": frame_stats["image_wh"],
             "rounding_max": frame_stats["rounding_max"]}),
        "weights": _record.param(
            {"source": weights_source, "file": weights_file},
            "the authors' Keras VGG16 no-top checkpoint (h5py, no Keras)",
            {"kernels": int(kernels)}),
        "model": _record.param(
            {"arch": "vgg16", "pretrained": "keras_caffe",
             "preprocess": "raw (RGB/255, no mean subtraction)",
             "head": [HIDDEN, len(split_stats)], "dropout": DROP,
             "optimizer": {"name": "sgd", "lr": float(lr),
                           "momentum": MOMENTUM},
             "augmentation": "none (the L2 driver's protocol)"},
            "the authors' STASCANNet, carried by kernels/stascan_net/"),
    }


