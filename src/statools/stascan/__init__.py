"""STASCAN's entry point: a histology image, its cell-type prior, and spots.

One stage per module: the parameters and inputs (``_input``), the image frame
and patches (``_frame``), the prior split (``_split``), the pretrained weights
(``_weights``), the classifier (``_train``), the readouts (``_readout``) and
the write-back (``_write``). The design notes live in ``_notes``; this file
keeps the contract: the typed entry point, its ``Result`` and ``WRITES``.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Annotated, Any

import numpy as np

from statools import _methods
from statools import _runrecord as _record
from statools._numeric import require_finite
from statools._registry import tool
from statools._schema import Param
from statools._version import __version__
from statools.errors import ToolError
from statools.stascan._contract import (
    OPTIONAL_WRITES,
    WRITES,
    StascanResult,
)
from statools.stascan._frame import _frame, _landed_scale, _patches, _resize_nearest
from statools.stascan._input import _check_parameters, _image, _priors, _read_input
from statools.stascan._notes import (
    BATCH,
    CROP,
    DROP,
    HIDDEN,
    IMAGE_SCALE,
    LR,
    MOMENTUM,
    N_EPOCHS,
    PATCH_SIZE,
    PATCH_SIZES,
    SEED,
    SPLIT_SEED,
    UPSTREAM_COMMIT,
    VALIDATION_FRACTION,
)
from statools.stascan._readout import _summary
from statools.stascan._record_params import _params_record, _prior_rule
from statools.stascan._split import _split_priors, _split_stats
from statools.stascan._train import _predict, _train
from statools.stascan._weights import _default_weights, _weights_path
from statools.stascan._write import _write

RESULT = StascanResult

METHOD = _methods.MethodSpec(
    verb="align",
    method="stascan",
    link_inputs={"spatial": {"spatial_key": "source.key"}},
    result_roles={
        "label": ("obs", "stascan_label", False),
        "class": ("obs", "stascan_class", False),
        "probabilities": ("obsm", "STASCAN_probabilities", False),
        "summary": ("uns", "STASCAN_summary", False),
    },
)
_methods.register(METHOD, WRITES, OPTIONAL_WRITES, module=__name__)

__all__ = [
    "OPTIONAL_WRITES",
    "RESULT",
    "WRITES",
    "StascanResult",
    "_check_parameters", "_default_weights",
    "_frame",
    "_image",
    "_landed_scale",
    "_params_record",
    "_patches",
    "_prior_rule",
    "_priors",
    "_read_input",
    "_resize_nearest",
    "_split_priors",
    "_split_stats",
    "stascan",
]

@tool
def stascan(
    data: Annotated[Any, Param(
        description="AnnData-like object with obs/obsm/layers (coordinates in "
                    "obsm[spatial_key], one prior label per spot in "
                    "obs[prior_key]), or a dict with 'coords' (n x 2 image "
                    "pixel positions) and 'prior_labels' (n,).")],
    *,
    image: Annotated[Any, Param(
        description="H&E pixels, (height, width, 3), in the same pixel space "
                    "as the coordinates: a uint8 array scaled by 1/255, or a "
                    "float array already in [0, 1]. Load it before calling "
                    "(for example np.asarray(Image.open(path).convert('RGB'))); "
                    "PIL is not a dependency of this package, and a grayscale "
                    "array is refused rather than silently broadcast.")],
    spatial_key: Annotated[str, Param(
        description="obsm key holding the spot coordinates, in the image's "
                    "pixel frame: x is the column, y the row.")] = "spatial",
    prior_key: Annotated[str | None, Param(
        description="obs column holding one prior label per spot, blank for a "
                    "spot that is not a prior. Required for the object form; "
                    "the dict form reads 'prior_labels' when it is omitted. "
                    "This entry trains on the labels it is given, so building "
                    "the tutorial's 'joint' prior from two prelabelling files "
                    "is the caller's preparation.")] = None,
    crop_size: Annotated[int, Param(
        description="Pixel radius of the patch cropped at every spot; the patch "
                    "is 2 x crop_size square. The patch must fit inside the "
                    "image, or the call is refused with a frame correction.",
        ge=4, le=200, unit="pixels",
        basis={"kind": "claim", "evidence": [
            ("STASCAN demo1.md:36: crop_size = 40 (the Vignettes' own "
             "Module 1 value)"),
            ("tools/run_l2_stascan.py crops the same 80x80 window before "
             "resizing it to 224")]})] = CROP,
    patch_size: Annotated[int, Param(
        description="Side the patch is resampled to. 224 is the tutorial's "
                    "target and the only value the Keras VGG16 conv stack is "
                    "normally run at; the smaller values run the same kernels "
                    "at a reduced resolution for cheap checks and are not the "
                    "tutorial's network. The head's fan-in follows from this "
                    "side, as at the kernel's own 512*7*7 for 224.",
        choices=PATCH_SIZES)] = PATCH_SIZE,
    n_epochs: Annotated[int, Param(
        description="Training epochs, each one pass over the shuffled prior "
                    "crops followed by a validation pass. The default is the "
                    "L2 driver's measured 200, where val_accuracy is 49/57; at "
                    "the driver's earlier 50-epoch default it was 0.7193 and "
                    "the 7-spot Neural class was never predicted.",
        ge=1, le=500,
        basis={"kind": "claim", "evidence": [
            ("tools/run_l2_stascan.py: 200 epochs, 231 train / 57 validation, "
             "val_accuracy 0.8596 = 49/57"),
            ("the same driver at 50 epochs: 0.7193 (36/57), which reads as a "
             "budget, not a defect")]})] = N_EPOCHS,
    batch_size: Annotated[int, Param(
        description="Patches per SGD step; the kernel's buffers are sized for "
                    "this many, so a smaller value lowers the device memory.",
        ge=1, le=256,
        basis={"kind": "claim", "evidence": [
            ("model.BuildModel sets batch_size = 32, and the L2 driver runs "
             "batch_size 32"),
            ("kernels/stascan_net.StascanNet sizes its activations and "
             "gradients for the batch_size")]})] = BATCH,
    lr: Annotated[float, Param(
        description="SGD learning rate; the tutorial's optimizer is SGD with "
                    "momentum 0.9 and no weight decay.",
        ge=1e-5, le=1e-1,
        basis={"kind": "claim", "evidence": [
            ("model.BuildModel.base_model: SGD(lr=1e-3, momentum=0.9), the "
             "value the L2 driver runs"),
            "tools/run_l2_stascan.py passes the same 1e-3"]})] = LR,
    validation_fraction: Annotated[float, Param(
        description="Share of each prior class held out for validation "
                    "(Shuffler.Dataset_divider moves int(n * fraction) per "
                    "class). A class with fewer than 5 prior spots can yield "
                    "no validation row; the summary then reports the accuracy "
                    "as absent rather than as zero.",
        ge=0.05, le=0.5,
        basis={"kind": "claim", "evidence": [
            ("preparation.Shuffler.Dataset_divider: int(len(images) * "
             "shuffle_scale) per class, shuffle_scale=0.2 by default"),
            ("the tutorial's 25/76/7/180 prior classes give 5+15+1+36 = 57 "
             "validation rows")]})] = VALIDATION_FRACTION,
    seed: Annotated[int, Param(
        description="Seed for the classifier head's initialisation and the "
                    "kernel's dropout draws; same-seed runs repeat on this "
                    "device path.",
        basis={"kind": "claim", "evidence": [
            "tools/run_l2_stascan.py constructs RandomState(1234) for the head",
            "StascanNet(seed=1234) draws the dropout masks from the same seed"]})] = SEED,
    split_seed: Annotated[int, Param(
        description="Seed for the per-class validation split and the per-epoch "
                    "shuffle. It is separate from 'seed' because the L2 "
                    "driver used RandomState(0) for both while the model's "
                    "head and dropout used 1234; the tutorial leaves its own "
                    "split unseeded, so the 57 validation rows are one draw.",
        basis={"kind": "claim", "evidence": [
            ("tools/run_l2_stascan.py: rng = RandomState(0) for the per-class "
             "split and perm_rng = RandomState(0) for the epoch order"),
            "upstream's np.random.shuffle is unseeded (preparation.py:403)"]})] = SPLIT_SEED,
    image_scale: Annotated[float, Param(
        description="Multiplier from the coordinate unit to image pixels; it "
                    "scales the coordinates only, the image is never "
                    "resampled. 1.0 means the coordinates already are image "
                    "pixels. Space Ranger stores full-resolution pixels while "
                    "many sections ship a hires image, so the two frames "
                    "differ by a factor this entry cannot recover; an "
                    "out-of-frame call is refused with the factor that would "
                    "fit this slice when one exists.",
        ge=1e-4, le=100.0, unit="pixels per coordinate unit",
        basis={"kind": "claim", "evidence": [
            ("the product card documents image_scale as the factor that puts "
             "full-resolution Space Ranger coordinates on a hires image"),
            ("tools/run_l2_stascan.py reads the full-resolution positions "
             "file, so its own scale is 1.0")]})] = IMAGE_SCALE,
    weights: Annotated[str | None, Param(
        description="Path to the authors' Keras VGG16 no-top HDF5 file. None "
                    "searches the .statools/cache directory beside the "
                    "checkout, as the L2 driver does. The file is read with "
                    "h5py (pip install statools[keras]); Keras and torch are "
                    "never imported, and torchvision's IMAGENET1K_V1 is a "
                    "different checkpoint, so it is never substituted.")] = None,
) -> Any:
    """Annotate spot cell types from H&E patches with a VGG16 trained on prior labels.

    Use when
        - The user has a prior cell-type labelling for some spots of an
          H&E-stained Visium section and asks for a class for every spot from
          morphology alone.
        - The user wants the model's held-out accuracy on that prior alongside
          the map, so the annotation can be read as a classifier with a
          measured error rate rather than as an oracle.
        - The prior is the tutorial's ``joint`` set (spots where two
          prelabellings agree), built by the caller before this call.
    Not for
        - De-novo domains with no prior labels: use stagate or stamarker; this
          tool is supervised and refuses to run without a prior.
        - A section with no H&E image in the coordinates' pixel frame: this
          tool cannot run at all, and the refusal names the frame correction.
        - Gene-level or expression-based questions: use stavag or stamarker.
          The entry never reads the expression matrix, only the image, the
          coordinates and the prior labels.
        - The tutorial's hex-lattice gap ("imputed") predictions or Module 2
          pseudo-labelling: not ported and not claimed.
    Writes
        - ``data.obs['stascan_label']``: the predicted class name per spot, for
          every spot in the input (read off the prior class set).
        - ``data.obs['stascan_class']``: the 0-based index into ``classes``.
        - ``data.obsm['STASCAN_probabilities']``: the ``(n_spots, n_classes)``
          softmax the label was read from.
        - ``data.uns['STASCAN_summary']``: the same summary the array form
          returns -- the class counts, the train/validation split, the
          epoch trace and the held-out accuracy -- so the object form does not
          lose it.
        The array form returns the same arrays in a :class:`StascanResult`.

    Measured facts, and what is not claimed
        On the Fawkner bowel slide the L2 driver reproduces the tutorial's
        split exactly (288 prior spots, four classes 25/76/7/180, 231 train /
        57 validation) and reaches **val_accuracy 0.8596 = 49/57** at 200
        epochs against the tutorial's **0.8772 = 50/57**. The validation rows
        are prior spots held out from the same prior, not a second annotation
        or a biological replicate, and upstream leaves the split unseeded, so
        the 57 are one draw. This entry does not claim a whole-section
        cell-type accuracy, a per-class recall the tutorial never prints, or
        the hex-gap predictions. At the default 224 the torch comparison is
        undecidable (11 pooling windows at risk); the decidable 32^2 case is
        what ``tools/torch_diff_stascan.py`` passes.

    The tutorial's training crops are augmented with a random affine and a
    horizontal flip; the L2 driver -- whose 0.8596 this entry reports --
    trains on the fixed crops, and this entry follows the driver. The
    classifier head is a fresh He-normal draw, not a Keras initialisation.

    >>> import numpy as np
    >>> gx, gy = np.meshgrid(np.arange(10) * 40.0 + 100,
    ...                      np.arange(10) * 40.0 + 100)
    >>> coords = np.stack([gx.ravel(), gy.ravel()], axis=1)
    >>> image = np.random.RandomState(1).randint(0, 256, (600, 600, 3), np.uint8)
    >>> prior = np.array(["A", "B"] * 50)
    >>> res = stascan({"coords": coords, "prior_labels": prior}, image=image,
    ...               crop_size=20, patch_size=32, n_epochs=1, batch_size=8)
    >>> res.labels.shape, res.probabilities.shape, res.classes.tolist()
    ((100,), (100, 2), ['A', 'B'])
    >>> res.provenance["tool"], res.provenance["seed"]
    ('stascan', 1234)
    """
    t0 = time.perf_counter()

    # Cheap scalar checks before any patch is cut or any device work starts:
    # a bad dimension is cheaper to refuse than to discover after training.
    _check_parameters(crop_size, patch_size, n_epochs, batch_size, lr,
                      validation_fraction, image_scale)

    coords, prior_values, target = _read_input(data, spatial_key, prior_key)
    n = int(coords.shape[0])

    pixels, divisor = _image(image)
    classes, class_index, prior_mask = _priors(prior_values, n)
    n_class = int(classes.size)

    idx, frame_stats = _frame(coords, pixels.shape[:2], int(crop_size),
                              float(image_scale))
    train_idx, val_idx = _split_priors(prior_mask, class_index, n_class,
                                       float(validation_fraction),
                                       int(split_seed))

    patches = _patches(pixels, divisor, idx, int(crop_size), int(patch_size))
    weights_path, weights_source = _weights_path(weights)

    model, history, device, kernels = _train(
        patches, class_index, train_idx, val_idx, n_class, int(n_epochs),
        int(batch_size), float(lr), int(seed), int(split_seed), int(patch_size),
        weights_path)
    probabilities = _predict(model, patches, int(batch_size))
    require_finite(
        probabilities, "the predicted class probabilities",
        retry_with=({"n_epochs": 10} if int(n_epochs) > 10
                    else {"seed": int(seed) + 1}))
    for key in (("loss", "accuracy")
                + (("val_loss", "val_accuracy") if val_idx.size else ())):
        if not np.isfinite(np.asarray(history[key], np.float64)).all():
            raise ToolError(
                "nonfinite_embedding",
                f"the training trace's {key} contains NaN or inf",
                fix="training diverged; re-run with fewer epochs or another "
                    "seed",
                retry_with={"n_epochs": 10} if int(n_epochs) > 10
                else {"seed": int(seed) + 1},
            )

    predicted = probabilities.argmax(axis=1).astype(np.int64)
    labels = classes[predicted]
    val_correct = (int((predicted[val_idx]
                        == class_index[val_idx]).sum())
                   if val_idx.size else None)
    val_accuracy = (val_correct / int(val_idx.size)) if val_idx.size else None

    split_stats = _split_stats(class_index, prior_mask, train_idx, val_idx,
                               classes)
    summary = _summary(
        n, classes, class_index, prior_mask, predicted, probabilities,
        train_idx, val_idx, val_correct, val_accuracy, history, frame_stats,
        n_epochs, batch_size, lr, validation_fraction, device)
    params = _params_record(
        spatial_key, prior_key, crop_size, patch_size, n_epochs, batch_size,
        lr, validation_fraction, seed, split_seed, image_scale,
        weights_source, Path(weights_path).name, frame_stats, split_stats,
        history, kernels)
    provenance = {
        "tool": "stascan",
        "version": __version__,
        "seed": int(seed),
        "params": _record.flat(params),
        "model": {
            "arch": "vgg16", "pretrained": "keras_caffe",
            "preprocess": "raw", "crop_px": 2 * int(crop_size),
            "patch_px": int(patch_size), "head": [HIDDEN, n_class],
            "dropout": DROP,
            "optimizer": {"name": "sgd", "lr": float(lr),
                          "momentum": MOMENTUM},
            "augmentation": "none (the L2 driver's protocol)",
        },
        "weights": {"source": weights_source,
                    "file": Path(weights_path).name},
        "data": {"n_spots": n, "n_prior": int(prior_mask.sum()),
                 "classes": [str(c) for c in classes],
                 "train": int(train_idx.size), "validation": int(val_idx.size)},
        "device": device,
        "upstream_commit": UPSTREAM_COMMIT,
        "frame": frame_stats,
        "runtime_s": round(time.perf_counter() - t0, 3),
    }
    provenance["record"] = _record.build(
        tool="stascan",
        params=params,
        inputs={"image": _record.digest(pixels),
                "coords": _record.digest(coords),
                "prior_labels": _record.digest(prior_values)},
        outputs={"labels": _record.digest(np.asarray(labels)),
                 "class_index": _record.digest(predicted),
                 "probabilities": _record.digest(probabilities)},
        device=device,
        model_inferred=("labels", "class_index", "probabilities"),
        determinism={
            "class": "seed_sensitive",
            "note": "the split and the per-epoch shuffle use "
                    "RandomState(split_seed) and the head and dropout use "
                    "RandomState(seed). The L2 driver measured val_accuracy "
                    "0.8596 = 49/57 at 200 epochs against the tutorial's "
                    "0.8772 = 50/57; upstream leaves the split unseeded, so a "
                    "difference of a validation row or so is the draw, and no "
                    "run-to-run envelope beyond that has been measured",
        },
        upstream_commit=UPSTREAM_COMMIT,
    )

    if target is None:  # the array form
        return StascanResult(
            labels=labels, class_index=predicted, probabilities=probabilities,
            classes=classes, history=history, summary=summary,
            provenance=provenance)
    _write(target, labels, predicted, probabilities, summary, provenance)
    return target


