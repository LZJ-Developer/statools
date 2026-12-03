"""STASCAN as a public entry point: cell types from H&E patches, a prior teaches it.

The authors' Module 1 is one supervised classifier over image patches
(``STASCAN/run_STASCAN.py``, ``Module.UnseenSpot``):

1. crop a ``2 x crop_size`` square at every on-tissue spot's pixel coordinate
   (``preparation.Generator.SpotImage_generator``);
2. resample it to 224 with PIL's NEAREST filter, RGB scaled to [0, 1] and no
   mean subtraction (``model._SpotDataset``);
3. keep the "prior" spots -- the tutorial's ``joint`` strategy keeps a spot
   when Seurat's and Cell2location's dominant labels agree
   (``preparation.py:204-224``);
4. divide every prior class 80/20 (``Shuffler.Dataset_divider``) and fine-tune
   the torchvision VGG16 conv stack carrying the exact Keras no-top kernels on
   the 231 training crops, with SGD(lr=1e-3, momentum=0.9) against
   cross-entropy (``BuildModel.base_model``/``_fit``);
5. predict every spot (``BuildPrediction.prediction``).

The kernels are ``kernels/stascan_net.py``: thirteen VGG16 convolutions, five
max pools, the classifier head, the backward and one SGD step. They are
imported inside the training call, never at module level, so
``import statools.stascan`` loads neither wgpu nor h5py. The conv weights are
read from the authors' ``vgg16_weights_tf_dim_ordering_tf_kernels_notop.h5``
with h5py (no Keras, no torch); the classifier head is initialised here,
because that file carries no head.

The vendored ``model.py`` is already this repository's torch transcription of
the Keras trainer, so "the authors' configuration" below means the recipe that
transcription reproduces; every number quoted here is the port's.

Measured facts (``docs/acceptance.md``, ``tools/run_l2_stascan.py``)
--------------------------------------------------------------------
On the Fawkner bowel slide (demo1: 346 on-tissue spots from
``tissue_positions_list.csv``, ``A6.jpg`` 9781 x 9960) the split is the
tutorial's exactly: 288 prior spots, four classes (25/76/7/180), 231 train / 57
validation. At 200 epochs (273 s) the port's ``val_accuracy`` is **0.8596 =
49/57** against the tutorial's **0.8772 = 50/57** -- one validation spot. The
earlier 0.7193 was the driver's 50-epoch default; 231 crops reach training
accuracy 1.000 by epoch 200 either way, and 50 epochs never predicts the
7-spot Neural class.

The 224^2 forward is where the torch comparison becomes undecidable, and the
instrument says so instead of passing: ``tools/torch_diff_stascan.py`` reports
11 pooling windows at risk (2 argmax differences) and 4 pre-ReLU activations
at risk (2 masks differing), up to 20.4x their bar, printed as a witness. At
32^2 the same authors' function is decidable and all eight counted rows pass,
worst 0.47x its bar (conv kernels 0.15x). The port's own conv backward is
2.6-5.6e-7 against a float64 recombination of its own float32 activations.

What the tutorial does not print, and this entry does not claim
--------------------------------------------------------------
The tutorial prints the training log and ``val_accuracy``; it prints no
per-class recall, no ARI, and no score on the non-prior spots -- there are no
labels for them. The 57 validation rows are prior spots held out from the same
prior the model trains on: a draw of one annotation, not an independent
benchmark and not a biological replicate. Upstream leaves the split unseeded,
so the 57 are one draw. This entry reports the final held-out accuracy, the
loss/accuracy trace, and a probability per prior class for every input spot.
It does not claim a whole-section cell-type accuracy, the tutorial's Module 2
pseudo-labelling, or the hex-lattice gap ("imputed") predictions.

Deviations from the authors' configuration, all recorded
--------------------------------------------------------
* the epoch budget is 200, the L2 driver's measured value, where demo1's
  notebook sets 50 (``demo1.md:20``); at 50 the driver read 0.7193 = 36/57 and
  never predicted the 7-spot Neural class, so the budget is the difference
  between those two numbers, not a cosmetic default;
* no random affine/horizontal-flip augmentation: upstream's ``_SpotDataset``
  augments the training crops, the L2 driver (whose 0.8596 this entry reports)
  did not, and this entry follows the driver -- so 0.8596 is a
  no-augmentation number;
* the classifier head is the L2 driver's He-normal draw from
  ``RandomState(seed)``, not Keras' default initialiser; the head is fresh in
  every reproduction of this model, so this changes which head, not whether
  one is used, and its effect was not measured;
* prior classes are ordered by ``np.unique`` (sorted); upstream enumerates
  them in the prelabelling header's order, so the per-class validation draw
  differs from the driver's even at the same split seed (the 57-row count is
  unchanged because the per-class counts are);
* the prior is an input here: building it from ``Cell2location_prelabelling.txt``
  and ``Seurat_prelabelling.txt`` under the ``joint`` strategy is the caller's
  preparation, as is loading the H&E image. Taking all 346 labelled spots
  instead of the 288 joint priors is a different experiment (70 validation
  rows, not 57);
* ``patch_size`` below 224 runs the same kernels at a reduced resolution for
  cheap checks; it is not the tutorial's resize target;
* the image arrives as an array; opening ``A6.jpg`` and converting it to RGB is
  the caller's step, because PIL is not a dependency of this package.

Two input forms, one result, as in every other entry point: an AnnData-like
object (``obs``/``obsm``/``layers``, duck-typed) is written in place; a dict of
arrays returns a :class:`StascanResult`. There is no ``n_domains``: this tool
does not cluster, so no domain count or ARI is part of its contract.
"""
from __future__ import annotations

import inspect
import time
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Annotated, Any

import numpy as np

from statools import _runrecord as _record
from statools import _state
from statools._registry import tool
from statools._schema import Param
from statools.errors import ToolError

# The tutorial's Module 1 recipe: demo1.md:36 `crop_size = 40` (a pixel
# radius), the `_SpotDataset` resize to 224, `BuildModel.base_model`'s
# SGD(lr=1e-3, momentum=0.9) at batch 32, `Dataset_divider`'s per-class 20%
# test split, and the tutorial's seed 1234. The L2 driver (the only measured
# protocol) uses 200 epochs and RandomState(0) for the split and the per-epoch
# shuffle.
CROP = 40
PATCH_SIZE = 224
PATCH_SIZES = (32, 64, 96, 128, 160, 192, 224)
N_EPOCHS = 200
BATCH = 32
LR = 1e-3
MOMENTUM = 0.9
VALIDATION_FRACTION = 0.2
SEED = 1234
SPLIT_SEED = 0
IMAGE_SCALE = 1.0

# STASCANNet's classifier: Linear(512*7*7, 256) -> ReLU -> Dropout(0.5) ->
# Linear(256, n_class). The conv stack's shapes live in the kernel.
HIDDEN = 256
DROP = 0.5

# The tutorial's own bar, and the two counts its 0.8772 implies (50/57).
TUTORIAL_ACC = 0.8772
TUTORIAL_CORRECT = 50
TUTORIAL_VAL = 57

# The commit the vendored, patched source is pinned to (upstream/MANIFEST.json).
UPSTREAM_COMMIT = "c74f6997d3eb343e2ca6e717d65e0fda2518650a"

# The Keras no-top checkpoint `keras_conv_weights` reads, and the filename the
# L2 driver's `default_weights` searches for.
WEIGHTS_FILE = "vgg16_weights_tf_dim_ordering_tf_kernels_notop.h5"

# A prior label that names no class: the same set `stamarker._truth_mask`
# treats as blank, so a missing label cannot become the class "nan".
BLANK = ("", "nan", "NaN", "None", "NA")


@dataclass
class StascanResult:
    """What the array form returns: a class per spot and the model's evidence.

    ``labels`` is the predicted class name for every input spot,
    ``class_index`` its 0-based position in ``classes``, and ``probabilities``
    the ``(n_spots, n_classes)`` softmax the labels were read from. All three
    are model-inferred. ``history`` is the per-epoch loss/accuracy trace,
    including the held-out ``val_accuracy`` the tutorial reports.
    """

    labels: np.ndarray
    class_index: np.ndarray
    probabilities: np.ndarray
    classes: np.ndarray
    history: dict
    summary: dict
    provenance: dict


def _package_version() -> str:
    try:
        return version("statools")
    except PackageNotFoundError:  # a checkout that was never installed
        return "0+unknown"


def _rule(name, value) -> str:
    """Whether ``value`` is the signature's default, carried through unchanged."""
    dflt = inspect.signature(stascan).parameters[name].default
    return "tool default (unchanged)" if value == dflt else "caller"


def _crop_rule(crop_size) -> str:
    dflt = inspect.signature(stascan).parameters["crop_size"].default
    return ("the tutorial's crop_size=40 (demo1.md:36)"
            if crop_size == dflt else "caller")


def _patch_rule(patch_size) -> str:
    dflt = inspect.signature(stascan).parameters["patch_size"].default
    return ("the tutorial's PIL NEAREST resize to 224" if patch_size == dflt
            else "caller (a reduced kernel shape, not the tutorial's)")


def _epochs_rule(n_epochs) -> str:
    dflt = inspect.signature(stascan).parameters["n_epochs"].default
    return ("the L2 driver's measured budget (200); the row's 0.8596 is at 200"
            if n_epochs == dflt else "caller")


def _batch_rule(batch_size) -> str:
    dflt = inspect.signature(stascan).parameters["batch_size"].default
    return ("the L2 driver's batch (32; upstream's DataLoader batch_size)"
            if batch_size == dflt else "caller")


def _lr_rule(lr) -> str:
    dflt = inspect.signature(stascan).parameters["lr"].default
    return ("the L2 driver's SGD lr=1e-3 (BuildModel.base_model)"
            if lr == dflt else "caller")


def _validation_rule(fraction) -> str:
    dflt = inspect.signature(stascan).parameters[
        "validation_fraction"].default
    return ("the tutorial's per-class 20% test split "
            "(preparation.Shuffler.Dataset_divider)"
            if fraction == dflt else "caller")


def _seed_rule(seed) -> str:
    dflt = inspect.signature(stascan).parameters["seed"].default
    return ("the authors' tutorial seed (1234)" if seed == dflt else "caller")


def _split_rule(split_seed) -> str:
    dflt = inspect.signature(stascan).parameters["split_seed"].default
    return ("the L2 driver's split and shuffle RandomState(0)"
            if split_seed == dflt else "caller")


def _scale_rule(image_scale) -> str:
    dflt = inspect.signature(stascan).parameters["image_scale"].default
    return ("the coordinates are already in image pixels (1.0)"
            if image_scale == dflt else "caller")


def _prior_rule(prior_key) -> str:
    if prior_key is None:
        return "dict form: prior_labels (there is no obs column)"
    dflt = inspect.signature(stascan).parameters["prior_key"].default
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
        "spatial_key": _record.param(spatial_key,
                                     _rule("spatial_key", spatial_key)),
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
            "the authors' STASCANNet, carried by kernels/stascan_net.py"),
    }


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
        - ``data.uns['statools']``: the provenance and the run record.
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
    _require_finite(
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
    provenance = {
        "tool": "stascan",
        "version": _package_version(),
        "seed": int(seed),
        "params": {
            "spatial_key": spatial_key,
            "prior_key": prior_key,
            "crop_size": int(crop_size),
            "patch_size": int(patch_size),
            "n_epochs": int(n_epochs),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "validation_fraction": float(validation_fraction),
            "seed": int(seed),
            "split_seed": int(split_seed),
            "image_scale": float(image_scale),
        },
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
        params=_params_record(
            spatial_key, prior_key, crop_size, patch_size, n_epochs, batch_size,
            lr, validation_fraction, seed, split_seed, image_scale,
            weights_source, Path(weights_path).name, frame_stats, split_stats,
            history, kernels),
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


# ---------------------------------------------------------------- parameters
def _check_parameters(crop_size, patch_size, n_epochs, batch_size, lr,
                      validation_fraction, image_scale):
    """Refuse a scalar outside the declared window before any device work.

    The schema prints these windows; this makes them true at call time too.
    There is no dedicated parameter code in ``errors.py``, so a shape failure
    uses ``invalid_data_type`` (the package's generic input refusal) and a
    coordinate scale uses ``coordinate_frame_mismatch``; both carry the
    admissible value in ``retry_with``.
    """
    def bad(name, value, retry, why):
        raise ToolError(
            "invalid_data_type", f"{name}={value!r}; {why}",
            fix=f"pass {name}={retry!r}, the protocol's value",
            retry_with={name: retry},
        )

    if not (4 <= int(crop_size) <= 200):
        bad("crop_size", crop_size, CROP, "the pixel radius is outside [4, 200]")
    if int(patch_size) not in PATCH_SIZES:
        bad("patch_size", patch_size, PATCH_SIZE,
            f"the side must be one of {list(PATCH_SIZES)}; five 2x2 pools "
            "need a side divisible by 32")
    if not (1 <= int(n_epochs) <= 500):
        bad("n_epochs", n_epochs, N_EPOCHS, "the budget is outside [1, 500]")
    if not (1 <= int(batch_size) <= 256):
        bad("batch_size", batch_size, BATCH, "the batch size is outside [1, 256]")
    if not np.isfinite(lr) or not (1e-5 <= float(lr) <= 1e-1):
        bad("lr", lr, LR, "the learning rate is outside [1e-5, 1e-1]")
    if not (0.05 <= float(validation_fraction) <= 0.5):
        bad("validation_fraction", validation_fraction, VALIDATION_FRACTION,
            "the held-out share is outside [0.05, 0.5]")
    if not np.isfinite(image_scale) or float(image_scale) <= 0:
        raise ToolError(
            "coordinate_frame_mismatch",
            f"image_scale={image_scale!r}; the coordinate frame needs a "
            "finite, positive multiplier",
            fix="pass image_scale=1.0 when the coordinates already are image "
                "pixels",
            retry_with={"image_scale": IMAGE_SCALE},
        )


# ---------------------------------------------------------------- input
def _read_input(data, spatial_key, prior_key):
    """``(coords, prior_labels, object_or_None)`` for either input form.

    Duck typing rather than an anndata import, as in stagate. The expression
    matrix is never read: STASCAN's model sees pixels, coordinates and prior
    labels, and reading ``X`` would make the entry depend on a matrix it does
    not use.
    """
    if all(hasattr(data, a) for a in ("obs", "obsm", "layers")):
        if spatial_key not in data.obsm:
            available = sorted(k for k in data.obsm
                               if np.asarray(data.obsm[k]).ndim == 2)
            raise ToolError(
                "missing_spatial",
                f"obsm has no {spatial_key!r} entry; found {available or 'none'}",
                fix="store the spot positions in obsm['spatial'], or pass "
                    "spatial_key with the key that holds them",
                retry_with={"spatial_key": available[0]} if available else None,
            )
        coords = np.asarray(data.obsm[spatial_key])
        if prior_key is None:
            raise ToolError(
                "missing_prior",
                "the object form needs the obs column holding the prior "
                f"labels; obs has {sorted(data.obs)}",
                fix="pass prior_key='<obs column>'; the dict form uses "
                    "'prior_labels' instead",
            )
        if prior_key not in data.obs:
            raise ToolError(
                "missing_prior",
                f"obs has no {prior_key!r}; it has {sorted(data.obs)}",
                fix="pass prior_key= with the column holding the prior labels",
            )
        prior = np.asarray(getattr(data.obs[prior_key], "values",
                                   data.obs[prior_key]))
        target = data
    else:
        if not isinstance(data, dict):
            raise ToolError(
                "invalid_data_type",
                f"expected an AnnData-like object or a dict, got "
                f"{type(data).__name__}",
                fix="pass {'coords': positions, 'prior_labels': labels}, or "
                    "an object with obs/obsm/layers",
            )
        coords = data.get("coords", data.get(spatial_key))
        if coords is None:
            raise ToolError(
                "missing_spatial",
                "the array form needs data['coords'] (n x 2 image pixel "
                "positions)",
                fix="pass the spot positions under 'coords', in the image's "
                    "pixel frame (x = column, y = row)",
            )
        prior = data.get("prior_labels")
        if prior is None and prior_key is not None:
            prior = data.get(prior_key)
        if prior is None:
            raise ToolError(
                "missing_prior",
                "the array form needs data['prior_labels'] (one label per "
                "spot, blank where the spot is not a prior)",
                fix="pass the prior under 'prior_labels'; STASCAN is "
                    "supervised and has no de-novo path",
            )
        target = None

    coords = np.asarray(coords, np.float64)
    if coords.ndim == 3:
        raise ToolError(
            "invalid_data_type",
            f"coordinates have shape {coords.shape}; this entry's patches are "
            "cut from one 2-D image, so a 3-D (z, y, x) frame cannot be used",
            fix="pass (x, y) pixel positions in the image's 2-D frame; a 3-D "
                "stack is a different card",
        )
    if coords.ndim != 2 or coords.shape[0] < 1 or coords.shape[1] < 2:
        raise ToolError(
            "missing_spatial",
            f"coordinates have shape {coords.shape}; expected (n_spots, 2)",
            fix="pass one x/y row per spot, in the image's pixel frame",
        )
    if coords.shape[1] > 2:
        raise ToolError(
            "invalid_data_type",
            f"coordinates have {coords.shape[1]} columns (a 3-D frame); a "
            "patch is cut at exactly two (x, y)",
            fix="pass a two-column coordinate array",
        )
    if not np.isfinite(coords[:, :2]).all():
        raise ToolError(
            "missing_spatial", "coordinates contain NaN or inf",
            fix="drop or impute the missing coordinates before calling",
        )
    n = int(coords.shape[0])
    if n < 100:
        raise ToolError(
            "too_few_spots",
            f"{n} spots; the tool's precondition is 100",
            fix="pass a section with at least 100 spots (a pilot budget is "
                "n_epochs=1, not fewer spots)",
        )
    prior = np.asarray(prior)
    if prior.ndim != 1 or prior.shape[0] != n:
        raise ToolError(
            "invalid_data_type",
            f"prior labels have shape {prior.shape} for {n} spots; expected "
            "(n_spots,)",
            fix="pass one label per spot, blank where the spot is not a prior",
        )
    return coords[:, :2], prior.astype(str), target


def _image(image):
    """``(pixels, divisor)``: the H&E array and the factor to reach [0, 1].

    A uint8 image stays uint8 -- only each patch is scaled, so a 1 GB float32
    copy of the full slide is never made. A float image must already be in
    [0, 1]; a 16-bit or negative image is refused rather than silently
    rescaled by the wrong divisor.
    """
    a = np.asarray(image)
    if a.ndim != 3 or a.shape[2] != 3:
        raise ToolError(
            "invalid_data_type",
            f"image has shape {a.shape}; expected (height, width, 3)",
            fix="pass an RGB H&E image; a grayscale (H, W) array has no "
                "colour channels, so convert it to RGB before calling",
        )
    if a.size == 0:
        raise ToolError(
            "invalid_data_type", "image is empty",
            fix="pass the H&E pixels the coordinates index",
        )
    if a.dtype == np.uint8:
        return a, 255.0
    if a.dtype.kind in "iu":
        raise ToolError(
            "invalid_data_type",
            f"image dtype {a.dtype} is not uint8",
            fix="convert the image to uint8 RGB (0..255) or to float in "
                "[0, 1]; another integer width would be divided by the wrong "
                "255",
        )
    if a.dtype.kind in "fc":
        if not np.isfinite(a).all():
            raise ToolError(
                "invalid_data_type", "image contains NaN or inf",
                fix="drop or impute non-finite pixels before calling",
            )
        if float(a.min()) < 0.0 or float(a.max()) > 1.0:
            raise ToolError(
                "invalid_data_type",
                f"float image spans [{float(a.min()):g}, {float(a.max()):g}], "
                "outside [0, 1]",
                fix="scale the image to [0, 1], or pass it as uint8 0..255",
            )
        return np.asarray(a, np.float32), 1.0
    raise ToolError(
        "invalid_data_type",
        f"image dtype {a.dtype} cannot be read as H&E pixels",
        fix="pass uint8 RGB (0..255) or float in [0, 1]",
    )


def _priors(values, n):
    """``(classes, class_index, prior_mask)`` from one label per spot.

    A blank label is not a class: the same set ``stamarker._truth_mask``
    removes. ``class_index`` is -1 on a non-prior spot, so the caller can
    address both arrays by row. Sorting the classes makes the map independent
    of the input's row order and is recorded as a deviation from the
    prelabelling header's order.
    """
    v = np.asarray(values).astype(str)
    mask = ~np.isin(v, BLANK)
    labels = v[mask]
    classes = np.unique(labels)
    if labels.size < 2 or classes.size < 2:
        raise ToolError(
            "missing_prior",
            f"{int(labels.size)} prior spot(s) over {int(classes.size)} "
            "class(es); a supervised classifier needs at least two spots in "
            "two classes",
            fix="supply prior labels for at least two spots in two classes; "
                "the tutorial's joint strategy keeps 288 spots over four "
                "classes",
        )
    index = np.full(int(n), -1, np.int64)
    index[mask] = np.searchsorted(classes, labels)
    return classes, index, mask


# ---------------------------------------------------------------- frame
def _frame(coords, image_hw, crop, image_scale):
    """``(pixel_indices, stats)``: scaled, rounded, and proven inside the image.

    The check is the patch's, not the coordinate's: a spot 10 pixels from the
    edge cannot yield a full ``2 x crop`` window. When a different scale or a
    smaller radius would fit *this* slice, the refusal carries that measured
    value; it is not copied from a constant, and the retry is verified by the
    same bounds check before it is offered.
    """
    h, w = int(image_hw[0]), int(image_hw[1])
    if not np.isfinite(image_scale) or float(image_scale) <= 0:
        raise ToolError(
            "coordinate_frame_mismatch",
            f"image_scale={image_scale!r}; the coordinate frame needs a "
            "finite, positive multiplier",
            fix="pass image_scale=1.0 when the coordinates already are image "
                "pixels",
            retry_with={"image_scale": IMAGE_SCALE},
        )
    if crop < 1:
        raise ToolError(
            "invalid_data_type", f"crop_size={crop}; a patch needs a radius >= 1",
            fix="pass crop_size=40, the tutorial's pixel radius",
            retry_with={"crop_size": CROP},
        )
    if 2 * crop > h or 2 * crop > w:
        retry = max(1, min(h, w) // 2)
        raise ToolError(
            "coordinate_frame_mismatch",
            f"a {2 * crop}-pixel patch cannot be cut from a {w}x{h} image",
            fix="pass a smaller crop_size, or an image at the coordinates' "
                "resolution",
            retry_with={"crop_size": retry},
        )
    scaled = np.asarray(coords, np.float64) * float(image_scale)
    idx = np.rint(scaled).astype(np.int64)
    lo = idx.min(axis=0)
    hi = idx.max(axis=0)
    if lo[0] < crop or lo[1] < crop:
        retry_crop = int(np.floor(float(lo.min())))
        # A smaller radius must still fit the far edge; otherwise the slice
        # needs a scale change too and no single retry lands.
        fits_far = (retry_crop >= 1 and bool(
            (hi <= np.asarray([w - retry_crop, h - retry_crop])).all()))
        raise ToolError(
            "coordinate_frame_mismatch",
            f"the smallest scaled coordinate is ({int(lo[0])}, {int(lo[1])}) "
            f"and a {crop}-pixel radius would read outside the image",
            fix="pass coordinates in the image's pixel frame, or a smaller "
                "crop_size; a spot at the border has no full patch",
            retry_with={"crop_size": retry_crop} if fits_far else None,
        )
    if hi[0] > w - crop or hi[1] > h - crop:
        retry = _landed_scale(coords, (h, w), crop, float(image_scale))
        raise ToolError(
            "coordinate_frame_mismatch",
            f"the largest scaled coordinate is ({int(hi[0])}, {int(hi[1])}) "
            f"and a {crop}-pixel radius would read past the {w}x{h} image",
            fix="pass image_scale=image_width/fullres_width when the "
                "coordinates are full-resolution and the image is hires; the "
                "value in retry_with fits this slice when one exists",
            retry_with={"image_scale": retry} if retry is not None else None,
        )
    stats = {
        "image_scale": float(image_scale),
        "crop_size": int(crop),
        "patch_px": 2 * int(crop),
        "x_range": [int(lo[0]), int(hi[0])],
        "y_range": [int(lo[1]), int(hi[1])],
        "image_wh": [int(w), int(h)],
        "rounding_max": round(float(np.max(np.abs(scaled - idx))), 6),
    }
    return idx, stats


def _landed_scale(coords, image_hw, crop, current):
    """A scale whose rounded coordinates fit ``crop`` inside the image, or None.

    Scaling down moves the lower bound toward the border as well as the upper
    bound inward, so the admissible interval is
    ``[crop/lo, (size-crop)/hi]`` per axis; the largest admissible value is
    tried and then re-checked against the rounded coordinates, because a retry
    that fails the same check is worse than none.
    """
    h, w = int(image_hw[0]), int(image_hw[1])
    coords = np.asarray(coords, np.float64)
    lo = coords.min(axis=0)
    hi = coords.max(axis=0)
    upper = [w - crop, h - crop]
    candidates = []
    for axis in range(2):
        if hi[axis] > 0:
            candidates.append(upper[axis] / hi[axis])
    if not candidates:
        return None
    scale = float(min(candidates))
    if scale <= 0.0 or scale >= current:
        return None
    for axis in range(2):
        if lo[axis] > 0 and lo[axis] * scale < crop:
            return None
    idx = np.rint(coords * scale).astype(np.int64)
    if (idx.min(axis=0) < crop).any() or (idx.max(axis=0) > np.asarray(
            [w - crop, h - crop])).any():
        return None
    return round(scale, 6)


def _resize_nearest(patch, size):
    """PIL's NEAREST mapping: output ``i`` reads input ``floor((i+.5)*in/out)``."""
    h, w = patch.shape[:2]
    ys = np.floor((np.arange(size) + 0.5) * h / size).astype(np.intp)
    xs = np.floor((np.arange(size) + 0.5) * w / size).astype(np.intp)
    return patch[ys][:, xs]


def _patches(image, divisor, idx, crop, size):
    """``(n, size, size, 3)`` float32 in [0, 1], one resized patch per spot."""
    out = np.empty((idx.shape[0], int(size), int(size), 3), np.float32)
    scale = np.float32(1.0 / float(divisor))
    for i in range(idx.shape[0]):
        x, y = int(idx[i, 0]), int(idx[i, 1])
        patch = image[y - crop:y + crop, x - crop:x + crop]
        out[i] = _resize_nearest(
            patch.astype(np.float32, copy=False) * scale, int(size))
    return out


# ---------------------------------------------------------------- split
def _split_priors(prior_mask, class_index, n_class, fraction, seed):
    """``(train, val)``: ``int(n * fraction)`` per class, as the tutorial does.

    One ``RandomState(seed)`` walks the classes in order, exactly as
    ``Shuffler.Dataset_divider`` walks its class folders; a class with fewer
    than five prior spots can therefore contribute no validation row.
    """
    rng = np.random.RandomState(int(seed))
    train, val = [], []
    for c in range(int(n_class)):
        idx_c = np.flatnonzero(prior_mask & (class_index == c))
        perm = rng.permutation(idx_c)
        n_test = int(idx_c.size * float(fraction))
        val.extend(perm[:n_test].tolist())
        train.extend(perm[n_test:].tolist())
    return np.asarray(train, np.int64), np.asarray(val, np.int64)


def _split_stats(class_index, prior_mask, train_idx, val_idx, classes):
    """Per-class prior/train/validation counts, for the record's evidence."""
    out = {}
    for c, name in enumerate(classes):
        out[str(name)] = {
            "prior": int(((class_index == c) & prior_mask).sum()),
            "train": int((class_index[train_idx] == c).sum()),
            "validation": int((class_index[val_idx] == c).sum()),
        }
    return out


# ---------------------------------------------------------------- weights
def _default_weights():
    """The first ``.statools/cache`` Keras checkpoint beside this checkout."""
    for up in Path(__file__).resolve().parents:
        cand = up / ".statools" / "cache" / WEIGHTS_FILE
        if cand.is_file():
            return str(cand)
    return None


def _weights_path(weights):
    """``(path, source)``: the checkpoint the model reads, and how it was found."""
    if weights:
        path = Path(str(weights)).expanduser()
        if not path.is_file():
            raise ToolError(
                "missing_vgg16_weights",
                f"weights={weights!r} is not a file",
                fix="pass the authors' Keras VGG16 no-top HDF5 file, or leave "
                    "weights=None to search .statools/cache; install h5py "
                    "with pip install statools[keras]",
            )
        return str(path), "param"
    found = _default_weights()
    if found is None:
        raise ToolError(
            "missing_vgg16_weights",
            "no Keras VGG16 no-top checkpoint found in any .statools/cache "
            "beside the checkout",
            fix="pass weights=<path to "
                f"{WEIGHTS_FILE}>, or put that file in .statools/cache; "
                "install h5py with pip install statools[keras]. The port "
                "never substitutes torchvision's IMAGENET1K_V1",
        )
    return found, "cache"


def _load_weights(model, path, seed):
    """The conv kernels from the authors' HDF5 plus a fresh classifier head."""
    from statools.kernels.stascan_net import keras_conv_weights

    try:
        weights = keras_conv_weights(str(path))
    except ImportError as exc:
        # ADR 0004 decision 6: the h5py import is wrapped so a missing extra
        # is a ToolError, not a bare ImportError.
        raise ToolError(
            "missing_vgg16_weights",
            "reading the Keras VGG16 checkpoint needs h5py, which is not "
            "installed",
            fix="pip install statools[keras]",
        ) from exc
    except (OSError, KeyError, ValueError) as exc:
        raise ToolError(
            "missing_vgg16_weights",
            f"{Path(path).name} could not be read as the Keras VGG16 no-top "
            f"file: {type(exc).__name__}: {exc}",
            fix="check that the file is the authors' "
                f"{WEIGHTS_FILE} (13 conv kernels), not a torchvision "
                "checkpoint",
        ) from exc
    # The Keras file carries the conv stack only; the head is freshly drawn,
    # as the L2 driver does, with the fan-in this patch side produces.
    rng = np.random.RandomState(int(seed))
    fan_in = int(model.F)
    weights["classifier.1.weight"] = rng.normal(
        0.0, np.sqrt(2.0 / fan_in), (HIDDEN, fan_in)).astype(np.float32)
    weights["classifier.1.bias"] = np.zeros(HIDDEN, np.float32)
    weights["classifier.4.weight"] = rng.normal(
        0.0, np.sqrt(2.0 / HIDDEN),
        (model.n_class, HIDDEN)).astype(np.float32)
    weights["classifier.4.bias"] = np.zeros(model.n_class, np.float32)
    model.load_state_dict(weights)
    return sum(1 for key in weights
               if key.startswith("features.") and key.endswith(".weight"))


def _device_name(dev) -> str:
    """The adapter's own name, recorded so a timing can be traced to a card."""
    info = getattr(dev.adapter, "info", {})
    return str(info.get("device")) if hasattr(info, "get") else str(info)


# ---------------------------------------------------------------- model
def _train(patches, class_index, train_idx, val_idx, n_class, n_epochs, batch_size,
           lr, seed, split_seed, patch_size, weights_path):
    """``(model, history, device)``: fine-tune on the shuffled prior crops.

    The validation batches are fixed for the run, as upstream's test loader is;
    the training order is a fresh ``permutation`` per epoch, which is what
    upstream's ``shuffle=True`` does. ``fit`` is called one epoch at a time so
    the history is the epoch's own means and the order can change between
    them; handing ``fit`` one fixed list would repeat the tail batch_size under SGD
    momentum (the failure the driver's docstring records).
    """
    from statools.kernels.stascan_net import StascanNet

    model = StascanNet(int(n_class), batch=int(batch_size), size=int(patch_size),
                       seed=int(seed), lr=float(lr))
    kernels = _load_weights(model, weights_path, int(seed))

    val_batches = [
        (patches[val_idx[s:s + int(batch_size)]],
         class_index[val_idx[s:s + int(batch_size)]])
        for s in range(0, int(val_idx.size), int(batch_size))
    ]
    rng = np.random.RandomState(int(split_seed))
    history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
    for _ in range(int(n_epochs)):
        order = rng.permutation(train_idx)
        batches = [
            (patches[order[s:s + int(batch_size)]],
             class_index[order[s:s + int(batch_size)]])
            for s in range(0, int(order.size), int(batch_size))
        ]
        one = model.fit(batches, epochs=1,
                        val=val_batches if val_batches else None)
        for key, values in history.items():
            values.extend(one[key])
    return model, history, _device_name(model.dev), kernels


def _predict(model, patches, batch_size):
    """Softmax class probabilities for every spot, in eval mode."""
    probs = np.empty((patches.shape[0], model.n_class), np.float32)
    for s in range(0, patches.shape[0], int(batch_size)):
        probs[s:s + int(batch_size)] = model.predict(
            patches[s:s + int(batch_size)])
    return probs


def _require_finite(array, what, *, fix="training diverged; re-run with fewer "
                                        "epochs or another seed",
                   retry_with=None):
    """A diverged model is a refusal, not a map of silently wrong labels."""
    if not np.isfinite(array).all():
        raise ToolError(
            "nonfinite_embedding", f"{what} contains NaN or inf",
            fix=fix, retry_with=retry_with,
        )


# ---------------------------------------------------------------- readouts
def _summary(n, classes, class_index, prior_mask, predicted, probabilities,
             train_idx, val_idx, val_correct, val_accuracy, history,
             frame_stats, n_epochs, batch_size, lr, validation_fraction, device):
    """What the run measured, what the model inferred, and which is which."""
    class_counts = {str(name): int(((class_index == c) & prior_mask).sum())
                    for c, name in enumerate(classes)}
    predicted_counts = {str(name): int((predicted == c).sum())
                        for c, name in enumerate(classes)}
    return {
        "n_spots": int(n),
        "n_prior": int(prior_mask.sum()),
        "classes": [str(c) for c in classes],
        "class_counts": class_counts,
        "training": {
            "epochs": int(n_epochs),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "momentum": MOMENTUM,
            "loss_first": _num(history["loss"][0]),
            "loss_last": _num(history["loss"][-1]),
            "accuracy_first": _num(history["accuracy"][0]),
            "accuracy_last": _num(history["accuracy"][-1]),
            "val_loss_last": _num(history["val_loss"][-1]),
            "val_accuracy_last": _num(history["val_accuracy"][-1]),
        },
        "history": {key: [_num(v) for v in values]
                    for key, values in history.items()},
        "split": {
            "fraction": float(validation_fraction),
            "train": int(train_idx.size),
            "validation": int(val_idx.size),
        },
        "validation": {
            "n": int(val_idx.size),
            "correct": None if val_correct is None else int(val_correct),
            "accuracy": _num(val_accuracy),
            "tutorial": {"accuracy": TUTORIAL_ACC,
                         "correct": TUTORIAL_CORRECT,
                         "n": TUTORIAL_VAL},
            "note": "held-out prior spots from the same prior the model "
                    "trained on; one draw of one annotation, not an "
                    "independent benchmark",
        },
        "prediction": {
            "classes": predicted_counts,
            "mean_confidence": _num(probabilities.max(axis=1).mean()),
        },
        "frame": frame_stats,
        "evidence": {
            "image": "measured H&E pixels at the input's own resolution; the "
                     "model's input, not expression",
            "coords": "measured spot positions, scaled to image pixels",
            "prior_labels": "measured prior labels; a non-prior spot's label "
                            "is never shown to the model",
            "split": "measured per-class split of the prior; reproducible "
                     "from prior_labels, split_seed and the sorted class order",
            "labels": "model-inferred (VGG16 classifier over H&E patches)",
            "class_index": "model-inferred (argmax of the probabilities)",
            "probabilities": "model-inferred (softmax over the prior's "
                             "classes)",
            "validation_accuracy": "measured on held-out prior spots; the "
                                   "predictions behind it are model-inferred "
                                   "and the split is one draw",
        },
        "device": device,
    }


# ---------------------------------------------------------------- write
def _write(adata, labels, class_index, probabilities, summary, provenance):
    """Write the class map, the probabilities, the summary and the record."""
    adata.obs["stascan_label"] = np.asarray(labels)
    adata.obs["stascan_class"] = np.asarray(class_index, np.int64)
    adata.obsm["STASCAN_probabilities"] = np.asarray(probabilities, np.float32)
    adata.uns["STASCAN_summary"] = summary
    _state.publish(adata, "stascan", provenance,
                   obsm=("STASCAN_probabilities",),
                   obs=("stascan_label", "stascan_class"),
                   uns=("STASCAN_summary",))
