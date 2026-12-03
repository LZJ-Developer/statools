"""The host side of the stascan entry point; no device, no data files.

The VGG16 kernels are held against their float64 reference by
``tests/check_stascan.py`` and ``tools/torch_diff_stascan.py``. What this file
checks is the host arithmetic that decides what they ever see: the image and
prior contracts, the per-class split, the crop and its nearest-neighbour
resample, the pixel-frame check with its measured retry, and the record's
default/caller labels. The tier never constructs a ``Device``; the kernels are
imported inside the training function, never here.
"""
import numpy as np

from statools.errors import ToolError
from statools.stascan import (
    _check_parameters,
    _frame,
    _image,
    _landed_scale,
    _params_record,
    _patches,
    _prior_rule,
    _priors,
    _read_input,
    _resize_nearest,
    _split_priors,
    _split_stats,
)


class _Object:
    """Only the four attributes the object form names; no anndata import."""

    def __init__(self, coords, obs=None, spatial_key="spatial", n=100):
        self.X = np.zeros((int(n), 1), np.float32)
        self.obs = {} if obs is None else obs
        self.obsm = {spatial_key: coords}
        self.layers = {}
        self.uns = {}
        self.n_vars = 1


def _coords(n=100, spacing=30.0, start=80.0):
    side = int(np.ceil(np.sqrt(n)))
    gx, gy = np.meshgrid(np.arange(side) * spacing + start,
                         np.arange(side) * spacing + start)
    return np.stack([gx.ravel(), gy.ravel()], axis=1)[:n]


def _labels(n=100):
    return np.array(["A", "B"] * (n // 2) + ["A"] * (n % 2))


# ------------------------------------------------------------------- image
def test_image_keeps_uint8_and_float_and_patches_reach_zero_to_one():
    img = np.full((60, 60, 3), 255, np.uint8)
    pixels, divisor = _image(img)
    assert pixels is img and divisor == 255.0
    idx = np.array([[30, 30]], np.int64)
    patch = _patches(pixels, divisor, idx, 10, 20)
    assert patch.shape == (1, 20, 20, 3) and patch.dtype == np.float32
    assert float(patch.min()) == float(patch.max()) == 1.0

    half = np.full((60, 60, 3), 0.5, np.float32)
    pixels, divisor = _image(half)
    assert divisor == 1.0
    patch = _patches(pixels, divisor, idx, 10, 20)
    assert np.allclose(patch, 0.5)


def test_image_refuses_grayscale_four_channels_and_unusable_ranges():
    for bad, needle in (
            (np.zeros((10, 10), np.uint8), "grayscale"),
            (np.zeros((10, 10, 4), np.uint8), "expected"),
            (np.zeros((10, 10, 3), np.uint16), "uint8"),
            (np.full((10, 10, 3), 2.0, np.float32), "outside [0, 1]"),
            (np.full((10, 10, 3), -0.1, np.float32), "outside [0, 1]"),
    ):
        try:
            _image(bad)
        except ToolError as exc:
            assert exc.code == "invalid_data_type" and needle in (
                exc.message + exc.fix), (exc.code, exc.message, exc.fix)
        else:
            raise AssertionError(f"image {bad.shape}/{bad.dtype} was accepted")

    nan = np.full((10, 10, 3), 0.5, np.float32)
    nan[0, 0, 0] = np.nan
    try:
        _image(nan)
    except ToolError as exc:
        assert exc.code == "invalid_data_type" and "NaN" in exc.message
    else:
        raise AssertionError("a NaN pixel was accepted")


# ------------------------------------------------------------------- input
def test_dict_form_returns_coords_and_prior_with_no_object():
    coords = _coords(120)
    labels = _labels(120)
    got = _read_input(
        {"coords": coords, "prior_labels": labels}, "spatial", None)
    co, prior, target = got
    assert target is None and co.shape == (120, 2) and co.dtype == np.float64
    assert prior.dtype.kind == "U" and prior.shape == (120,)
    # A dict may name the prior through prior_key instead of 'prior_labels'.
    _co2, prior2, _ = _read_input({"coords": coords, "layer": labels},
                                  "spatial", "layer")
    assert np.array_equal(prior2, prior)
    # The dict's spatial_key fallback is the coordinates key.
    co3, _, _ = _read_input({"spatial": coords, "prior_labels": labels},
                            "spatial", None)
    assert np.array_equal(co3, co)


def test_object_form_reads_obs_and_returns_the_object():
    coords = _coords()
    obj = _Object(coords, obs={"layer": _labels()})
    co, prior, target = _read_input(obj, "spatial", "layer")
    assert target is obj and co.shape == (100, 2)
    assert prior[:4].tolist() == ["A", "B", "A", "B"]


def test_a_missing_spatial_key_names_the_keys_that_exist():
    obj = _Object(_coords(), obs={"layer": _labels()}, spatial_key="other")
    try:
        _read_input(obj, "spatial", "layer")
    except ToolError as exc:
        assert exc.code == "missing_spatial"
        assert exc.retry_with == {"spatial_key": "other"}
    else:
        raise AssertionError("a missing obsm key was accepted")

    try:
        _read_input({"prior_labels": _labels()}, "spatial", None)
    except ToolError as exc:
        assert exc.code == "missing_spatial" and "coords" in exc.fix
    else:
        raise AssertionError("a dict without coordinates was accepted")


def test_a_missing_prior_is_its_own_refusal():
    obj = _Object(_coords(), obs={"layer": _labels()})
    try:
        _read_input(obj, "spatial", None)
    except ToolError as exc:
        assert exc.code == "missing_prior" and "prior_key" in exc.fix
    else:
        raise AssertionError("an object without prior_key was accepted")

    try:
        _read_input(obj, "spatial", "absent")
    except ToolError as exc:
        assert exc.code == "missing_prior" and "absent" in exc.message
    else:
        raise AssertionError("an absent obs column was accepted")

    try:
        _read_input({"coords": _coords()}, "spatial", None)
    except ToolError as exc:
        assert exc.code == "missing_prior" and "supervised" in exc.fix
    else:
        raise AssertionError("a dict without prior_labels was accepted")


def test_short_wide_or_nonfinite_inputs_get_their_own_codes():
    labels = _labels()
    try:
        _read_input({"coords": _coords(99), "prior_labels": labels[:99]},
                    "spatial", None)
    except ToolError as exc:
        assert exc.code == "too_few_spots" and "100" in exc.message
    else:
        raise AssertionError("99 spots were accepted")

    three = np.column_stack([_coords(), np.zeros(100)])
    try:
        _read_input({"coords": three, "prior_labels": labels}, "spatial", None)
    except ToolError as exc:
        assert exc.code == "invalid_data_type" and "3-D" in exc.message
    else:
        raise AssertionError("a 3-D frame was accepted")

    try:
        _read_input({"coords": _coords()[:, :1], "prior_labels": labels},
                    "spatial", None)
    except ToolError as exc:
        assert exc.code == "missing_spatial"
    else:
        raise AssertionError("a one-column frame was accepted")

    try:
        _read_input({"coords": _coords(), "prior_labels": labels[:60]},
                    "spatial", None)
    except ToolError as exc:
        assert exc.code == "invalid_data_type" and "prior labels" in exc.message
    else:
        raise AssertionError("a short prior list was accepted")

    bad = _coords()
    bad[0, 0] = np.nan
    try:
        _read_input({"coords": bad, "prior_labels": labels}, "spatial", None)
    except ToolError as exc:
        assert exc.code == "missing_spatial" and "NaN" in exc.message
    else:
        raise AssertionError("NaN coordinates were accepted")

    try:
        _read_input(42, "spatial", None)
    except ToolError as exc:
        assert exc.code == "invalid_data_type" and "coords" in exc.fix
    else:
        raise AssertionError("a bare integer was accepted")


# ------------------------------------------------------------------ priors
def test_priors_remove_blanks_and_return_a_sorted_class_index():
    values = np.array(["B", "", "A", "nan", "B", "NA", "A"])
    classes, index, mask = _priors(values, 7)
    assert classes.tolist() == ["A", "B"]
    assert mask.tolist() == [True, False, True, False, True, False, True]
    assert index.tolist() == [1, -1, 0, -1, 1, -1, 0]


def test_priors_refuse_a_set_that_cannot_train_a_classifier():
    for values, needle in (
            (np.array([""] * 100), "0 prior spot"),
            (np.array(["A"] * 100), "1 class"),
            (np.array(["A"] + [""] * 99), "at least two spots"),
    ):
        try:
            _priors(values, 100)
        except ToolError as exc:
            assert exc.code == "missing_prior", exc.code
            assert needle in exc.message, (needle, exc.message)
        else:
            raise AssertionError(f"{needle} was accepted")


# ------------------------------------------------------------------- frame
def test_frame_rounds_and_reports_the_measured_box():
    coords = _coords()
    idx, stats = _frame(coords, (400, 400), 40, 1.0)
    assert idx.dtype == np.int64 and idx.shape == (100, 2)
    assert stats["x_range"] == [80, 350] and stats["y_range"] == [80, 350]
    assert stats["image_wh"] == [400, 400] and stats["patch_px"] == 80
    assert stats["rounding_max"] == 0.0

    half = coords + 0.4
    _, stats = _frame(half, (400, 400), 40, 1.0)
    assert stats["rounding_max"] == 0.4


def test_a_patch_past_the_edge_carries_a_scale_that_lands():
    coords = np.array([[100.0, 100.0], [500.0, 500.0]])
    try:
        _frame(coords, (200, 200), 10, 1.0)
    except ToolError as exc:
        assert exc.code == "coordinate_frame_mismatch"
        retry = exc.retry_with.get("image_scale")
        # min((200 - 10) / 500) = 0.38
        assert retry == 0.38, exc.retry_with
    else:
        raise AssertionError("a coordinate past the image was accepted")
    idx, stats = _frame(coords, (200, 200), 10, retry)
    assert idx.min() >= 10 and idx.max() <= 190
    assert stats["image_scale"] == 0.38


def test_a_scale_that_cannot_keep_the_lower_bound_is_not_offered():
    coords = np.array([[5.0, 5.0], [500.0, 500.0]])
    assert _landed_scale(coords, (200, 200), 10, 1.0) is None
    try:
        _frame(coords, (200, 200), 10, 1.0)
    except ToolError as exc:
        assert exc.code == "coordinate_frame_mismatch"
        assert exc.retry_with == {}
    else:
        raise AssertionError("an off-frame coordinate was accepted")


def test_a_border_spot_is_refused_with_a_smaller_radius():
    coords = np.array([[10.0, 10.0], [300.0, 300.0]])
    try:
        _frame(coords, (400, 400), 40, 1.0)
    except ToolError as exc:
        assert exc.code == "coordinate_frame_mismatch"
        assert exc.retry_with == {"crop_size": 10}
    else:
        raise AssertionError("a border spot with a 40-pixel radius was accepted")
    idx, _ = _frame(coords, (400, 400), 10, 1.0)
    assert idx.min() >= 10 and idx.max() <= 390

    negative = np.array([[-5.0, 10.0], [300.0, 300.0]])
    try:
        _frame(negative, (400, 400), 40, 1.0)
    except ToolError as exc:
        assert exc.retry_with == {}
    else:
        raise AssertionError("a negative coordinate was accepted")


def test_an_impossible_crop_and_scale_are_refused_with_the_fix():
    try:
        _frame(np.zeros((2, 2)), (50, 50), 40, 1.0)
    except ToolError as exc:
        assert exc.code == "coordinate_frame_mismatch"
        assert exc.retry_with == {"crop_size": 25}
    else:
        raise AssertionError("an 80-pixel patch in a 50-pixel image was accepted")

    try:
        _frame(np.zeros((2, 2)), (100, 100), 10, 0.0)
    except ToolError as exc:
        assert exc.code == "coordinate_frame_mismatch"
        assert exc.retry_with == {"image_scale": 1.0}
    else:
        raise AssertionError("a zero image_scale was accepted")


# ------------------------------------------------------------------ patches
def test_resize_nearest_is_pils_floor_half_pixel_mapping():
    rows = np.arange(5, dtype=np.float32)[:, None, None]
    cols = np.arange(5, dtype=np.float32)[None, :, None]
    patch = rows * 10.0 + cols
    out = _resize_nearest(patch, 8)
    want = np.floor((np.arange(8) + 0.5) * 5 / 8).astype(int)
    assert out.shape == (8, 8, 1)
    assert np.array_equal(out[0, :, 0], want)
    assert np.array_equal(out[:, 0, 0], want * 10.0)

    # 80 -> 224 is the tutorial's own ratio; show the mapping repeats 2 and 3.
    assert np.array_equal(
        _resize_nearest(np.arange(80, dtype=np.float32)[None, :], 224)[0, :20],
        np.floor((np.arange(20) + 0.5) * 80 / 224))


def test_patches_are_the_direct_crop_when_no_resize_is_needed():
    rng = np.random.RandomState(0)
    img = rng.randint(0, 256, (40, 40, 3), np.uint8)
    idx = np.array([[20, 20]], np.int64)
    got = _patches(img, 255.0, idx, 5, 10)
    want = img[15:25, 15:25].astype(np.float32) / 255.0
    assert np.allclose(got[0], want)
    assert got.dtype == np.float32 and 0.0 <= float(got.min())


# -------------------------------------------------------------------- split
def test_split_is_the_tutorials_per_class_draw():
    # The tutorial's 25/76/7/180 prior classes -> 5+15+1+36 = 57 validation.
    counts = [25, 76, 7, 180]
    labels = np.concatenate([np.repeat(f"c{i}", n)
                             for i, n in enumerate(counts)])
    n = labels.size
    classes, index, mask = _priors(labels, n)
    train, val = _split_priors(mask, index, classes.size, 0.2, 0)
    assert train.size == 231 and val.size == 57, (train.size, val.size)
    per_class = [int((index[val] == c).sum()) for c in range(4)]
    assert per_class == [5, 15, 1, 36], per_class
    # Same seed, same split; another seed, a different draw.
    train2, val2 = _split_priors(mask, index, classes.size, 0.2, 0)
    assert np.array_equal(train, train2) and np.array_equal(val, val2)
    _, val3 = _split_priors(mask, index, classes.size, 0.2, 7)
    assert not np.array_equal(np.sort(val), np.sort(val3))
    # Every row is a prior and the union is the prior set.
    assert np.array_equal(np.sort(np.concatenate([train, val])),
                          np.flatnonzero(mask))


def test_a_one_spot_class_contributes_no_validation_row():
    labels = np.array(["A"] * 10 + ["B"])
    classes, index, mask = _priors(labels, 11)
    train, val = _split_priors(mask, index, classes.size, 0.2, 0)
    assert int((index[val] == classes.tolist().index("B")).sum()) == 0
    assert int((index[train] == classes.tolist().index("B")).sum()) == 1


def test_split_stats_count_every_prior_spot_once():
    labels = _labels()
    classes, index, mask = _priors(labels, 100)
    train, val = _split_priors(mask, index, classes.size, 0.2, 0)
    stats = _split_stats(index, mask, train, val, classes)
    assert stats["A"]["prior"] + stats["B"]["prior"] == 100
    for row in stats.values():
        assert row["prior"] == row["train"] + row["validation"]


# ------------------------------------------------------------------ parameters
def test_parameter_windows_refuse_with_the_protocol_value():
    _check_parameters(40, 224, 200, 32, 1e-3, 0.2, 1.0)   # no error
    for args, code, retry_key in (
            ((3, 224, 200, 32, 1e-3, 0.2, 1.0), "invalid_data_type",
             "crop_size"),
            ((40, 48, 200, 32, 1e-3, 0.2, 1.0), "invalid_data_type",
             "patch_size"),
            ((40, 224, 0, 32, 1e-3, 0.2, 1.0), "invalid_data_type",
             "n_epochs"),
            ((40, 224, 200, 0, 1e-3, 0.2, 1.0), "invalid_data_type", "batch_size"),
            ((40, 224, 200, 32, 0.0, 0.2, 1.0), "invalid_data_type", "lr"),
            ((40, 224, 200, 32, 1e-3, 0.9, 1.0), "invalid_data_type",
             "validation_fraction"),
            ((40, 224, 200, 32, 1e-3, 0.2, 0.0), "coordinate_frame_mismatch",
             "image_scale"),
    ):
        try:
            _check_parameters(*args)
        except ToolError as exc:
            assert exc.code == code, (args, exc.code)
            assert retry_key in exc.retry_with, (args, exc.retry_with)
        else:
            raise AssertionError(f"{args} was accepted")


# ------------------------------------------------------------------- record
def _record_args(**over):
    history = {"loss": [1.0, 0.5], "accuracy": [0.5, 0.9],
               "val_loss": [1.0, 0.4], "val_accuracy": [0.5, 0.8]}
    args = {
        "spatial_key": "spatial", "prior_key": None, "crop_size": 40,
        "patch_size": 224, "n_epochs": 200, "batch_size": 32, "lr": 1e-3,
        "validation_fraction": 0.2, "seed": 1234, "split_seed": 0,
        "image_scale": 1.0, "weights_source": "cache", "weights_file": "w.h5",
        "frame_stats": {"x_range": [80, 350], "y_range": [80, 350],
                        "image_wh": [400, 400], "rounding_max": 0.0},
        "split_stats": {"A": {"prior": 25, "train": 20, "validation": 5},
                        "B": {"prior": 76, "train": 61, "validation": 15}},
        "history": history, "kernels": 13,
    }
    args.update(over)
    return args


def _no_verdict(obj):
    if isinstance(obj, dict):
        assert "verdict" not in obj, obj
        for value in obj.values():
            _no_verdict(value)
    elif isinstance(obj, list):
        for value in obj:
            _no_verdict(value)


def test_params_record_labels_defaults_and_this_runs_evidence():
    rec = _params_record(**_record_args())
    assert rec["crop_size"]["rule"] == "the tutorial's crop_size=40 (demo1.md:36)"
    assert rec["crop_size"]["evidence"] == {"patch_px": 80, "resized_to": 224}
    assert rec["patch_size"]["evidence"]["head_fan_in"] == 25088
    assert rec["n_epochs"]["rule"].startswith("the L2 driver's measured budget")
    assert rec["n_epochs"]["evidence"]["epochs_seen"] == 2
    assert rec["n_epochs"]["evidence"]["loss_last"] == 0.5
    assert rec["batch_size"]["evidence"]["batches_per_epoch"] == 3
    assert rec["validation_fraction"]["evidence"]["per_class"]["B"] == {
        "prior": 76, "train": 61, "validation": 15}
    assert rec["seed"]["rule"] == "the authors' tutorial seed (1234)"
    assert rec["split_seed"]["rule"].startswith("the L2 driver's split")
    assert rec["weights"]["evidence"] == {"kernels": 13}
    assert rec["weights"]["value"] == {"source": "cache", "file": "w.h5"}
    assert rec["prior_key"]["rule"].startswith("dict form: prior_labels")
    # This tool does not cluster, so no domain count may appear in its record.
    assert "n_domains" not in rec
    _no_verdict(rec)


def test_params_record_marks_caller_values_and_keeps_the_measurements():
    rec = _params_record(**_record_args(
        prior_key="layer", crop_size=20, patch_size=32, n_epochs=1, batch_size=8,
        lr=1e-4, validation_fraction=0.3, seed=7, split_seed=3,
        image_scale=0.5))
    assert rec["prior_key"]["rule"] == "caller"
    assert rec["crop_size"]["rule"] == "caller"
    assert rec["patch_size"]["rule"].startswith("caller")
    assert rec["patch_size"]["evidence"]["resized_to"] == 32
    assert rec["n_epochs"]["rule"] == "caller"
    assert rec["batch_size"]["rule"] == "caller"
    assert rec["lr"]["rule"] == "caller"
    assert rec["validation_fraction"]["rule"] == "caller"
    assert rec["seed"]["rule"] == "caller"
    assert rec["split_seed"]["rule"] == "caller"
    assert rec["image_scale"]["rule"] == "caller"
    assert _prior_rule("layer") == "caller" and _prior_rule(None).startswith(
        "dict form")


def test_a_nonfinite_trace_is_reported_as_absent_not_as_nan():
    history = {"loss": [1.0, float("nan")], "accuracy": [0.5, float("nan")],
               "val_loss": [float("nan")] * 2,
               "val_accuracy": [float("nan")] * 2}
    rec = _params_record(**_record_args(history=history))
    assert rec["n_epochs"]["evidence"]["loss_last"] is None
    assert rec["n_epochs"]["evidence"]["val_accuracy_last"] is None


# ---------------------------------------------------------------- registry
def test_the_entry_point_is_registered_with_the_l2_defaults():
    from statools._registry import TOOLS, schema

    params = {p["name"]: p for p in schema("stascan")["params"]}
    assert "stascan" in TOOLS
    assert params["crop_size"]["default"] == 40
    assert params["patch_size"]["default"] == 224
    assert params["patch_size"]["enum"] == [32, 64, 96, 128, 160, 192, 224]
    assert params["n_epochs"]["default"] == 200
    assert params["batch_size"]["default"] == 32
    assert params["lr"]["default"] == 1e-3
    assert params["validation_fraction"]["default"] == 0.2
    assert params["seed"]["default"] == 1234
    assert params["split_seed"]["default"] == 0
    assert params["image_scale"]["default"] == 1.0
    assert params["image"]["required"] is True
    assert "n_domains" not in params
