"""The host side of the stage entry point; no device, no data files.

The kernel is held against its float64 reference by ``tests/check_stage.py``.
What this file checks is the host arithmetic that decides what it ever sees:
the input contract, the coordinate frame that scales into the latent,
``recovery_coord``'s split and the driver's batch plan, the readout chunks, the
HVG order, the Pearson summary, and the record's default/caller labels. The
tier never constructs a ``Device``; the kernel is imported inside the entry,
never here.
"""
import numpy as np

from statools._numeric import require_finite
from statools.errors import ToolError
from statools.prep import normalise
from statools.stage import (
    _batch_starts,
    _check_budget,
    _check_ratio,
    _chunks,
    _latent_error,
    _params_record,
    _pearson_summary,
    _prepare,
    _read_input,
    _scale_coords,
    _split_train,
)


def _grid(nx, ny, step):
    gx, gy = np.meshgrid(np.arange(nx) * step, np.arange(ny) * step)
    return np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float64)


class _Object:
    """Only the three attributes the contract names; no anndata import."""

    def __init__(self, x, coords, genes=None):
        self.X = x
        self.obs = {}
        self.obsm = {"spatial": coords}
        self.layers = {}
        self.uns = {}
        self.n_vars = int(x.shape[1])
        if genes is not None:
            self.var_names = genes


def _arrays(n=120, g=30, seed=0):
    rng = np.random.RandomState(seed)
    x = rng.poisson(2.0, size=(n, g)).astype(np.float32)
    return x, _grid(12, 10, 10.0)


# ------------------------------------------------------------------- input
def test_read_input_accepts_the_dict_and_the_duck_typed_object():
    x, coords = _arrays()
    genes = np.array([f"g{i}" for i in range(30)], object)

    xs, cs, target, n_vars, names = _read_input(
        {"x": x, "coords": coords, "genes": genes}, "spatial")
    assert target is None and n_vars == 30 and names.size == 30
    assert xs.dtype == np.float32 and cs.dtype == np.float64
    assert xs.shape == (120, 30) and cs.shape == (120, 2)

    obj = _Object(x, coords, genes)
    xs2, cs2, target2, n_vars2, names2 = _read_input(obj, "spatial")
    assert target2 is obj and n_vars2 == 30 and names2.size == 30
    assert np.array_equal(xs2, xs) and np.array_equal(cs2, cs)


def test_read_input_refuses_a_missing_spatial_key_and_names_the_retry():
    x, coords = _arrays()
    obj = _Object(x, coords)
    obj.obsm = {"array": coords}
    try:
        _read_input(obj, "spatial")
    except ToolError as exc:
        assert exc.code == "missing_spatial"
        assert exc.retry_with == {"spatial_key": "array"}
        assert "array grid" in exc.fix        # the tutorial's frame is named
    else:
        raise AssertionError("a missing spatial key was accepted")

    try:
        _read_input({"x": x}, "spatial")
    except ToolError as exc:
        assert exc.code == "missing_spatial" and "coords" in exc.fix
    else:
        raise AssertionError("a dict without coordinates was accepted")


def test_read_input_refuses_three_columns_and_too_few_spots():
    x, coords = _arrays()
    three = np.column_stack([coords, np.zeros(120)])
    try:
        _read_input({"x": x, "coords": three}, "spatial")
    except ToolError as exc:
        assert exc.code == "invalid_data_type" and "2-D" in exc.fix
    else:
        raise AssertionError("3-D coordinates were accepted by the 2-D entry")

    x, coords = _arrays()
    try:
        _read_input({"x": x[:99], "coords": coords[:99]}, "spatial")
    except ToolError as exc:
        assert exc.code == "too_few_spots" and "100" in exc.message
        assert "fewer epochs" in exc.fix     # cut the budget, not the spots
    else:
        raise AssertionError("99 spots were accepted")


def test_read_input_refuses_nonfinite_negative_and_misnamed_genes():
    x, coords = _arrays()
    nonfinite = x.copy()
    nonfinite[0, 0] = np.nan
    negative = x.copy()
    negative[0, 0] = -1.0
    for bad, needle in ((nonfinite, "NaN"), (negative, "negative")):
        try:
            _read_input({"x": bad, "coords": coords}, "spatial")
        except ToolError as exc:
            assert exc.code == "invalid_data_type" and needle in exc.message, \
                (exc.code, exc.message)
        else:
            raise AssertionError(f"a {needle} matrix was accepted")

    bad_coords = coords.copy()
    bad_coords[0, 0] = np.inf
    try:
        _read_input({"x": x, "coords": bad_coords}, "spatial")
    except ToolError as exc:
        assert exc.code == "missing_spatial" and "NaN or inf" in exc.message
    else:
        raise AssertionError("non-finite coordinates were accepted")

    try:
        _read_input({"x": x, "coords": coords,
                     "genes": np.array(["g"] * 29, object)}, "spatial")
    except ToolError as exc:
        assert exc.code == "invalid_data_type" and "one gene name" in exc.fix
    else:
        raise AssertionError("a gene-name width mismatch was accepted")


# ------------------------------------------------------------- coordinates
def test_scale_coords_divides_and_reports_the_measured_span():
    coords = _grid(11, 9, 1.0)               # 0..10 and 0..8
    scaled, stats = _scale_coords(coords, 11.0)
    assert scaled.shape == coords.shape and scaled.dtype == np.float32
    assert np.allclose(scaled, coords / 11.0)
    assert stats == {"coord_sf": 11.0, "span": 10.0, "span_scaled":
                     0.909091, "max_abs_scaled": 0.909091}
    # The scale is a division, so a shifted slice keeps its span.
    _, shifted = _scale_coords(coords + np.array([1000.0, -500.0]), 11.0)
    assert shifted["span"] == 10.0


def test_scale_coords_refuses_a_bad_divisor_and_a_collapsed_slice():
    coords = _grid(11, 9, 1.0)
    for bad in (0.0, -77.0, float("nan"), float("inf")):
        try:
            _scale_coords(coords, bad)
        except ToolError as exc:
            assert exc.code == "coordinate_frame_mismatch", (bad, exc.code)
            assert exc.retry_with == {"coord_sf": 77.0}
        else:
            raise AssertionError(f"coord_sf={bad!r} was accepted")

    try:
        _scale_coords(np.ones((120, 2)), 77.0)
    except ToolError as exc:
        assert exc.code == "coordinate_frame_mismatch"
        assert "one coordinate" in exc.message
    else:
        raise AssertionError("a collapsed coordinate frame was accepted")


# ------------------------------------------------------------------- split
def test_split_reproduces_the_drivers_first_draw_and_its_permutations():
    n, ratio = 3430, 0.5
    driver = np.random.RandomState(1234)
    want = driver.choice(n, size=1715, replace=False)

    rng = np.random.RandomState(1234)
    got = _split_train(n, ratio, rng)
    assert np.array_equal(got, want)
    # The next draw is the first epoch's permutation, in the driver's order.
    assert np.array_equal(rng.permutation(got), driver.permutation(want))


def test_split_keeps_the_ratio_in_bounds_and_needs_two_training_spots():
    rng = np.random.RandomState(0)
    assert _split_train(101, 0.5, np.random.RandomState(0)).size == 50
    assert _split_train(120, 1.0, np.random.RandomState(0)).size == 120
    assert np.unique(_split_train(200, 0.5, rng)).size == 100

    for bad in (0.0, -0.5, 1.5, float("nan")):
        try:
            _split_train(120, bad, np.random.RandomState(0))
        except ToolError as exc:
            assert exc.code == "invalid_experiment", (bad, exc.code)
            assert exc.retry_with == {"down_ratio": 0.5}
        else:
            raise AssertionError(f"down_ratio={bad!r} was accepted")

    try:
        _split_train(2, 0.5, np.random.RandomState(0))
    except ToolError as exc:
        assert exc.code == "too_few_spots" and "training spot" in exc.message
    else:
        raise AssertionError("a one-spot split was accepted")


# ----------------------------------------------------------------- batches
def test_batch_starts_drops_the_remainder_like_the_driver():
    starts, bs = _batch_starts(1715, 512)
    assert starts == [0, 512, 1024] and bs == 512
    # A training set smaller than the batch is one batch, not zero steps.
    assert _batch_starts(60, 512) == ([0], 60)
    assert _batch_starts(112, 32) == ([0, 32, 64], 32)
    assert _batch_starts(10, 16) == ([0], 10)


def test_readout_chunks_never_leave_a_one_row_batch():
    assert _chunks(256, 64) == [(0, 64), (64, 64), (128, 64), (192, 64)]
    assert _chunks(120, 60) == [(0, 60), (60, 60)]
    # A 513th spot would decode with zero batch variance; the last two
    # chunks are rebalanced instead.
    assert _chunks(513, 512) == [(0, 256), (256, 257)]
    assert all(count >= 2 for _, count in _chunks(100, 16))


# ------------------------------------------------------------------- prep
def test_prepare_slices_the_normalised_full_matrix_and_clamps_hvg():
    rng = np.random.RandomState(0)
    x = rng.poisson(1.5, size=(40, 60)).astype(np.float32)
    matrix, idx = _prepare(x, 20, "seurat")
    assert idx.size == 20
    assert np.allclose(matrix, normalise(x)[:, idx])
    assert not np.allclose(matrix, normalise(x[:, idx])), (
        "the two orders are the same matrix here, so this test cannot tell "
        "them apart -- pick an input with uneven library sizes")
    assert _prepare(x, 500, "seurat")[1].size == 60
    try:
        _prepare(np.ones((40, 1), np.float32), 500, "seurat")
    except ToolError as exc:
        assert exc.code == "too_few_hvgs"
    else:
        raise AssertionError("a one-gene matrix was accepted")


# ---------------------------------------------------------------- readouts
def test_pearson_summary_is_one_for_a_copy_and_skips_constant_columns():
    rng = np.random.RandomState(0)
    a = rng.randn(30, 5)
    assert _pearson_summary(a, a)["median"] == 1.0
    b = a.copy()
    b[:, 2] = 7.0                            # zero variance: 0/0 must be NaN
    got = _pearson_summary(a, b)
    assert got["n_genes"] == 4 and got["n_spots"] == 30
    # A held-out mask is a subset of spots, so the per-gene score is over them.
    mask = np.zeros(30, bool)
    mask[:10] = True
    assert _pearson_summary(a, a, mask)["n_spots"] == 10
    # An all-constant pair has no defined correlation; it is NaN, not 1.
    flat = np.ones((4, 3))
    assert np.isnan(_pearson_summary(flat, flat)["median"])


def test_latent_error_is_the_drivers_max_abs_per_spot_reading():
    latent = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, -2.0]])
    coords = np.array([[0.5, 0.0], [0.0, 0.0], [-1.0, 0.0]])
    got = _latent_error(latent, coords)
    # per-spot max |z - coord|: 0.5, 1.0, 3.0 -> median 1.0, max 3.0
    assert got["max"] == 3.0 and got["median"] == 1.0


def test_require_finite_refuses_a_diverged_readout_with_a_retry():
    require_finite(np.zeros((3, 2)), "the latent")
    bad = np.zeros((3, 2))
    bad[0, 0] = np.inf
    try:
        require_finite(bad, "the latent", retry_with={"n_epochs": 10})
    except ToolError as exc:
        assert exc.code == "nonfinite_embedding"
        assert "the latent" in exc.message
        assert exc.retry_with == {"n_epochs": 10}
    else:
        raise AssertionError("a non-finite readout was accepted")


# ----------------------------------------------------------------- budgets
def test_budget_checks_refuse_what_the_kernel_cannot_run():
    _check_budget(200, 512)
    for epochs, batch, retry in ((0, 512, {"n_epochs": 10}),
                                 (10, 1, {"batch_size": 512}),
                                 (10, 1025, {"batch_size": 512})):
        try:
            _check_budget(epochs, batch)
        except ToolError as exc:
            assert exc.code == "invalid_experiment"
            assert exc.retry_with == retry, (epochs, batch, exc.retry_with)
        else:
            raise AssertionError(f"n_epochs={epochs}, batch={batch} accepted")
    _check_ratio(0.5)
    _check_ratio(1.0)


# ------------------------------------------------------------------ record
def _record_args(**over):
    """The documented ``_params_record`` arguments, at their defaults."""
    args = {
        "spatial_key": "spatial", "coord_sf": 77.0,
        "coord_stats": {"coord_sf": 77.0, "span": 150.0,
                        "span_scaled": 1.948052, "max_abs_scaled": 1.948052},
        "down_ratio": 0.5, "n_epochs": 200, "batch_size": 512,
        "batch_used": 512, "n_hvg": 3000, "hvg_flavor": "seurat",
        "selected_hvgs": 3000, "seed": 1234, "steps": 600, "per_epoch": 3,
        "loss_first": 0.16, "loss_last": 0.08, "trained": 1715,
        "held_out": 1715,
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


def test_params_record_labels_the_defaults_and_this_runs_evidence():
    rec = _params_record(**_record_args())
    assert rec["coord_sf"]["rule"] == ("the tutorial's coord_sf=77 on the 10x "
                                       "array grid")
    assert rec["coord_sf"]["evidence"]["span_scaled"] == 1.948052
    assert rec["down_ratio"]["rule"] == "the tutorial's down_ratio=0.5"
    assert rec["down_ratio"]["evidence"] == {"trained": 1715, "held_out": 1715}
    assert "600-step protocol" in rec["n_epochs"]["rule"]
    assert rec["n_epochs"]["evidence"]["steps"] == 600
    assert rec["n_epochs"]["evidence"]["batches_per_epoch"] == 3
    assert rec["batch_size"]["rule"] == "the tutorial's batch_size=512"
    assert rec["batch_size"]["evidence"] == {"batch_used": 512}
    assert rec["n_hvg"]["rule"] == "tool default (unchanged)"
    assert rec["n_hvg"]["evidence"] == {"selected": 3000}
    assert rec["hvg_flavor"]["rule"] == "tool default (unchanged)"
    assert rec["seed"]["rule"] == "the tutorial's seed=1234"
    assert rec["model"]["value"]["encoder"] == [1000, 500, 50, 10, 2]
    assert rec["model"]["value"]["decoder"] == [2, 10, 50, 500, 1000]
    # This tool does not cluster, so no domain count may appear in its record.
    assert "n_domains" not in rec
    _no_verdict(rec)


def test_params_record_says_caller_when_a_value_was_changed():
    rec = _params_record(**_record_args(coord_sf=1.0, down_ratio=0.8,
                                        n_epochs=10, batch_size=64,
                                        n_hvg=500, hvg_flavor="seurat_v3",
                                        seed=7))
    assert rec["coord_sf"]["rule"] == "caller"
    assert rec["down_ratio"]["rule"] == "caller"
    assert rec["n_epochs"]["rule"] == "caller"
    assert rec["batch_size"]["rule"] == "caller"
    assert rec["n_hvg"]["rule"] == "caller"
    assert rec["hvg_flavor"]["rule"] == "caller"
    assert rec["seed"]["rule"] == "caller"


def test_the_entry_point_is_registered_with_the_l2_defaults():
    from statools._registry import TOOLS, schema

    assert "stage" in TOOLS
    params = {p["name"]: p for p in schema("stage")["params"]}
    assert params["n_epochs"]["default"] == 200
    assert params["batch_size"]["default"] == 512
    assert params["coord_sf"]["default"] == 77.0
    assert params["down_ratio"]["default"] == 0.5
    assert params["n_hvg"]["default"] == 3000
    assert params["hvg_flavor"]["default"] == "seurat"
    assert params["hvg_flavor"]["enum"] == ["seurat", "seurat_v3"]
    assert params["seed"]["default"] == 1234
    assert "n_domains" not in params
    assert params["coord_sf"]["basis"]["kind"] == "claim"
