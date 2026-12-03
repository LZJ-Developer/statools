"""The host side of the stamapper entry point; no device, no data files.

The model is held against its float64 reference by ``tests/check_stamapper.py``
and ``tools/torch_diff_stamapper.py``. What this file checks is the host
arithmetic that decides what the model ever sees: the input and reference
contracts, the gene join, the ``seurat`` normalise-then-slice order, the radius
graph and its measured retry, the five relations, the label encoding (and the
row mask that stands in for upstream's train-row-only loss), the score, and the
record's rules. The tier never constructs a ``Device``; the
kernels are imported inside ``_train``, never at module level.
"""
import numpy as np

from statools import prep as _prep
from statools._runrecord import build as build_record
from statools.errors import ToolError
from statools.stamapper._features import (
    _align_genes,
    _assemble_edges,
    _feature_matrix,
    _knn_pattern,
    _normalise,
    _similar_to_edges,
    _standardise,
    _subsample_reference,
)
from statools.stamapper._input import (
    _read_input,
    _read_reference,
    _valid_label_mask,
    _validate_scalars,
)
from statools.stamapper._record_params import _params_record
from statools.stamapper._train import (
    _ami,
    _class_weights,
    _epoch_batches,
    _label_setup,
    _macro_f1,
    _predict_names,
    _score,
)
from tests.quick._runner import require

GRID = np.array([[i, j] for i in range(3) for j in range(3)], np.float64)


def _arrays(n=120, g=30, seed=0):
    rng = np.random.RandomState(seed)
    x = rng.poisson(2.0, size=(n, g)).astype(np.float32)
    coords = rng.uniform(0.0, 1000.0, size=(n, 2))
    return x, coords


def _grid_coords():
    return np.array([[i, j] for i in range(10) for j in range(12)],
                    np.float64) * 20.0


class _FakeAnnData:
    """The three attributes the duck-typed contract names, and nothing more."""

    def __init__(self, x, coords, obs=None, spatial_key="spatial"):
        self.X = x
        self.obs = {} if obs is None else obs
        self.obsm = {spatial_key: coords} if coords is not None else {"x": x[:, :2]}
        self.layers = {}
        self.n_vars = x.shape[1]
        self.var_names = np.array([f"g{i}" for i in range(x.shape[1])])


# ---------------------------------------------------------------- input
def test_dict_form_returns_arrays_names_and_labels():
    x, coords = _arrays()
    labels = np.array(["A", "B"] * 60)
    got = _read_input({"x": x, "coords": coords,
                       "genes": [f"g{i}" for i in range(30)],
                       "labels": labels}, "spatial", None)
    xo, co, target, n_vars, names, labels_out, clusters = got
    assert target is None and xo.shape == (120, 30) and co.shape == (120, 2)
    assert n_vars == 30 and names[0] == "g0"
    assert np.array_equal(labels_out, labels) and clusters is None


def test_anndata_like_form_reads_its_celltype_column_by_convention():
    x, coords = _arrays()
    ad = _FakeAnnData(x, coords, obs={"celltype": np.array(["A", "B"] * 60)})
    xo, co, target, n_vars, names, labels, clusters = _read_input(
        ad, "spatial", None)
    assert target is ad and xo.shape == (120, 30) and co.shape == (120, 2)
    assert n_vars == 30 and names[0] == "g0"
    assert labels.tolist() == ["A", "B"] * 60 and clusters is None


def test_a_missing_spatial_key_names_the_keys_that_exist():
    x, coords = _arrays()
    ad = _FakeAnnData(x, coords)
    ad.obsm = {"other": coords}
    try:
        _read_input(ad, "spatial", None)
    except ToolError as exc:
        assert exc.code == "missing_spatial"
        assert exc.retry_with == {"spatial_key": "other"}
    else:
        raise AssertionError("a missing obsm key was accepted")


def test_an_explicit_labels_key_that_is_missing_is_refused():
    x, coords = _arrays()
    ad = _FakeAnnData(x, coords, obs={})
    try:
        _read_input(ad, "spatial", "layer")
    except ToolError as exc:
        assert exc.code == "missing_labels_key"
        assert "layer" in exc.message
    else:
        raise AssertionError("a missing label column was accepted")


def test_short_or_malformed_inputs_get_their_own_codes():
    x, coords = _arrays(n=99)
    try:
        _read_input({"x": x, "coords": coords}, "spatial", None)
    except ToolError as exc:
        assert exc.code == "too_few_spots"
    else:
        raise AssertionError("99 spots should be refused")

    x, coords = _arrays()
    try:
        _read_input({"x": x, "coords": coords[:, :1]}, "spatial", None)
    except ToolError as exc:
        assert exc.code == "missing_spatial"
    else:
        raise AssertionError("one coordinate column should be refused")

    try:
        _read_input({"x": x,
                     "coords": np.column_stack([coords, coords[:, 0]])},
                    "spatial", None)
    except ToolError as exc:
        assert exc.code == "invalid_data_type"
        assert "3-D" in exc.message
    else:
        raise AssertionError("a third coordinate axis should be refused")

    bad = x.copy()
    bad[0, 0] = np.nan
    try:
        _read_input({"x": bad, "coords": coords}, "spatial", None)
    except ToolError as exc:
        assert exc.code == "invalid_data_type"
    else:
        raise AssertionError("NaN counts should be refused")

    try:
        _read_input({"x": -x, "coords": coords}, "spatial", None)
    except ToolError as exc:
        assert exc.code == "invalid_data_type"
    else:
        raise AssertionError("negative counts should be refused")

    try:
        _read_input({"x": np.zeros_like(x), "coords": coords}, "spatial", None)
    except ToolError as exc:
        assert exc.code == "invalid_data_type"
        assert "no positive entry" in exc.message
    else:
        raise AssertionError("an all-zero matrix should be refused")

    try:
        _read_input({"x": x[:, :1], "coords": coords}, "spatial", None)
    except ToolError as exc:
        assert exc.code == "too_few_hvgs"
    else:
        raise AssertionError("one gene should be refused")

    try:
        _read_input({"x": x, "coords": coords,
                     "genes": ["g0", "g1"]}, "spatial", None)
    except ToolError as exc:
        assert exc.code == "invalid_data_type"
        assert "gene names" in exc.message
    else:
        raise AssertionError("a short gene list should be refused")


def test_reference_dict_and_object_forms_read_their_label_column():
    x, _coords = _arrays(n=40)
    labels = np.array(["A", "B"] * 20)
    xr, yr, names = _read_reference(
        {"x": x, "labels": labels, "genes": [f"g{i}" for i in range(30)]},
        "celltype")
    assert xr.shape == (40, 30) and yr.tolist() == labels.tolist()
    assert names[0] == "g0"

    ad = _FakeAnnData(x, None, obs={"celltype": labels})
    xr, yr, names = _read_reference(ad, "celltype")
    assert xr.shape == (40, 30) and yr.tolist() == labels.tolist()
    assert names[0] == "g0"


def test_a_reference_without_labels_is_refused():
    x, _coords = _arrays(n=40)
    try:
        _read_reference({"x": x}, "celltype")
    except ToolError as exc:
        assert exc.code == "missing_labels_key"
    else:
        raise AssertionError("a reference without labels was accepted")


def test_blank_reference_labels_are_dropped_before_training():
    x, _coords = _arrays(n=6)
    labels = np.array(["A", "", "B", "nan", "A", "B"])
    xr, yr, _ = _read_reference({"x": x, "labels": labels}, "celltype")
    assert xr.shape[0] == 4 and yr.tolist() == ["A", "B", "A", "B"]

    x, _coords = _arrays(n=2)
    try:
        _read_reference({"x": x, "labels": np.array(["", ""])}, "celltype")
    except ToolError as exc:
        assert exc.code == "too_few_spots"
        assert "floor is 2" in exc.message
    else:
        raise AssertionError("an all-blank reference was accepted")


# ---------------------------------------------------------------- genes
def test_align_genes_joins_by_name_in_sorted_shared_order():
    rng = np.random.RandomState(0)
    names = np.array([f"t{i}" for i in range(150)])
    x_t = rng.poisson(2.0, size=(120, 150)).astype(np.float32)
    x_r = rng.poisson(2.0, size=(10, 150)).astype(np.float32)
    names_r = names[::-1].copy()  # the reference lists the same genes backwards
    xt, xr = _align_genes(x_t, names, x_r, names_r)
    assert xt.shape == (120, 150) and xr.shape == (10, 150)
    assert np.array_equal(xt[:, 0], x_t[:, 0])
    assert np.array_equal(xr[:, 0], x_r[:, -1])


def test_a_shared_panel_below_the_floor_is_refused():
    x_t = np.ones((120, 150), np.float32)
    x_r = np.ones((10, 150), np.float32)
    names_t = np.array([f"t{i}" for i in range(150)])
    names_r = np.array([f"u{i}" for i in range(150)])
    try:
        _align_genes(x_t, names_t, x_r, names_r)
    except ToolError as exc:
        assert exc.code == "too_few_shared_genes"
    else:
        raise AssertionError("disjoint panels were accepted")


def test_the_join_refuses_what_it_cannot_join_on():
    x_t = np.ones((120, 10), np.float32)
    x_r = np.ones((10, 10), np.float32)
    names_t = np.array([f"t{i}" for i in range(10)])

    xt, xr = _align_genes(x_t, None, x_r, None)
    assert xt.shape == (120, 10) and xr.shape == (10, 10)

    try:
        _align_genes(x_t, None, np.ones((10, 11), np.float32), None)
    except ToolError as exc:
        assert exc.code == "incompatible_experiment"
    else:
        raise AssertionError("different widths without names were accepted")

    try:
        _align_genes(x_t, names_t, x_r, None)
    except ToolError as exc:
        assert exc.code == "incompatible_experiment"
    else:
        raise AssertionError("one named panel and one unnamed were accepted")


def test_standardise_is_a_per_gene_z_score_and_flattens_a_constant_gene():
    x = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]], np.float32)
    z = _standardise(x)
    assert abs(float(z[:, 0].mean())) < 1e-6
    assert abs(float(z[:, 0].std()) - 1.0) < 1e-5
    assert np.allclose(z[:, 1], 0.0)


def test_normalise_uses_the_block_median_not_a_fixed_target():
    # sc.pp.normalize_total(target_sum=None) scales each cell to the median of
    # the block's per-cell totals; the totals after expm1 should be that same
    # median in every row.
    x = np.array([[1.0, 3.0], [10.0, 30.0], [2.0, 6.0]], np.float32)
    median = float(np.median(x.sum(axis=1)))
    got = _normalise(x)
    totals = np.expm1(got).sum(axis=1)
    assert np.allclose(totals, median, rtol=1e-5), (totals, median)


def test_feature_matrix_normalises_the_full_panel_before_slicing():
    # Rows have equal totals, but the selected columns' fraction of each row
    # differs; normalising the subset changes the per-row scale and therefore
    # the z-score pattern. The ``seurat`` contract is full-then-slice.
    x = np.array([[1, 0, 9], [0, 1, 9], [2, 0, 8], [0, 2, 8]], np.float32)
    sel = _prep.select_hvg(x, 2, "seurat")
    want = _standardise(np.ascontiguousarray(_normalise(x)[:, sel]))
    wrong = _standardise(np.ascontiguousarray(_normalise(x[:, sel])))
    got, raw, ref, idx = _feature_matrix(x, None, 2)
    assert np.array_equal(idx, sel)
    assert np.allclose(got, want, atol=1e-6)
    assert not np.allclose(got, wrong, atol=1e-3)
    assert np.array_equal(raw, x[:, sel])
    assert ref is None


def test_feature_matrix_with_a_reference_scores_each_block_separately():
    x_t = np.array([[1, 0], [0, 1]], np.float32)
    x_r = np.array([[3, 0], [0, 3]], np.float32)
    feat, raw_t, raw_r, idx = _feature_matrix(x_t, x_r, None)
    assert feat.shape == (4, 2) and idx.tolist() == [0, 1]
    # Each block has zero mean per gene on its own; the concatenation is not
    # zero-mean, which is what proves the two scalings were separate.
    assert abs(float(feat[:2].mean())) < 1e-6
    assert abs(float(feat[2:].mean())) < 1e-6
    assert np.array_equal(raw_t, x_t) and np.array_equal(raw_r, x_r)


def test_subsample_reference_keeps_every_class_and_refuses_a_small_cap():
    rng = np.random.RandomState(0)
    labels = np.repeat(["A", "B", "C"], 20)
    x = rng.poisson(2.0, size=(60, 4)).astype(np.float32)
    xs, ys = _subsample_reference(x, labels, 12, rng)
    assert xs.shape[0] <= 12
    assert sorted(set(ys.tolist())) == ["A", "B", "C"]
    try:
        _subsample_reference(x, labels, 2, np.random.RandomState(0))
    except ToolError as exc:
        assert exc.code == "invalid_experiment"
        assert exc.retry_with == {"max_reference": 3}
    else:
        raise AssertionError("a cap below the class count was accepted")


# ---------------------------------------------------------------- graph
def test_knn_pattern_is_k_neighbours_and_never_the_point_itself():
    require('sklearn')  # the product path builds a k-NN graph
    # Upstream's 5-NN comes from scanpy's connectivities, which carry no
    # diagonal: the search's self entry is dropped before the ranking.
    rng = np.random.RandomState(0)
    unit = rng.normal(size=(20, 3))
    rows, cols = _knn_pattern(unit, 4)
    assert np.bincount(rows, minlength=20).tolist() == [4] * 20
    assert not (rows == cols).any()
    assert cols.max() < 20


def test_similar_to_is_block_diagonal_and_keeps_reference_edges_same_label():
    require('sklearn')  # the product path builds a k-NN graph
    # The tutorial block-diagonals the two datasets' expression networks and
    # then filters the reference's to same-type pairs (filter_celltype_KNN).
    rng = np.random.RandomState(1)
    feat_t = rng.normal(size=(12, 5)).astype(np.float32)
    feat_r = rng.normal(size=(10, 5)).astype(np.float32)
    y_r = np.array(["A"] * 5 + ["B"] * 5)
    src, dst, counts = _similar_to_edges(feat_t, feat_r, y_r)
    assert set(counts) == {"reference", "section"}
    n_r = 10
    in_ref = (src < n_r) & (dst < n_r)
    in_sec = (src >= n_r) & (dst >= n_r)
    assert (in_ref | in_sec).all()          # no reference-cell-to-spot edge
    assert (y_r[src[in_ref]] == y_r[dst[in_ref]]).all()
    assert counts["reference"] == int(in_ref.sum())
    assert counts["section"] == int(in_sec.sum())


def test_edges_have_the_five_relations_and_put_reference_cells_first():
    rng = np.random.RandomState(0)
    x_t = rng.poisson(2.0, size=(12, 6)).astype(np.float32)
    x_r = rng.poisson(2.0, size=(10, 6)).astype(np.float32)
    sim_src = np.array([0, 10, 11])
    sim_dst = np.array([1, 11, 10])
    edges, counts = _assemble_edges(x_t, x_r, sim_src, sim_dst, None, 6, rng)
    assert set(edges) == {"express", "self_loop_cell", "expressed_by",
                          "similar_to", "self_loop_gene"}
    c, g = edges["express"][2], edges["express"][3]
    assert counts["express"] == c.size
    assert c.min() == 0 and c.max() == 21       # reference cells first
    assert g.min() >= 0 and g.max() < 6
    assert np.array_equal(edges["expressed_by"][2], g)
    assert np.array_equal(edges["expressed_by"][3], c)
    assert np.array_equal(edges["self_loop_cell"][2], np.arange(22))
    assert np.array_equal(edges["self_loop_gene"][2], np.arange(6))
    assert np.array_equal(edges["similar_to"][2], sim_src)
    assert counts["similar_to"] == 3


def test_a_per_cell_cap_bounds_the_express_relation():
    rng = np.random.RandomState(0)
    x_t = np.ones((4, 6), np.float32)
    x_r = np.ones((3, 6), np.float32)
    _edges, counts = _assemble_edges(
        x_t, x_r, np.array([0]), np.array([1]), 2, 6, rng)
    assert counts["express"] == 7 * 2       # 7 cells, two kept genes each


# ---------------------------------------------------------------- labels
def test_label_setup_uses_the_reference_vocabulary_and_masks_the_section():
    y_all, weights, classes, mask = _label_setup(
        np.array(["A", "C"]), np.array(["B", "A", "A"]), True, 2)
    assert classes.tolist() == ["A", "B"]
    # the two section rows carry the dummy index 0, excluded by the mask
    assert y_all.tolist() == [1, 0, 0, 0, 0]
    assert weights.shape == (2,)
    assert abs(float(weights.sum()) - 1.0) < 1e-6
    assert mask.tolist() == [True, False]          # C is not in the vocabulary


def test_label_setup_without_a_reference_trains_on_the_section_labels():
    y_all, weights, classes, mask = _label_setup(
        np.array(["B", "A", "A"]), None, False, 3)
    assert classes.tolist() == ["A", "B"]
    assert y_all.tolist() == [1, 0, 0]
    assert abs(float(weights.sum()) - 1.0) < 1e-6
    assert mask.tolist() == [True, True, True]


def test_label_setup_masks_a_blank_section_label_with_the_dummy_index():
    y_all, weights, classes, mask = _label_setup(
        np.array(["A", "", "B"]), None, False, 3)
    assert classes.tolist() == ["A", "B"]
    assert y_all.tolist() == [0, 0, 1]             # the blank row -> dummy 0
    assert weights.shape == (2,)
    assert mask.tolist() == [True, False, True]


def test_label_setup_refuses_having_nothing_to_train_on():
    for y_t in (None, np.array(["", ""])):
        try:
            _label_setup(y_t, None, False, 2)
        except ToolError as exc:
            assert exc.code == "missing_reference"
        else:
            raise AssertionError("no labels and no reference was accepted")


def test_valid_label_mask_removes_the_blank_sentinels():
    assert _valid_label_mask(
        np.array(["", "A", "nan", "B", "NA"])).tolist() == [
        False, True, False, True, False]


def test_class_weights_are_inverse_sqrt_and_normalised():
    w = _class_weights(np.array([0, 0, 0, 1]), 2)
    assert abs(float(w.sum()) - 1.0) < 1e-6
    assert abs(float(w[0] / w[1]) - np.sqrt(1.0 / 3.0)) < 1e-6


# ---------------------------------------------------------------- schedule
def test_an_epoch_walks_every_training_row_once_with_a_shorter_tail():
    """Upstream's ``DataLoader(shuffle=True, drop_last=False)``, not a resample.

    The port used to draw ``rng.choice(rows, batch, replace=False)`` per step:
    cells repeated across steps and some were never drawn. What is pinned here
    is the traversal -- 10 rows in batches of 4 is 3 steps, the third holds the
    2 leftovers, and the next epoch is a fresh permutation of the same 10.
    """
    it = _epoch_batches(np.arange(10), 4, 1234)
    epoch = [next(it) for _ in range(3)]
    assert [b.size for b in epoch] == [4, 4, 2]
    assert sorted(np.concatenate(epoch).tolist()) == list(range(10))
    again = [next(it) for _ in range(3)]
    assert sorted(np.concatenate(again).tolist()) == list(range(10))
    assert not np.array_equal(np.concatenate(again), np.concatenate(epoch))
    # a batch larger than the row set is one step per epoch, all rows in it
    it = _epoch_batches(np.arange(10), 64, 1234)
    for _ in range(2):
        one = next(it)
        assert one.size == 10 and sorted(one.tolist()) == list(range(10))
    # whole-graph: every step is the whole training set
    it = _epoch_batches(np.arange(7), None, 1234)
    assert all(np.array_equal(next(it), np.arange(7)) for _ in range(3))


# ---------------------------------------------------------------- score
def test_macro_f1_matches_sklearn_when_it_is_installed():
    try:
        from sklearn.metrics import f1_score
    except ImportError:
        return  # optional; the formula is what the package ships
    rng = np.random.RandomState(3)
    for _ in range(10):
        a = rng.choice(["A", "B", "C"], 40)
        b = rng.choice(["A", "B", "C"], 40)
        assert abs(_macro_f1(a, b) - f1_score(a, b, average="macro")) < 1e-12


def test_score_excludes_a_section_class_absent_from_the_reference():
    idx = np.array([0, 1, 0])       # class names A, B, A
    classes = np.array(["A", "B"])
    mask = np.array([True, True, False])
    got = _score(np.array(["A", "B", "C"]), idx, classes, mask, True)
    assert got["accuracy"] == 1.0 and got["macro_f1"] == 1.0
    assert got["n_scored"] == 2 and got["n_unscored_absent_class"] == 1
    assert "reference transfer" in got["kind"]


def test_a_transductive_score_says_the_labels_were_seen():
    idx = np.array([0, 1])
    got = _score(np.array(["A", "B"]), idx, np.array(["A", "B"]),
                 np.array([True, True]), False)
    assert got["accuracy"] == 1.0
    assert "labels the model saw" in got["caveat"]
    assert "n_unscored_absent_class" not in got


def test_predict_names_maps_indices_to_the_vocabulary():
    assert _predict_names(np.array([1, 0, 1]),
                          np.array(["A", "B"])).tolist() == ["B", "A", "B"]


# ---------------------------------------------------------------- record
def _params(**over):
    base = {
        "spatial_key": "spatial", "reference_key": "celltype",
        "labels_key": None, "n_genes": None, "per_cell": None,
        "n_epochs": 100, "batch_size": None, "patience": None,
        "first_loss": 2.8431, "last_loss": 1.2465,
        "train_info": {"steps": 100, "loss_rows": 120,
                       "steps_per_epoch": 1, "best_step": None,
                       "best_epoch": None, "best_accuracy": None,
                       "best_ami": None, "selector": "last step",
                       "stopped_early": False},
        "hidden": 256, "max_reference": None, "seed": 1234,
        "n_reference": 0, "n_target": 120, "selected": 120,
        "classes": ["A", "B"],
        "counts": {"express": 500, "similar_to": 300, "self_loop_cell": 120,
                   "self_loop_gene": 6, "expressed_by": 500},
        "sim_counts": {"reference": 0, "section": 300},
        "classes_rule": "read from the section's own labels",
    }
    base.update(over)
    return _params_record(**base)


def test_params_record_keeps_the_driver_defaults_and_the_graph_counts():
    p = _params()
    assert p["similar_to"]["evidence"] == {
        "edges": 300, "reference_edges": 0, "section_edges": 300}
    assert "expression 5-NN on 30 PCs" in p["similar_to"]["rule"]
    assert p["n_epochs"]["rule"].startswith("the L2 driver's 100")
    assert p["n_epochs"]["evidence"] == {"steps_run": 100,
                                         "first_loss": 2.8431,
                                         "last_loss": 1.2465}
    assert p["batch_size"]["value"] is None
    assert "whole-graph" in p["batch_size"]["rule"]
    assert p["patience"]["value"] is None
    assert "every non-zero entry" in p["per_cell"]["rule"]
    assert p["per_cell"]["evidence"] == {"express_edges": 500}
    assert p["graph"]["value"]["express_edges"] == 500
    assert p["hidden"]["rule"].startswith("the L2 driver's width")
    assert p["seed"]["rule"].startswith("the L2 driver's seed")
    assert p["n_genes"]["rule"].startswith("the shared panel")
    assert p["max_reference"]["rule"].startswith("all reference cells")
    assert p["classes"]["value"] == ["A", "B"]
    assert p["model"]["value"]["heads"] == 12


def test_params_record_marks_caller_values_as_the_callers():
    p = _params(
        n_genes=300, per_cell=5, n_epochs=10,
        hidden=512, max_reference=50, seed=42, labels_key="layer",
        classes_rule="read from the reference's labels")
    assert p["n_epochs"]["rule"] == "caller"
    assert p["per_cell"]["rule"] == "caller"
    assert p["hidden"]["rule"] == "caller"
    assert p["max_reference"]["rule"] == "caller"
    assert p["seed"]["rule"] == "caller"
    assert p["labels_key"]["rule"] == "caller"
    assert p["n_genes"]["rule"] == "caller"


def test_the_record_has_no_verdict_field():
    rec = build_record(tool="stamapper", params=_params(),
                       inputs={"x": {"sha256": "00"}},
                       outputs={"predicted": {"sha256": "11"}},
                       determinism={"class": "seed_sensitive"})

    def walk(v):
        if isinstance(v, dict):
            for k, x in v.items():
                assert "verdict" not in str(k).lower(), k
                assert "passed" not in str(k).lower(), k
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)

    walk(rec)
    assert rec["status"] == "completed"
    assert rec["schema"] == "statools.run/1"


def test_scalar_settings_no_device_can_rescue_are_refused_first():
    for kwargs, name, retry in (
        ({"per_cell": 0, "n_epochs": 10, "hidden": 256, "max_reference": None},
         "per_cell", None),
        ({"per_cell": None, "n_epochs": 0, "hidden": 256, "max_reference": None},
         "n_epochs", 100),
        ({"per_cell": None, "n_epochs": 10, "hidden": 1, "max_reference": None},
         "hidden", 256),
        ({"per_cell": None, "n_epochs": 10, "hidden": 256, "max_reference": 1},
         "max_reference", None),
    ):
        try:
            _validate_scalars(**kwargs)
        except ToolError as exc:
            assert exc.code == "invalid_experiment"
            assert exc.retry_with == {name: retry}
        else:
            raise AssertionError(f"{name} was accepted")


# ---------------------------------------------------------------- ami
def test_ami_is_one_for_the_same_partition_however_it_is_labelled():
    a = np.array([0, 0, 1, 1, 2, 2, 2])
    assert _ami(a, a) == 1.0
    assert _ami(a, np.array([7, 7, 3, 3, 9, 9, 9])) == 1.0


def test_ami_is_zero_when_one_side_carries_no_split():
    assert _ami(np.zeros(5, int), np.array([0, 1, 0, 1, 2])) == 0.0
    # both constant: two labellings that agree on the only fact they state
    assert _ami(np.zeros(5, int), np.ones(5, int)) == 1.0


def test_ami_matches_the_published_score_on_a_balanced_two_by_two():
    # [[2,2],[2,2]]: no mutual information, but the hypergeometric null does
    # expect some, so the adjusted score is negative. sklearn 1.9.1's
    # adjusted_mutual_info_score gives -0.12974472642510546 for this table.
    p = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    q = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    assert abs(_ami(p, q) - (-0.12974472642510546)) < 1e-12


def test_ami_prefers_the_correlated_labelling_and_is_symmetric():
    rng = np.random.RandomState(0)
    truth = rng.randint(0, 4, 300)
    near = truth.copy()
    flip = rng.rand(300) < 0.2
    near[flip] = rng.randint(0, 4, int(flip.sum()))
    far = rng.randint(0, 4, 300)
    assert _ami(truth, near) > _ami(truth, far)
    assert abs(_ami(truth, far) - _ami(far, truth)) < 1e-12


def test_ami_refuses_two_different_lengths():
    try:
        _ami([0, 1], [0, 1, 2])
    except ValueError as exc:
        assert "labels vs" in str(exc)
    else:
        raise AssertionError("mismatched lengths were accepted")


# ---------------------------------------------------------------- schema
def test_the_entry_point_is_registered_with_the_l2_defaults():
    from statools._registry import TOOLS, schema

    assert "stamapper" in TOOLS
    spec = schema("stamapper")
    params = {p["name"]: p for p in spec["params"]}
    assert params["spatial_key"]["default"] == "spatial"
    assert params["reference"]["default"] is None
    assert params["reference_key"]["default"] == "celltype"
    assert params["labels_key"]["default"] is None
    assert params["cluster_key"]["default"] is None
    assert params["n_genes"]["default"] is None
    assert "radius" not in params       # the graph is expression kNN now
    assert params["per_cell"]["default"] is None
    assert params["n_epochs"]["default"] == 100
    assert params["hidden"]["default"] == 256
    assert params["max_reference"]["default"] is None
    assert params["seed"]["default"] == 1234
    # This tool classifies; it does not cluster, so it must not expose a
    # domain count.
    assert "n_domains" not in params
    assert params["n_epochs"]["basis"]["kind"] == "claim"
    assert params["per_cell"]["basis"]["kind"] == "claim"
