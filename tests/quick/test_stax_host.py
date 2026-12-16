"""The host side of the stax entry point; no device, no data files.

The encoder's forward tensors and every parameter gradient are held against a
float64 reference by ``tests/check_stax.py``, and the cross-step buffer
invariant by ``tests/check_stax_steps.py``. What this file checks is the host
arithmetic around them: the input contract, the prep order STAX actually uses,
the radius graph, the radius-majority smoothing, the ARI pair, and the record's
value/rule/evidence triples. The tier never constructs a ``Device``; the kernel
is imported inside ``_train``, never here.
"""
import numpy as np

from statools._clustering import ari as _ari
from statools.errors import ToolError
from statools.prep import normalise
from statools.stax import (
    _build_graph,
    _params_record,
    _prepare,
    _read_input,
    _score_labels,
    _smooth,
    _truth_mask,
)

GRID = np.array([[i, j] for i in range(3) for j in range(3)], np.float64)


# ------------------------------------------------------------------- ARI
def test_ari_is_one_for_identical_and_permuted_partitions():
    a = np.array([0, 0, 1, 1, 2, 2])
    assert _ari(a, a) == 1.0
    assert _ari(a, np.array([2, 2, 1, 1, 0, 0])) == 1.0
    # Two identical one-class partitions are sklearn's 1.0, not 0/0.
    assert _ari(np.zeros(4, int), np.zeros(4, int)) == 1.0


def test_ari_is_zero_for_one_class_against_two_and_negative_for_independence():
    assert _ari(np.zeros(4, int), np.array([0, 0, 1, 1])) == 0.0
    # A 2x2 checkerboard: C = 0, E = 4/6, max = 2 -> (0 - 2/3) / (4/3) = -0.5.
    assert abs(_ari(np.array([0, 0, 1, 1]),
                    np.array([0, 1, 0, 1])) + 0.5) < 1e-12


def test_ari_is_permutation_invariant_and_string_safe():
    a = np.array(["a", "a", "b", "b", "c", "c"])
    b = np.array(["x", "x", "y", "y", "z", "z"])
    assert _ari(a, b) == 1.0
    assert _ari(a, np.array(["x", "y", "x", "y", "z", "z"])) < 1.0


def test_ari_matches_sklearn_when_it_is_installed():
    try:
        from sklearn.metrics import adjusted_rand_score
    except ImportError:
        return  # optional; the formula is what the package ships
    rng = np.random.RandomState(3)
    for _ in range(10):
        x = rng.randint(0, 4, 40)
        y = rng.randint(0, 5, 40)
        assert abs(_ari(x, y) - adjusted_rand_score(x, y)) < 1e-12


# --------------------------------------------------------------- truth
def test_truth_mask_removes_blank_and_nonfinite_labels():
    assert _truth_mask(np.array(["", "A", "nan", "B", "NA"])).tolist() == [
        False, True, False, True, False]
    assert _truth_mask(np.array([1.0, np.nan, 2.0])).tolist() == [
        True, False, True]


def test_both_the_raw_and_the_smoothed_ari_are_reported():
    truth = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
    raw = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    # The smoothing fixes a boundary spot: raw is not perfect, smoothed is.
    raw_bad = np.array([0, 0, 1, 0, 1, 1, 1, 1])
    got = _score_labels(raw_bad, raw, truth)
    assert got["truth"] == "supplied"
    assert got["n_scored"] == 8 and got["n_truth_classes"] == 2
    assert got["raw"] < 1.0 and got["smoothed"] == 1.0


def test_a_blank_truth_label_is_not_scored_but_still_occupies_its_row():
    truth = np.array(["A", "", "A", "B", "B"])
    got = _score_labels(np.array([0, 0, 0, 1, 1]),
                        np.array([0, 0, 0, 1, 1]), truth)
    assert got["n_scored"] == 4


def test_no_truth_is_reported_as_absent_not_as_a_number():
    got = _score_labels(np.array([0, 0]), np.array([0, 0]), None)
    assert got["raw"] is None and got["smoothed"] is None
    assert "no truth labels" in got["note"]


def test_one_truth_class_has_no_defined_ari():
    got = _score_labels(np.array([0, 0, 0]), np.array([0, 0, 0]),
                        np.array(["A", "A", "A"]))
    assert got["raw"] is None and got["smoothed"] is None
    assert "fewer than two" in got["note"]


# ---------------------------------------------------------------- graph
def test_graph_adds_self_loops_and_reports_the_median_degree():
    src, dst, degree, median_degree = _build_graph(GRID, 1.0)
    assert degree.tolist() == [2, 3, 2, 3, 4, 3, 2, 3, 2]
    assert median_degree == 3.0
    assert src.size == 24 + 9
    assert src[-9:].tolist() == list(range(9))
    assert dst[-9:].tolist() == list(range(9))
    assert np.array_equal(degree, np.bincount(src[:-9], minlength=9))


def test_a_sparse_radius_is_refused_with_a_measured_retry():
    try:
        _build_graph(GRID, 0.4)
    except ToolError as exc:
        assert exc.code == "empty_graph"
        assert "admissible window is [2, 30]" in exc.message
        retry = exc.retry_with["radius"]
    else:
        raise AssertionError("a radius with no edges should be refused")
    # 0.4 * sqrt(6 / 0.25) = 1.96 -> 2, and radius 2 lands in the window.
    assert retry == 2
    src, _, _, median = _build_graph(GRID, retry)
    assert 2 <= median <= 30 and src.size > 0


def test_coincident_spots_cannot_even_be_refused_with_a_radius():
    try:
        _build_graph(np.zeros((100, 2)), 1.0)
    except ToolError as exc:
        assert exc.code == "empty_graph"
        assert "coincide" in exc.message
    else:
        raise AssertionError("coincident coordinates should be refused")


# ---------------------------------------------------------------- prep
def test_stax_normalises_the_whole_matrix_then_subsets():
    # process_adata ranks the HVGs on counts and *then* normalises the whole
    # matrix and subsets it; normalising the subset first is a different matrix
    # with a plausible shape (the 0.4394 row came from that, among four other
    # protocol differences).
    from statools.prep import select_hvg

    rng = np.random.RandomState(0)
    x = rng.poisson(1.5, size=(40, 60)).astype(np.float32)
    x[0] *= 8.0  # uneven library sizes, so the two orders differ
    idx = select_hvg(x, 20, "seurat")
    matrix, got_idx = _prepare(x, 20, "seurat")
    assert np.array_equal(got_idx, idx)
    assert np.allclose(matrix, normalise(x)[:, idx])
    assert not np.allclose(matrix, normalise(x[:, idx])), (
        "the two orders are the same matrix here, so this test cannot tell "
        "them apart -- pick an input with uneven library sizes")


def test_prepare_clamps_to_the_gene_count_and_refuses_one_gene():
    rng = np.random.RandomState(1)
    x = rng.poisson(2.0, size=(120, 30)).astype(np.float32)
    matrix, idx = _prepare(x, 500, "seurat")
    assert idx.size == 30 and matrix.shape == (120, 30)
    try:
        _prepare(x[:, :1], 10, "seurat")
    except ToolError as exc:
        assert exc.code == "too_few_hvgs"
    else:
        raise AssertionError("one gene should be refused")


# ---------------------------------------------------------------- input
class _FakeAnnData:
    """The three attributes the duck-typed contract names, and nothing more."""

    def __init__(self, x, coords, obs=None, spatial_key="spatial"):
        self.X = x
        self.obs = {} if obs is None else obs
        self.obsm = {spatial_key: coords} if coords is not None \
            else {"x": x[:, :2]}
        self.layers = {}
        self.uns = {}
        self.n_vars = x.shape[1]
        self.var_names = np.array([f"g{i}" for i in range(x.shape[1])])


def _arrays(n=120, g=30, seed=0):
    rng = np.random.RandomState(seed)
    x = rng.poisson(2.0, size=(n, g)).astype(np.float32)
    coords = rng.uniform(0.0, 1000.0, size=(n, 2))
    return x, coords


def test_dict_form_returns_the_arrays_names_and_truth():
    x, coords = _arrays()
    truth = np.array(["A", "B"] * 60)
    got = _read_input({"x": x, "coords": coords,
                       "genes": [f"g{i}" for i in range(30)],
                       "truth": truth}, "spatial", None)
    xo, co, target, n_vars, names, truth_out = got
    assert target is None and xo.shape == (120, 30) and co.shape == (120, 2)
    assert n_vars == 30 and names[0] == "g0"
    assert np.array_equal(truth_out, truth)


def test_anndata_like_form_is_written_in_place_and_reads_its_own_truth():
    x, coords = _arrays()
    ad = _FakeAnnData(x, coords, obs={"layer": np.array(["A", "B"] * 60)})
    xo, co, target, n_vars, names, truth = _read_input(ad, "spatial", "layer")
    assert xo.shape == (120, 30) and co.shape == (120, 2)
    assert target is ad and n_vars == 30 and names[0] == "g0"
    assert truth.tolist() == ["A", "B"] * 60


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


def test_a_missing_truth_key_is_a_labels_failure():
    x, coords = _arrays()
    ad = _FakeAnnData(x, coords, obs={})
    try:
        _read_input(ad, "spatial", "layer")
    except ToolError as exc:
        assert exc.code == "missing_labels_key"
    else:
        raise AssertionError("a missing truth column was accepted")


def test_a_three_dimensional_frame_is_refused_not_truncated():
    x, coords = _arrays()
    three = np.column_stack([coords, np.zeros(120)])
    try:
        _read_input({"x": x, "coords": three}, "spatial", None)
    except ToolError as exc:
        assert exc.code == "invalid_data_type"
        assert "2-D" in (exc.message + exc.fix)
    else:
        raise AssertionError("a 3-column frame should not be silently cut")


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

    bad = x.copy()
    bad[0, 0] = np.nan
    try:
        _read_input({"x": bad, "coords": coords}, "spatial", None)
    except ToolError as exc:
        assert exc.code == "invalid_data_type"
    else:
        raise AssertionError("NaN counts should be refused")

    try:
        _read_input({"x": x, "coords": coords,
                     "genes": ["g0", "g1"]}, "spatial", None)
    except ToolError as exc:
        assert exc.code == "invalid_data_type"
        assert "gene names" in exc.message
    else:
        raise AssertionError("a short gene list should be refused")


# ---------------------------------------------------------------- smoothing
# A vote can tie in two ways. When the tied labels' nearest occurrences sit at
# *different* distances the nearer neighbour wins -- upstream's
# max(neigh, key=neigh.count) over a distance-ordered neighbour list -- and the
# result is well defined. When they also sit at *equal* distances the neighbour
# order itself is the k-NN tie-breaking (numpy argpartition here, sklearn
# upstream), so a spot's label is environment-dependent; never assert an exact
# output on that case. The exact tests below therefore use strict majorities,
# or ties whose distances differ.
def test_smoothing_relabels_an_isolated_spot():
    # The lone 1 at index 3 has the two nearest 0s as its whole neighbour set,
    # so its vote is a strict 2-0 and cannot tie. The spacing is also chosen so
    # no spot's k-th and (k+1)-th distances are equal, making every neighbour
    # set unique -- on an evenly spaced line the spots beside the lone label
    # would each split 1-1 against a same-distance 0, the undefined case above.
    coords = np.array([[0.0], [1.0], [2.0], [3.4], [4.9], [5.9], [6.9]])
    labels = np.array([0, 0, 0, 1, 0, 0, 0])
    out, changed = _smooth(labels, coords, 2)
    assert out.tolist() == [0] * 7
    assert changed == 1


def test_smoothing_leaves_a_spatially_consistent_partition_alone():
    coords = np.array([[0.0], [1.0], [2.0], [10.0], [11.0], [12.0]])
    labels = np.array([0, 0, 0, 1, 1, 1])
    out, changed = _smooth(labels, coords, 2)
    assert out.tolist() == labels.tolist()
    assert changed == 0


def test_a_count_tie_goes_to_the_nearer_neighbour():
    # Spot 0's two neighbours are label 1 at distance 1 and label 0 at 2.5;
    # the counts tie 1-1 and the nearer label wins, which is upstream's
    # max(neigh, key=neigh.count) on a neighbour list in distance order.
    coords = np.array([[0.0], [1.0], [2.5], [4.0]])
    labels = np.array([0, 1, 0, 0])
    out, _changed = _smooth(labels, coords, 2)
    assert out[0] == 1


def test_a_two_two_count_tie_also_goes_to_the_nearer_neighbour():
    # Spot 0's four neighbours are 1, 0, 1, 0 at distances 1, 2.1, 3.3, 4.6.
    # The vote ties 2-2; the nearest label (1) is the first in neighbour order
    # to reach the maximum count, so it wins. Every distance is distinct, so
    # this is the well-defined counterpart of the equal-distance case above.
    coords = np.array([[0.0], [1.0], [2.1], [3.3], [4.6]])
    labels = np.array([0, 1, 0, 1, 0])
    out, _changed = _smooth(labels, coords, 4)
    assert out[0] == 1


def test_smoothing_preserves_label_ids_and_handles_a_radius_past_n():
    # Uneven spacing, so each spot's single neighbour is strictly nearer than
    # the other group and the one-neighbour vote has no distance tie.
    coords = np.array([[0.0], [1.0], [3.0], [4.0]])
    out, changed = _smooth(np.array([5, 5, 7, 7]), coords, 1)
    assert out.tolist() == [5, 5, 7, 7] and changed == 0
    # A radius past n-1 sees the whole slice, so the global majority wins.
    out, changed = _smooth(np.array([5, 5, 5, 7]), coords, 10)
    assert out.tolist() == [5, 5, 5, 5] and changed == 1


def test_smoothing_matches_the_drivers_sklearn_rule_on_distinct_distances():
    """Two implementations of the same rule: ours and the L2 driver's.

    On random coordinates no two distances tie, so the k nearest and their
    order are unique and the two must agree exactly. (On a lattice, exact
    ties can order the two differently -- the documented caveat.)
    """
    try:
        from sklearn.neighbors import NearestNeighbors
    except ImportError:
        return

    rng = np.random.RandomState(5)
    coords = rng.uniform(0.0, 1000.0, size=(200, 2))
    # A spatially autocorrelated partition, so the majority vote does something.
    labels = (coords[:, 0] > 500.0).astype(np.int64)
    labels[rng.rand(200) < 0.1] ^= 1

    n, k = 200, 10
    index = NearestNeighbors(n_neighbors=k + 1).fit(coords).kneighbors(
        coords, return_distance=False)
    codes, inv = np.unique(labels, return_inverse=True)
    neigh = inv[index[:, 1:]]
    counts = np.zeros((n, codes.size), dtype=np.int32)
    np.add.at(counts, (np.repeat(np.arange(n), k), neigh.ravel()), 1)
    rows = np.arange(n)
    best = counts[rows[:, None], neigh] == counts.max(axis=1)[:, None]
    want = codes[neigh[rows, best.argmax(axis=1)]]

    got, _changed = _smooth(labels, coords, k)
    assert np.array_equal(got, want)


# ---------------------------------------------------------------- record
def _params(**over):
    base = {
        "spatial_key": "spatial", "n_domains": 7, "radius_used": 150,
        "graph_stats": {"edges": 952, "median_degree": 8.0},
        "tracers": {"recon_first": 3201.28, "recon_last": 3150.12,
                    "kl_first": 5e7, "kl_last": 469.85},
        "n_epochs": 300, "n_hvg": 5000, "hvg_flavor": "seurat_v3",
        "selected_hvgs": 4871, "seed": 0, "cluster_engine": "mclust_eee",
        "smooth_radius": 50, "changed": 12,
    }
    base.update(over)
    return _params_record(**base)


def test_params_record_keeps_the_defaults_and_their_evidence():
    p = _params()
    assert p["radius"] == {
        "value": 150,
        "rule": "the tutorial's rad_cutoff=150 on Visium pixels "
                "(tools/run_l2_stax.py)",
        "evidence": {"edges": 952, "median_degree": 8.0}}
    assert p["n_domains"] == {
        "value": 7,
        "rule": "the tutorial's count on its seven-domain sections; it uses "
                "five on 151669-151672"}
    assert p["n_epochs"]["value"] == 300
    assert "tools/run_l2_stax.py" in p["n_epochs"]["rule"]
    assert p["n_epochs"]["evidence"]["recon_loss_last"] == 3150.12
    assert p["n_hvg"]["evidence"] == {"selected": 4871}
    assert p["seed"]["rule"].startswith("the tutorial's random_seed=0")
    assert p["smooth_radius"]["value"] == 50
    assert p["smooth_radius"]["rule"].startswith("Python 50-neighbour")
    assert p["smooth_radius"]["evidence"] == {"labels_changed": 12}
    assert p["cluster"]["value"] == "mclust_eee"
    assert p["model"]["value"]["multiple"] == 8
    assert p["model"]["value"]["latent"] == 16


def test_params_record_marks_caller_values_as_the_callers():
    p = _params(n_domains=5, radius_used=200, n_epochs=60, seed=7,
                hvg_flavor="seurat", smooth_radius=10)
    assert p["n_domains"]["rule"] == "caller"
    assert p["radius"]["rule"] == "caller"
    assert p["n_epochs"]["rule"] == "caller"
    assert p["seed"]["rule"] == "caller"
    assert p["hvg_flavor"]["rule"] == "caller"
    assert p["smooth_radius"]["rule"] == "caller"


def test_the_record_carries_no_verdict_anywhere():
    def walk(obj):
        if isinstance(obj, dict):
            assert "verdict" not in obj and "passed" not in obj, obj
            for value in obj.values():
                walk(value)
        elif isinstance(obj, list):
            for value in obj:
                walk(value)

    walk(_params())


def test_the_entry_point_is_registered_with_the_l2_defaults():
    from statools._registry import TOOLS, schema

    assert "stax" in TOOLS
    params = {p["name"]: p for p in schema("stax")["params"]}
    assert params["n_domains"]["default"] == 7
    assert params["radius"]["default"] == 150
    assert params["n_epochs"]["default"] == 300
    assert params["n_hvg"]["default"] == 5000
    assert params["hvg_flavor"]["default"] == "seurat_v3"
    assert params["seed"]["default"] == 0
    assert params["cluster"]["default"] == "mclust_eee"
    assert params["smooth_radius"]["default"] == 50
    assert params["radius"]["basis"]["kind"] == "claim"
    assert params["n_domains"]["basis"]["kind"] == "claim"
    assert params["smooth_radius"]["basis"]["kind"] == "claim"
