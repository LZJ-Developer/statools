"""The host side of the stamarker entry point; no device, no data files.

The encoder and classifier kernels are held against their references by
``tests/check_stamarker.py`` and ``tools/torch_diff_stamarker.py``. What this
file checks is the host arithmetic that decides what those kernels ever see:
the input contract, the radius graph, the co-association consensus, the ARI
report that must not hide the members behind the consensus, and the tutorial's
marker cut. The tier never constructs a ``Device``; the kernels are imported
inside the training functions, never here.
"""
import numpy as np

from statools._clustering import ari as _ari
from statools.errors import ToolError
from statools.stamarker import (
    _build_graph,
    _consensus,
    _params_record,
    _read_input,
    _resolve_radius,
    _score_labels,
    _select_markers,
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
    # One class against a balanced two-class split: every pair count is
    # explained by the margins, so the adjusted index is 0.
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


def _ari_case():
    truth = np.array(["A", "A", "A", "B", "B", "B", "C", "C"])
    members = [
        truth.copy(),
        truth.copy(),
        truth.copy(),
        truth.copy(),
        np.array(["A", "A", "B", "B", "B", "B", "C", "C"]),  # one noisy member
    ]
    # The consensus puts two of the A spots with B, so it is not the best member.
    consensus = np.array(["A", "A", "B", "B", "B", "B", "C", "C"])
    return truth, members, consensus


def test_every_member_and_the_consensus_get_their_own_ari():
    truth, members, consensus = _ari_case()
    got = _score_labels(members, consensus, truth, [42, 43, 44, 45, 46])
    assert [row["seed"] for row in got["members"]] == [42, 43, 44, 45, 46]
    assert len(got["members"]) == 5
    assert all(isinstance(row["ari"], float) for row in got["members"])
    assert abs(got["member_mean"]
               - float(np.mean([row["ari"] for row in got["members"]]))) < 1e-12
    assert got["member_min"] <= got["member_mean"] <= got["member_max"]
    assert isinstance(got["consensus"], float)
    assert got["n_scored"] == 8 and got["n_truth_classes"] == 3


def test_a_blank_truth_label_is_not_scored_but_still_occupies_its_row():
    truth, members, consensus = _ari_case()
    blank = truth.astype(object).copy()
    blank[0] = ""
    got = _score_labels(members, consensus, blank, [42] * 5)
    assert got["n_scored"] == 7
    assert len(got["members"]) == 5


def test_no_truth_is_reported_as_absent_not_as_a_number():
    got = _score_labels([], np.array([0, 0]), None, [])
    assert got["members"] is None and got["consensus"] is None
    assert "no truth labels" in got["note"]


def test_one_truth_class_has_no_defined_ari():
    got = _score_labels([np.array([0, 0, 0])], np.array([0, 0, 0]),
                        np.array(["A", "A", "A"]), [42])
    assert got["members"] is None and got["consensus"] is None
    assert "fewer than two" in got["note"]


# ---------------------------------------------------------------- markers
def _marker_case():
    # Domain 0's gene 0 and domain 1's gene 1 are the two high, domain-local
    # signals; the other three genes are flat background.
    sal = np.array([
        [10.0, 0.01, 1.0, 1.0, 1.0],
        [10.0, 0.01, 1.0, 1.0, 1.0],
        [0.01, 10.0, 1.0, 1.0, 1.0],
        [0.01, 10.0, 1.0, 1.0, 1.0],
    ], np.float32)
    return sal, np.array([0, 0, 1, 1]), np.array([5, 6, 7, 8, 9])


def test_the_marker_cut_is_the_log_threshold_and_returns_input_columns():
    sal, labels, gene_idx = _marker_case()
    got = _select_markers(sal, labels, 2, gene_idx, 0.5)
    assert got["0"] == [5]
    assert got["1"] == [6]
    # Domains with no spots still get a key, so a caller can address every d.
    assert _select_markers(sal, labels, 3, gene_idx, 0.5)["2"] == []


def test_a_higher_alpha_is_a_stricter_cut():
    sal, labels, gene_idx = _marker_case()
    assert _select_markers(sal, labels, 2, gene_idx, 0.5)["0"] == [5]
    assert _select_markers(sal, labels, 2, gene_idx, 10.0)["0"] == []


# ---------------------------------------------------------------- graph
def test_resolve_radius_is_twice_the_spacing_and_keeps_the_measurement():
    coords = np.array([[0.0, 0.0], [0.0, 3.0], [0.0, 10.0], [0.0, 11.0]])
    assert _resolve_radius(coords, None) == (4, 2.0)
    assert _resolve_radius(np.array([[0.0], [2000.0]]), None)[0] == 1000
    assert _resolve_radius(coords, 5.7) == (5, None)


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


def test_coincident_spots_are_an_implausible_radius():
    try:
        _resolve_radius(np.zeros((100, 2)), None)
    except ToolError as exc:
        assert exc.code == "implausible_radius"
        assert "coincide" in exc.message
    else:
        raise AssertionError("coincident coordinates should not derive a radius")


# ---------------------------------------------------------------- consensus
def test_one_member_is_its_own_consensus():
    labels = np.array([[1, 1, 0, 0, 2, 2]])
    consensus, agree = _consensus(labels, 3)
    assert consensus.tolist() == labels[0].tolist()
    # nothing to co-associate: building the n x n matrix for a single member
    # is 30 GB at 61,605 spots for a value the caller discards
    assert agree is None


def test_two_identical_members_keep_their_partition():
    try:
        import sklearn  # noqa: F401  (the optional consensus engine)
    except ImportError:
        return
    labels = np.array([[0, 0, 0, 0, 1, 1, 1, 1],
                       [0, 0, 0, 0, 1, 1, 1, 1]])
    consensus, agree = _consensus(labels, 2)
    # the co-association: identical members -> both rows agree entirely
    assert agree.shape == (8, 8)
    assert agree[0, 3] == 1.0 and agree[3, 4] == 0.0
    # Agglomerative label ids are arbitrary; the partition is what it claims.
    assert len(set(consensus[:4].tolist())) == 1
    assert len(set(consensus[4:].tolist())) == 1
    assert consensus[0] != consensus[4]


# ---------------------------------------------------------------- input
class _FakeAnnData:
    """The three attributes the duck-typed contract names, and nothing more."""

    def __init__(self, x, coords, obs=None, spatial_key="spatial"):
        self.X = x
        self.obs = {} if obs is None else obs
        self.obsm = {spatial_key: coords} if coords is not None else {"x": x[:, :2]}
        self.layers = {}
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


# ---------------------------------------------------------------- record
def test_params_record_keeps_the_derived_radius_and_member_seeds():
    p = _params_record("spatial", 7, 5, 400, 3000, "seurat", 274, 137.0036,
                       42, "mclust_eee", 2871, 300, 1.5, "batch")
    assert p["radius"] == {"value": 274, "rule": "2 x median NN spacing",
                           "evidence": {"nn_p50": 137.0036}}
    assert p["n_domains"]["rule"] == ("the tutorial's count "
                                      "(comparable to a published ARI)")
    assert p["n_members"]["value"] == 5
    assert p["member_seeds"]["value"] == [42, 43, 44, 45, 46]
    assert p["n_hvg"]["evidence"]["selected"] == 2871
    assert p["cluster"]["value"] == "mclust_eee"


def test_params_record_marks_caller_values_as_the_callers():
    p = _params_record("spatial", 3, 2, 100, 500, "seurat_v3", 150, None,
                       7, "mclust_eee", 500, 0, 2.0, "class")
    assert p["radius"] == {"value": 150, "rule": "caller"}
    assert p["seed"]["rule"] == "caller"
    assert p["n_epochs"]["rule"] == "caller"
    assert p["hvg_flavor"]["rule"] == "caller"
    assert p["n_marker_epochs"]["rule"] == "caller"


def test_the_marker_loss_rule_names_the_loss_not_the_default():
    # The rule is the loss's identity, so a reader comparing two records can
    # tell the authors' composition from the deviation even though both were
    # the tool's defaults in their respective runs. These are the exact words
    # the acceptance record quotes.
    batch = _params_record("spatial", 7, 5, 400, 3000, "seurat", 274, None,
                           42, "mclust_eee", 2871, 300, 1.5, "batch")
    class_ = _params_record("spatial", 7, 5, 400, 3000, "seurat", 274, None,
                            42, "mclust_eee", 2871, 300, 1.5, "class")
    assert batch["marker_loss"] == {
        "value": "batch",
        "rule": "upstream's batch-axis softmax (the authors' table collapses)"}
    assert class_["marker_loss"] == {
        "value": "class",
        "rule": "class-axis cross-entropy, a deviation that keeps the "
                "classifier from collapsing"}


def test_the_entry_point_refuses_an_unknown_marker_loss_before_any_device():
    from statools.stamarker import stamarker

    x, coords = _arrays()
    try:
        stamarker({"x": x, "coords": coords}, n_domains=2,
                  marker_loss="softmax")
    except ToolError as exc:
        assert exc.code == "invalid_clustering_method"
        assert "marker_loss" in exc.message
        assert "'batch'" in exc.fix and "'class'" in exc.fix
        assert exc.retry_with == {"marker_loss": "batch"}
    else:
        raise AssertionError("an unknown marker loss was accepted")


def test_the_entry_point_is_registered_with_the_l2_defaults():
    from statools._registry import TOOLS, schema

    assert "stamarker" in TOOLS
    params = {p["name"]: p for p in schema("stamarker")["params"]}
    # The tutorial's count, and the record says it is a convention rather
    # than something read off the slice.
    assert params["n_domains"]["default"] == 7
    assert params["n_domains"]["required"] is False
    assert params["n_members"]["default"] == 5
    assert params["n_epochs"]["default"] == 400
    assert params["n_hvg"]["default"] == 3000
    assert params["hvg_flavor"]["default"] == "seurat"
    assert params["cluster"]["default"] == "mclust_eee"
    assert params["marker_alpha"]["default"] == 1.5
    assert params["n_marker_epochs"]["default"] == 300
    # The marker loss is a fork with upstream's side as the default, so the
    # parameter cannot silently change what a run means.
    assert params["marker_loss"]["default"] == "batch"
    assert params["marker_loss"]["enum"] == ["batch", "class"]
    assert params["radius"]["basis"]["kind"] == "scale"
    assert params["n_domains"]["basis"]["kind"] == "claim"


def test_a_3d_section_keeps_its_third_column():
    # The radius graph is Euclidean over whatever columns arrive; slicing to
    # :2 would turn a volume into a flat section and change every neighbour.
    x, coords = _arrays()
    xyz = np.column_stack([coords, np.linspace(0.0, 50.0, len(coords))])
    got = _read_input({"x": x, "coords": xyz}, "spatial", None)
    assert got[1].shape == (len(coords), 3)
    assert np.array_equal(got[1], xyz)
