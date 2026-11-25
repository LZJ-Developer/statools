"""The host side of the staligner entry point; no device, no data files.

The epoch and the triplet kernel are held against their references by
``tests/check_staligner.py`` and ``tests/check_mnn.py``. What this file checks
is the host arithmetic that decides what those kernels ever see: the input
contract and its section column, the per-section feature intersection, the
per-section radius graph and its offsets, the schedule refusals, and the run
record's shape (values, rules, evidence, no verdict).

The refusals that happen before training are exercised through the public
function: ``_read_input`` -> ``_prepare`` -> ``_build_section_graphs`` all run
on the host, so a single-section input or an unusable radius is refused without
a card. Anything that needs a trained latent is left to the API check.
"""
import inspect

import numpy as np

from statools._registry import schema
from statools.errors import ToolError
from statools.staligner import (
    MARGIN,
    N_HVG,
    PRETRAIN_EPOCHS,
    RADIUS,
    REBUILD_EVERY,
    StalignerResult,
    _build_graph,
    _build_section_graphs,
    _params_record,
    _prepare,
    _read_input,
    _record_of,
    _resolve_radius,
    _sections,
    _validate_schedule,
    staligner,
)

GRID = np.array([[i, j] for i in range(3) for j in range(3)], np.float64)


def _grid(side=12, rows=10, spacing=10.0, offset=(0.0, 0.0)):
    """A regular lattice, row-major, with ``spacing`` between neighbours."""
    pts = np.array([[spacing * (i % side), spacing * (i // side)]
                    for i in range(side * rows)], np.float64)
    return pts + np.asarray(offset, np.float64)


def _two_sections(n_genes=300, n=120):
    """Two lattices, one offset, one expression block; no device needed."""
    rng = np.random.RandomState(0)
    coords = np.vstack([_grid(), _grid(offset=(0.0, 300.0))])
    slices = np.array(["A"] * n + ["B"] * n)
    x = rng.poisson(2.0, size=(2 * n, n_genes)).astype(np.float32)
    x[:, :30] += np.repeat([0.0, 1.0], n)[:, None] * 3.0
    return x, coords, slices


class Fake:
    """Only the attributes the contract names; no anndata import."""

    def __init__(self, x, coords, slices, key="slice"):
        self.X = x
        self.obs = {key: np.asarray(slices)}
        self.obsm = {"spatial": coords}
        self.layers = {}
        self.uns = {}
        self.n_vars = int(x.shape[1])
        self.var_names = np.array([f"g{i}" for i in range(x.shape[1])])
        self.obs_names = np.array([f"s{i}" for i in range(x.shape[0])])


# ------------------------------------------------------------------ sections
def test_sections_keep_first_appearance_order():
    # The tutorial orders sections as it concatenated them (pandas' unique());
    # the graph offsets and the summary must follow the input, not sorted order.
    assert _sections(np.array(["B", "A", "B", "C"])) == ["B", "A", "C"]


# -------------------------------------------------------------------- input
def test_dict_form_reads_slices_and_synthesises_names():
    x, coords, slices = _two_sections()
    got_x, got_coords, got_slices, names, target = _read_input(
        {"x": x, "coords": coords, "slices": slices}, "spatial", "slice")
    assert target is None
    assert got_x.shape == x.shape and got_coords.shape == coords.shape
    assert got_slices.tolist() == slices.tolist()
    # The MNN dictionaries are keyed by spot name; without one, row ids are
    # unique across the concatenated matrix and stand in.
    assert names[:2] == ["0", "1"] and names[-1] == str(x.shape[0] - 1)


def test_dict_form_accepts_the_slice_key_as_its_key():
    x, coords, slices = _two_sections()
    _, _, got, _, _ = _read_input(
        {"x": x, "coords": coords, "slice": slices}, "spatial", "slice")
    assert got.tolist() == slices.tolist()


def test_object_form_reads_the_slice_column_and_returns_the_object():
    x, coords, slices = _two_sections()
    adata = Fake(x, coords, slices)
    _, _, got, names, target = _read_input(adata, "spatial", "slice")
    assert target is adata
    assert got.tolist() == slices.tolist()
    assert names[:2] == ["s0", "s1"]


def test_a_missing_slice_column_is_a_labels_failure():
    x, coords, _ = _two_sections()
    adata = Fake(x, coords, np.array(["A"] * 120 + ["B"] * 120))
    adata.obs = {}
    try:
        _read_input(adata, "spatial", "slice")
    except ToolError as exc:
        assert exc.code == "missing_labels_key", exc.code
        assert "slice" in exc.fix
    else:
        raise AssertionError("an object with no slice column was accepted")


def test_a_missing_spatial_key_names_the_keys_that_exist():
    x, coords, slices = _two_sections()
    adata = Fake(x, coords, slices)
    adata.obsm = {"other": coords}
    try:
        _read_input(adata, "spatial", "slice")
    except ToolError as exc:
        assert exc.code == "missing_spatial", exc.code
        assert exc.retry_with == {"spatial_key": "other"}, exc.retry_with
    else:
        raise AssertionError("an object with no spatial key was accepted")


def test_malformed_inputs_get_their_own_codes():
    x, coords, slices = _two_sections()

    def refused(payload, code):
        try:
            _read_input(payload, "spatial", "slice")
        except ToolError as exc:
            assert exc.code == code, (exc.code, exc.message)
        else:
            raise AssertionError(f"{code} expected, nothing raised")

    refused({"x": x, "slices": slices}, "missing_spatial")
    refused({"x": x, "coords": coords}, "missing_labels_key")
    refused({"x": x[:50], "coords": coords[:50],
             "slices": slices[:50]}, "too_few_spots")
    bad = x.copy()
    bad[0, 0] = np.nan
    refused({"x": bad, "coords": coords, "slices": slices},
            "invalid_data_type")
    negative = x.copy()
    negative[0, 0] = -1.0
    refused({"x": negative, "coords": coords, "slices": slices},
            "invalid_data_type")
    refused({"x": x, "coords": np.dstack([coords, coords]), "slices": slices},
            "invalid_data_type")
    refused({"x": x, "coords": coords, "slices": slices[:10]},
            "invalid_data_type")
    refused({"x": x, "coords": coords, "slices": slices,
             "genes": np.array(["g"] * 3)}, "invalid_data_type")


# -------------------------------------------------------------------- prep
def test_prepare_intersects_the_sections_hvg_lists():
    x, _coords, slices = _two_sections(n_genes=300)
    matrix, idx, per_section = _prepare(x, slices, 100, "seurat")
    assert per_section == {"A": 100, "B": 100}, per_section
    # The two sections' rankings need not agree, so the shared block is at
    # most 100 columns and is what the model sees.
    assert 2 <= idx.size <= 100
    # The tutorial selects on raw counts, subsets, then normalises: the size
    # factor is the shared block's total. Normalising the full matrix first is
    # a different matrix, because it divides by each spot's whole library.
    from statools.prep import normalise

    assert np.allclose(matrix, normalise(x[:, idx]))
    assert not np.allclose(matrix, normalise(x)[:, idx])


def test_prepare_refuses_disjoint_hvg_lists():
    # Two sections whose variance sits on disjoint gene blocks: each 500-gene
    # list is inside its own block and the intersection is empty. No device is
    # touched because the refusal happens before the graph.
    rng = np.random.RandomState(1)
    n, g = 60, 1200
    x = rng.poisson(1.0, size=(2 * n, g)).astype(np.float32)
    x[:n, :600] *= 40.0
    x[n:, 600:] *= 40.0
    slices = np.array(["A"] * n + ["B"] * n)
    try:
        _prepare(x, slices, 500, "seurat")
    except ToolError as exc:
        assert exc.code == "too_few_shared_genes", exc.code
        assert "per section" in exc.message
    else:
        raise AssertionError("disjoint HVG lists were accepted")


# ------------------------------------------------------------------- graph
def test_resolve_radius_is_twice_the_spacing_and_keeps_the_measurement():
    coords = np.array([[0.0, 0.0], [0.0, 3.0], [0.0, 10.0], [0.0, 11.0]])
    radius, p50 = _resolve_radius(coords, None)
    assert (radius, p50) == (4, 2.0)          # round(2 * 2.0)
    assert _resolve_radius(coords, 5.7) == (5, None)
    assert _resolve_radius(coords, 0) == (1, None)


def test_graph_adds_self_loops_and_reports_the_median_degree():
    src, _, degree, median_degree = _build_graph(GRID, 1.0)
    assert degree.tolist() == [2, 3, 2, 3, 4, 3, 2, 3, 2]
    assert median_degree == 3.0
    assert src.size == 24 + 9
    assert src[-9:].tolist() == list(range(9))
    assert np.array_equal(degree, np.bincount(src[:-9], minlength=9))


def test_a_sparse_radius_is_refused_with_a_measured_retry():
    # Every candidate retry is verified by rebuilding the graph, on two
    # different point sets: a 3x3 grid and a 12x10 lattice.
    from statools._graph import radius_edges

    for coords in (GRID, _grid()):
        try:
            _build_graph(coords, 0.4 if coords is GRID else 1.0)
        except ToolError as exc:
            assert exc.code == "empty_graph", exc.code
            assert "admissible window" in exc.message
            retry = exc.retry_with["radius"]
        else:
            raise AssertionError("a radius with no edges should be refused")
        src, _, _ = radius_edges(coords, retry)
        assert 2 <= float(np.median(np.bincount(src,
                                                minlength=len(coords)))) <= 30


def test_section_graphs_are_block_diagonal_and_offset():
    _, coords, slices = _two_sections()
    src, dst, stats = _build_section_graphs(coords, slices, 20)
    n_a = int((slices == "A").sum())
    n = coords.shape[0]
    assert set(stats) == {"A", "B"}
    # No edge crosses sections: every endpoint belongs to one section's block.
    assert ((src < n_a) == (dst < n_a)).all()
    assert src.max() < n and dst.max() < n
    # The second block is offset by the first section's size, so its indices
    # point at rows 120.. in the concatenated matrix, not at 0...
    assert (src < n_a).any() and (src >= n_a).any()
    assert src[src >= n_a].min() >= n_a
    assert stats["A"]["edges"] == stats["B"]["edges"]
    for s in stats.values():
        assert 2 <= s["median_degree"] <= 30
    # radius=None derives ~2x each section's spacing (10 px here) per section.
    _, _, derived = _build_section_graphs(coords, slices, None)
    assert derived["A"]["radius"] == derived["B"]["radius"] == 20
    assert derived["A"]["nn_p50"] == 10.0


def test_interleaved_sections_keep_their_own_rows():
    # Sections need not arrive as contiguous blocks: a caller may concatenate
    # in any order. The graph must then point at the rows each section really
    # occupies -- an offset by section size would connect A to B's rows.
    _, coords, slices = _two_sections()
    order = np.arange(len(slices))
    order = order.reshape(2, -1).T.ravel()          # A, B, A, B, ...
    coords_i, slices_i = coords[order], slices[order]
    src, dst, _ = _build_section_graphs(coords_i, slices_i, 20)
    is_a = slices_i == "A"
    # An edge whose endpoints sit in different sections would be a defect.
    assert (is_a[src] == is_a[dst]).all()
    # And every index is a real row of the interleaved matrix.
    assert src.max() < len(slices_i) and dst.max() < len(slices_i)


# --------------------------------------------------------------- schedule
def test_a_pretrain_that_swallows_training_is_refused():
    try:
        _validate_schedule(1000, 1000, 100, 50)
    except ToolError as exc:
        assert exc.code == "invalid_experiment", exc.code
        assert "triplet phase would never run" in exc.message
        assert exc.retry_with == {"pretrain_epochs": 500}, exc.retry_with
    else:
        raise AssertionError("a no-alignment schedule was accepted")
    _validate_schedule(1000, 500, 100, 50)  # the tutorial's schedule passes


def test_a_zero_rebuild_period_is_refused_before_it_divides():
    for kwargs, key in (
        ({"n_epochs": 10, "pretrain_epochs": 0, "rebuild_every": 0,
          "k_mnn": 5}, "rebuild_every"),
        ({"n_epochs": 10, "pretrain_epochs": 0, "rebuild_every": 5,
          "k_mnn": 0}, "k_mnn"),
    ):
        try:
            _validate_schedule(**kwargs)
        except ToolError as exc:
            assert exc.code == "invalid_experiment", exc.code
            assert key in exc.retry_with, exc.retry_with
        else:
            raise AssertionError(f"{key}=invalid was accepted")


# ------------------------------------------------------ public refusals
def _refused(payload, code, **kwargs):
    try:
        staligner(payload, **kwargs)
    except ToolError as exc:
        assert exc.code == code, (exc.code, exc.message)
        return exc
    raise AssertionError(f"{code} expected, nothing raised")


def test_one_section_is_refused_before_any_device_work():
    x, coords, _ = _two_sections()
    _refused({"x": x, "coords": coords, "slices": ["A"] * x.shape[0]},
             "invalid_experiment", n_epochs=10, pretrain_epochs=0,
             n_hvg=500, hvg_flavor="seurat", radius=20, k_mnn=5,
             cluster=lambda z, k: np.zeros(len(z), int),
             cluster_name="test_zeros")


def test_k_mnn_above_the_smallest_section_carries_the_count_to_retry():
    x, coords, slices = _two_sections()   # 120 spots per section
    exc = _refused({"x": x, "coords": coords, "slices": slices},
                   "too_few_spots", n_epochs=10, pretrain_epochs=0,
                   n_hvg=500, hvg_flavor="seurat", radius=20, k_mnn=121,
                   cluster=lambda z, k: np.zeros(len(z), int),
                   cluster_name="test_zeros")
    assert exc.retry_with == {"k_mnn": 120}, exc.retry_with


def test_the_entry_point_is_registered_with_the_l2_defaults():
    sig = inspect.signature(staligner)
    got = {name: p.default for name, p in sig.parameters.items() if p.default
           is not inspect.Parameter.empty}
    assert got["n_domains"] == 7
    assert got["radius"] == RADIUS == 150
    assert got["n_epochs"] == 1000 and got["pretrain_epochs"] == PRETRAIN_EPOCHS
    assert got["n_hvg"] == N_HVG == 5000
    assert got["hvg_flavor"] == "seurat_v3"
    assert got["k_mnn"] == 50 and got["rebuild_every"] == REBUILD_EVERY
    assert got["margin"] == MARGIN == 1.0
    assert got["seed"] == 42 and got["slice_key"] == "slice"
    assert schema("staligner")["module"] == "statools.staligner"
    assert StalignerResult.__dataclass_fields__.keys() == {
        "embedding", "labels", "slices", "summary", "provenance"}


# ------------------------------------------------------------------ record
def _graph_stats():
    return {
        "A": {"radius": 20, "edges": 1344, "median_degree": 8.0,
              "isolated_spots": 0, "nn_p50": 10.0},
        "B": {"radius": 20, "edges": 1344, "median_degree": 8.0,
              "isolated_spots": 0, "nn_p50": 10.0},
    }


def test_params_record_marks_defaults_and_carries_this_runs_measurement():
    record = _params_record(
        "spatial", "slice", 7, 150, _graph_stats(), 1000, 500, 5000,
        "seurat_v3", 50, 100, 1.0, 42, "mclust_eee", {"A": 5000, "B": 5000},
        1125)
    assert record["radius"] == {
        "value": 150,
        "rule": "the tutorial's fixed rad_cutoff=150 (Tutorial_DLPFC.md:66)",
        "evidence": {"nn_p50": {"A": 10.0, "B": 10.0},
                     "median_degree": {"A": 8.0, "B": 8.0}},
    }, record["radius"]
    assert record["n_domains"] == {
        "value": 7, "rule": "the tutorial's count (comparable to a "
        "published ARI)"}
    assert record["n_hvg"]["evidence"] == {"per_section": {"A": 5000, "B": 5000},
                                           "shared": 1125}
    assert record["k_mnn"]["rule"] == "the tutorial's knn_neigh=50 (Tutorial_DLPFC.md:117)"
    assert record["seed"] == {"value": 42, "rule": "tool default (unchanged)"}
    assert record["cluster"]["rule"] == "tool default (unchanged)"


def test_params_record_marks_caller_values_as_the_callers():
    record = _params_record(
        "spatial", "slice", 5, 30, _graph_stats(), 40, 10, 800, "seurat",
        5, 7, 2.0, 7, "test_mod", {"A": 800, "B": 800}, 400,
        cluster_rule="caller-supplied callable")
    assert record["radius"]["rule"] == "caller"
    assert record["radius"]["value"] == 30
    assert record["n_domains"]["rule"] == "caller"
    assert record["n_epochs"]["rule"] == "caller"
    assert record["pretrain_epochs"]["rule"] == "caller"
    assert record["hvg_flavor"]["rule"] == "caller"
    assert record["k_mnn"]["rule"] == "caller"
    assert record["rebuild_every"]["rule"] == "caller"
    assert record["margin"]["rule"] == "caller"
    assert record["seed"]["rule"] == "caller"
    assert record["cluster"]["rule"] == "caller-supplied callable"


def test_params_record_marks_a_derived_radius_as_derived():
    # radius=None is not a value: each section's radius was measured, and the
    # record must say that rather than store a number nobody typed.
    record = _params_record(
        "spatial", "slice", 7, None, _graph_stats(), 1000, 500, 5000,
        "seurat_v3", 50, 100, 1.0, 42, "mclust_eee", {"A": 5000, "B": 5000},
        1125)
    assert record["radius"]["value"] is None
    assert record["radius"]["rule"] == "2 x median NN spacing, derived per section"
    assert record["radius"]["evidence"]["nn_p50"] == {"A": 10.0, "B": 10.0}


def test_the_record_names_model_inferred_outputs_and_has_no_verdict():
    x, coords, slices = _two_sections()
    n = x.shape[0]
    z = np.zeros((n, 30), np.float32)
    labels = np.zeros(n, np.int64)
    rec = _record_of(
        _params_record("spatial", "slice", 7, 150, _graph_stats(), 1000, 500,
                       5000, "seurat_v3", 50, 100, 1.0, 42, "mclust_eee",
                       {"A": 5000, "B": 5000}, 1125),
        x, coords, slices, z, labels, "test-device")
    assert rec["status"] == "completed"          # a run state, not a verdict
    assert rec["model_inferred"] == ["embedding", "labels"]
    assert rec["determinism"]["class"] == "seed_sensitive"
    assert set(rec["inputs"]) == {"x", "coords", "slices"}
    assert set(rec["outputs"]) == {"embedding", "labels"}

    def walk(node, path="$"):
        if isinstance(node, dict):
            for k, v in node.items():
                low = str(k).lower()
                assert low not in ("verdict", "passed", "pass"), (path, k)
                walk(v, f"{path}.{k}")
        elif isinstance(node, (list, tuple)):
            for i, v in enumerate(node):
                walk(v, f"{path}[{i}]")

    walk(rec)
