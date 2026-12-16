"""The host side of the stadiffuser entry point; no device, no data files.

The kernels are held against their float64 reference by
``tests/check_stadiffuser.py``. What this file checks is the host arithmetic
that decides what they ever see: the input contract (including the 2-D
coordinate precondition and the gene-name width), the radius graph with its
measured retry, the positional-code quantisation against the 1000-row table,
the HG selection order, the sampling schedule, and the record's default/caller
labels. The tier never constructs a ``Device``; the kernels are imported inside
the training functions, never at module import.
"""
import numpy as np

from statools._numeric import pearson_cols
from statools._stadiffuser_input import _build_graph, _prepare, _quantise, _read_input
from statools._stadiffuser_report import _params_record
from statools.errors import ToolError
from statools.kernels.stadiffuser._pipeline import (
    _incoming_csr,
    _neighbor_batches,
    _neighbor_subgraph,
    _sampling_plan,
)
from statools.prep import normalise
from statools.stadiffuser import stadiffuser

GRID = np.array([[i, j] for i in range(3) for j in range(3)], np.float64)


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


# ------------------------------------------------------------------- input
def test_read_input_accepts_the_dict_and_the_duck_typed_object():
    rng = np.random.RandomState(0)
    coords = _grid(12, 10, 100.0)
    x = rng.poisson(2.0, size=(120, 300)).astype(np.float32)
    genes = np.array([f"g{i}" for i in range(300)], object)

    xs, cs, target, n_vars, names = _read_input(
        {"x": x, "coords": coords, "genes": genes}, "spatial")
    assert target is None and n_vars == 300 and names.size == 300
    assert xs.dtype == np.float32 and cs.dtype == np.float64
    assert xs.shape == (120, 300) and cs.shape == (120, 2)

    obj = _Object(x, coords, genes)
    xs2, cs2, target2, n_vars2, names2 = _read_input(obj, "spatial")
    assert target2 is obj and n_vars2 == 300 and names2.size == 300
    assert np.array_equal(xs2, xs) and np.array_equal(cs2, cs)


def test_read_input_refuses_a_missing_spatial_key_and_names_the_retry():
    x = np.ones((120, 300), np.float32)
    try:
        _read_input(_Object(x, np.zeros((120, 2)), None), "spatial_xy")
    except ToolError as exc:
        assert exc.code == "missing_spatial"
        assert "spatial_net" in exc.fix       # says why a precomputed net is not enough
        assert exc.retry_with == {"spatial_key": "spatial"}
    else:
        raise AssertionError("a missing spatial key was accepted")
    try:
        _read_input({"x": x}, "spatial")
    except ToolError as exc:
        assert exc.code == "missing_spatial" and "coords" in exc.fix
    else:
        raise AssertionError("a dict without coordinates was accepted")


def test_read_input_accepts_three_columns_and_refuses_more():
    x = np.ones((120, 300), np.float32)
    coords = np.zeros((120, 3))
    _, cs, _, _, _ = _read_input({"x": x, "coords": coords}, "spatial")
    assert cs.shape == (120, 3) and cs.dtype == np.float64

    try:
        _read_input({"x": x, "coords": np.zeros((120, 4))}, "spatial")
    except ToolError as exc:
        assert exc.code == "invalid_data_type" and "two columns" in exc.fix
    else:
        raise AssertionError("4-D coordinates were accepted")

    try:
        _read_input({"x": x[:60], "coords": coords[:60, :2]}, "spatial")
    except ToolError as exc:
        assert exc.code == "too_few_spots" and "100" in exc.message
    else:
        raise AssertionError("60 spots were accepted")


def test_read_input_refuses_nonfinite_negative_and_misnamed_genes():
    coords = _grid(12, 10, 100.0)
    nonfinite = np.ones((120, 300), np.float32)
    nonfinite[0, 0] = np.nan
    negative = np.ones((120, 300), np.float32)
    negative[0, 0] = -1.0
    for x, needle in ((nonfinite, "NaN"),
                      (negative, "negative")):
        try:
            _read_input({"x": x, "coords": coords}, "spatial")
        except ToolError as exc:
            assert exc.code == "invalid_data_type" and needle in exc.message, \
                (exc.code, exc.message)
        else:
            raise AssertionError(f"a {needle} matrix was accepted")

    try:
        _read_input({"x": np.ones((120, 300), np.float32), "coords": coords,
                     "genes": np.array(["g"] * 299, object)}, "spatial")
    except ToolError as exc:
        assert exc.code == "invalid_data_type" and "one gene name" in exc.fix
    else:
        raise AssertionError("a gene-name width mismatch was accepted")


# ----------------------------------------------------------------- spatial
def test_quantise_subtracts_each_axis_minimum_and_fits_the_table():
    coords = _grid(11, 9, 125.0)              # 0..1250 and 0..1000
    codes, stats = _quantise(coords, 125.0)
    assert codes.min() == 0 and codes.max() == 10
    expected = {"division": 125.0, "max_code": 10, "pos_enc_rows": 1000, "span": 1250.0}
    assert {k: stats[k] for k in expected} == expected
    # Shifting the slice does not change its codes: the shift is per axis.
    shifted, _ = _quantise(coords + np.array([5000.0, -7000.0]), 125.0)
    assert np.array_equal(shifted, codes)


def test_quantise_refuses_a_code_past_the_table_with_a_measured_division():
    coords = np.array([[0.0, 0.0], [1500.0, 0.0]])
    try:
        _quantise(coords, 1.0)
    except ToolError as exc:
        assert exc.code == "coordinate_frame_mismatch"
        assert exc.retry_with == {"division": 2.0}   # ceil(1500 / 999)
    else:
        raise AssertionError("a code past row 999 was accepted")
    codes, _ = _quantise(coords, 2.0)
    assert int(codes.max()) <= 999 and int(codes.max()) == 750

    try:
        _quantise(np.array([[1.0, 1.0], [1.0, 1.0]]), 125.0)
    except ToolError as exc:
        assert exc.code == "coordinate_frame_mismatch" and "extent" in exc.fix
    else:
        raise AssertionError("a collapsed slice was accepted")


def test_quantise_applies_the_z_divisor_to_the_third_axis_only():
    coords = np.array([[0.0, 0.0, 0.0], [1250.0, 1000.0, 5000.0]])
    codes, stats = _quantise(coords, 125.0, z_division=500.0)
    # x/y by 125, z by 500; each axis is shifted by its own minimum.
    assert codes.tolist() == [[0, 0, 0], [10, 8, 10]]
    assert stats["division"] == 125.0 and stats["z_division"] == 500.0
    assert stats["max_code"] == 10 and stats["pos_enc_rows"] == 1000

    # z defaults to the x/y divisor when z_division is absent.
    codes, stats = _quantise(coords, 500.0)
    assert stats["z_division"] == 500.0 and codes[:, 2].tolist() == [0, 10]

    # A z span past the table is reported with its own retry divisor.
    try:
        _quantise(np.array([[0.0, 0.0, 0.0], [10.0, 10.0, 5_000_000.0]]),
                  125.0, z_division=1.0)
    except ToolError as exc:
        assert exc.code == "coordinate_frame_mismatch"
        assert exc.retry_with["z_division"] == 5006.0   # ceil(5e6 / 999)
        assert exc.retry_with["division"] == 125.0      # x/y already fit
    else:
        raise AssertionError("a z code past row 999 was accepted")


# ------------------------------------------------------------------- graph
def test_graph_adds_self_loops_and_reports_the_median_degree():
    src, dst, degree, median_degree = _build_graph(GRID, 1.0)
    assert degree.tolist() == [2, 3, 2, 3, 4, 3, 2, 3, 2]
    assert median_degree == 3.0
    assert src.size == 24 + 9                       # G + I, as upstream
    assert src[-9:].tolist() == list(range(9))
    assert dst[-9:].tolist() == list(range(9))


def test_graph_refuses_an_out_of_window_radius_with_a_measured_retry():
    big = _grid(15, 15, 100.0)
    for coords, radius in ((GRID, 0.4), (big, 1000)):
        try:
            _build_graph(coords, radius)
        except ToolError as exc:
            assert exc.code == "empty_graph", exc.code
            assert "admissible window is [2, 30]" in exc.message
            assert "radius" in exc.fix
            retry = exc.retry_with["radius"]
        else:
            raise AssertionError(
                f"radius {radius} was accepted on a {coords.shape[0]}-spot grid")
        src, _, _, _ = _build_graph(coords, retry)
        med = float(np.median(np.bincount(src[:-coords.shape[0]],
                                          minlength=coords.shape[0])))
        assert 2 <= med <= 30, (radius, retry, med)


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
    # n_hvg above the gene count is clamped, not an error.
    assert _prepare(x, 500, "seurat")[1].size == 60
    try:
        _prepare(np.ones((40, 1), np.float32), 500, "seurat")
    except ToolError as exc:
        assert exc.code == "too_few_hvgs"
    else:
        raise AssertionError("a one-gene matrix was accepted")


# ----------------------------------------------------------------- readout
def test_pearson_is_one_for_a_copy_and_nan_for_a_constant_column():
    rng = np.random.RandomState(0)
    a = rng.randn(30, 5)
    assert np.allclose(pearson_cols(a, a), 1.0)
    b = a.copy()
    b[:, 2] = 7.0                    # zero variance: 0/0 must be NaN
    r = pearson_cols(a, b)
    assert np.isnan(r[2]) and np.allclose(np.delete(r, 2), 1.0)


# ---------------------------------------------------------------- schedule
def test_sampling_plan_is_the_schedulers_own_descending_list():
    ts, prevs = _sampling_plan(10)
    assert ts == [900, 800, 700, 600, 500, 400, 300, 200, 100, 0]
    assert prevs[:2] == [800, 700] and prevs[-1] == -100
    ts, prevs = _sampling_plan(1000)
    assert ts[0] == 999 and ts[-1] == 0 and prevs[0] == 998


# ------------------------------------------------------------------ record
def _record_args(**over):
    """The documented ``_params_record`` arguments, at their defaults."""
    args = {
        "spatial_key": "spatial", "radius": 150,
        "graph_stats": {"edges": 23397, "median_degree": 6.0},
        "division": 125.0, "max_code": 48,
        "n_epochs": 30, "ae_losses": [1.0, 0.5],
        "recon_pearson": {"median": 0.005}, "n_denoise_steps": 100,
        "denoise_losses": [1.3336, 0.2793], "predict_zero": 1.003,
        "n_sampling_steps": 1000, "n_hvg": 3000, "hvg_flavor": "seurat",
        "selected_hvgs": 3000, "seed": 1234, "batch_size": None,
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


def test_params_record_labels_the_defaults_and_the_measurements():
    rec = _params_record(stadiffuser, **_record_args())
    assert rec["radius"]["rule"] == "the tutorial's rad_cutoff=150 on Visium pixels"
    assert rec["radius"]["evidence"] == {"edges": 23397, "median_degree": 6.0}
    assert "tracer budget" in rec["n_epochs"]["rule"]
    assert rec["n_epochs"]["evidence"]["recon_pearson_median"] == 0.005
    assert "measured budget" in rec["n_denoise_steps"]["rule"]
    assert rec["n_denoise_steps"]["evidence"]["predict_zero"] == 1.003
    assert "DDPMScheduler(1000)" in rec["n_sampling_steps"]["rule"]
    assert "125" in rec["division"]["rule"]
    assert rec["division"]["evidence"]["max_code"] == 48
    assert rec["n_hvg"]["rule"] == "tool default (unchanged)"
    assert rec["n_hvg"]["evidence"] == {"selected": 3000}
    assert "RandomState(1234)" in rec["seed"]["rule"]
    assert rec["model"]["value"]["autoencoder"]["hidden"] == [512, 32]
    assert rec["model"]["value"]["denoiser"]["timesteps"] == 1000
    # This tool does not cluster, so no domain count may appear in its record.
    assert "n_domains" not in rec
    _no_verdict(rec)


def test_params_record_says_caller_when_a_value_was_changed():
    rec = _params_record(stadiffuser, **_record_args(radius=200, n_epochs=2000,
                                        n_denoise_steps=7,
                                        n_sampling_steps=50, division=200.0,
                                        seed=7))
    assert rec["radius"]["rule"] == "caller"
    assert rec["n_epochs"]["rule"] == "caller"
    assert rec["n_denoise_steps"]["rule"] == "caller"
    assert rec["n_sampling_steps"]["rule"] == "caller"
    assert rec["division"]["rule"] == "caller"
    assert rec["seed"]["rule"] == "caller"



# ----------------------------------------------------------------- loader
# The graph from the PyG probe: 10 spots in a path with chords, every
# in-degree <= 5, so `num_neighbors=[5, 3]` truncates nothing and
# NeighborLoader's batches are deterministic. Recorded with
# torch_geometric 2.7.0 (+ torch_sparse 0.6.18), shuffle=False.
_LOADER_EDGES = np.array([
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 2, 4, 6],
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 2, 4, 6, 8],
], np.int64)
# n_id and edge_index (local ids) for batch_size=4, in loader order.
_LOADER_BATCHES = [
    ([0, 1, 2, 3, 9, 8], [[4, 0], [0, 1], [1, 2], [0, 2], [2, 3], [5, 4]]),
    ([4, 5, 6, 7, 3, 2, 1, 0],
     [[4, 0], [5, 0], [0, 1], [1, 2], [0, 2], [2, 3], [5, 4], [6, 5],
      [7, 5]]),
    ([8, 9, 7, 6, 5, 4], [[2, 0], [3, 0], [0, 1], [3, 2], [4, 3], [5, 3]]),
]


class _IdentOrder:
    """``rng`` whose seed permutation is the identity, as shuffle=False."""

    def permutation(self, n):
        return np.arange(int(n))


def test_incoming_csr_groups_by_destination_in_edge_order():
    src, dst = _LOADER_EDGES
    indptr, rows = _incoming_csr(src, dst, 10)
    for v in range(10):
        assert list(rows[indptr[v]:indptr[v + 1]]) == list(src[dst == v])


def test_neighbor_batches_match_the_recorded_loader_batches():
    src, dst = _LOADER_EDGES
    batches = _neighbor_batches(src, dst, 10, 4, _IdentOrder())
    assert len(batches) == len(_LOADER_BATCHES)
    for (want_nodes, want_edges), (nodes, gs, gd) in zip(
            _LOADER_BATCHES, batches, strict=True):
        assert nodes.tolist() == want_nodes
        assert list(zip(gs.tolist(), gd.tolist())) == [
            tuple(e) for e in want_edges]


def test_a_high_degree_node_is_capped_at_the_fanout():
    # node 0 has eight in-neighbours; 0 -> 1 -> 2 adds a second hop.
    src = np.array([1, 2, 3, 4, 5, 6, 7, 8, 0, 1], np.int64)
    dst = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 2], np.int64)
    indptr, rows = _incoming_csr(src, dst, 9)
    rng = np.random.RandomState(7)
    nodes, gs, gd = _neighbor_subgraph(indptr, rows, np.array([0]), rng, 9)
    assert nodes[0] == 0
    sources = {int(rows[j]) for j in range(indptr[0], indptr[1])}
    # the seed's hop-1 draw is exactly five of its eight in-neighbours, and
    # those five are the batch's first five added nodes
    first_hop = nodes[1:6].tolist()
    assert len(set(first_hop)) == 5
    assert set(first_hop) <= sources
    # every edge ends at a node in the batch, no edge repeats, and each edge
    # source is a true in-neighbour of its destination
    local = {int(v): i for i, v in enumerate(nodes)}
    assert len(gd) == len(set(zip(gs.tolist(), gd.tolist())))
    for s, d in zip(gs.tolist(), gd.tolist()):
        u, v = int(nodes[s]), int(nodes[d])
        assert u in local and v in local
        assert u in set(src[dst == v])
    # hop 2 visits the seed again, so node 0's edges are the union of the two
    # draws and can exceed five, but never cover more than all eight
    into_seed = [int(nodes[s]) for s, d in zip(gs.tolist(), gd.tolist())
                 if int(nodes[d]) == 0]
    assert 5 <= len(set(into_seed)) <= 8


def test_the_same_seed_repeats_and_another_seed_redraws():
    src, dst = _LOADER_EDGES
    one = _neighbor_batches(src, dst, 10, 4, np.random.RandomState(3))
    two = _neighbor_batches(src, dst, 10, 4, np.random.RandomState(3))
    for (a_n, a_s, a_d), (b_n, b_s, b_d) in zip(one, two, strict=True):
        assert a_n.tolist() == b_n.tolist()
        assert a_s.tolist() == b_s.tolist()
        assert a_d.tolist() == b_d.tolist()
    # Another seed draws another seed permutation, so at least one batch's
    # node list differs.
    three = _neighbor_batches(src, dst, 10, 4, np.random.RandomState(4))
    assert any(a.tolist() != b.tolist()
               for (a, _, _), (b, _, _) in zip(one, three, strict=True))


def test_stadiffuser_training_frame_survives_crops_and_gaps():
    p = np.array([[50., -10., 0.], [175., -10., 10.], [300., -10., 70.]])
    for dim in (2, 3):
        coords = p[:, :dim]
        codes, frame = _quantise(coords, 125., 1.)
        assert frame["origin"] == coords.min(0).tolist()
        for ids in ([2], [1, 2], [2, 0, 1]):
            q, _ = _quantise(coords[ids], 125., 1., frame=frame)
            np.testing.assert_array_equal(q, codes[ids])
    for z in (10, 70):
        q, _ = _quantise(np.column_stack((p[:, :2], np.full(3, z))),
                         125., 1., frame=frame)
        assert q[:, 2].tolist() == [z] * 3
    for bad in (-1, 1000, np.nan, 1e30):
        try:
            _quantise(np.array([[50., -10., bad]]), 125., 1., frame=frame)
        except ToolError as exc:
            assert exc.code == "coordinate_frame_mismatch"
        else:
            raise AssertionError(bad)


def test_stadiffuser_graph_uses_physical_gap():
    xy = _grid(3, 3, 100.)
    for gap in (70., 300.):
        p = np.column_stack((np.tile(xy, (2, 1)), np.repeat([0., gap], 9)))
        src, dst, _, _ = _build_graph(p, 150)
        assert bool(np.any(p[src, 2] != p[dst, 2])) == (gap < 150)


def test_continuous_stadiffuser_training_only_range():
    from statools._stadiffuser_input import encode

    for dim in (2, 3):
        p = np.array([[1., 4., 0.], [2., 4., 1.], [3., 4., 7.]])[:, :dim]
        c, frame = encode(p, 1., None, "continuous")
        assert c.shape == (3, 64) and not c[:, 1::dim].any()
        q, _ = encode(p[1:2], 999., None, "continuous", frame)
        np.testing.assert_array_equal(c[1:2], q)
        if dim == 3:
            np.testing.assert_allclose(q[0, 2], -5/7)


def test_stadiffuser_stream_matches_eager_noise():
    from statools.kernels.stadiffuser._pipeline import _sample

    class Capture:
        def set_x(self, x):
            np.testing.assert_array_equal(x, rng.randn(3, 32).astype("f"))

        def run(self, ts, prevs, zs, **kwargs):
            assert iter(zs) is zs
            for t, z in zip(ts, zs, strict=True):
                if t == 0:
                    assert z is None
                else:
                    np.testing.assert_array_equal(z, rng.randn(96).astype("f"))

        def read(self, name, shape):
            return np.zeros(shape)

    rng = np.random.RandomState(123)
    _sample(Capture(), 3, 123, 1000)
