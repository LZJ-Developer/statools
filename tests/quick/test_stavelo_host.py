"""The host side of the stavelo entry point; no device, no data files.

The kernels are held against their float64 reference by ``tests/check_stavelo``.
What this file checks is the host arithmetic that decides what they ever see:
the two-layer input contract (including the refusal that names the layers), the
shared-count filter, the per-layer median scaling and the Seurat dispersion
selection that scvelo 0.2.5's ``filter_and_normalize`` applies without a
``log1p``, the radius graph with its measured retry, the observed moments -- in
particular that the self-loops stay out of the weight matrix and that a
degenerate target is refused -- the plain neighbourhood mean behind the
smoothness readout, and the record's default/caller labels. The tier never
constructs a ``Device``: the kernel is imported inside ``_train``, never at
module import.
"""
import numpy as np

from statools.errors import ToolError
from statools.prep import normalise
from statools.stavelo import (
    _build_graph,
    _cos_rows,
    _equal_width_bins,
    _integer_valued,
    _moments,
    _neighbour_mean,
    _params_record,
    _prepare,
    _read_input,
    _seurat_dispersion,
    _shared_counts,
    _write,
)

GRID = np.array([[i, j] for i in range(3) for j in range(3)], np.float64)


def _grid(nx, ny, step):
    gx, gy = np.meshgrid(np.arange(nx) * step, np.arange(ny) * step)
    return np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float64)


def _layers(n=120, g=300, seed=0):
    rng = np.random.RandomState(seed)
    s = rng.poisson(2.0, size=(n, g)).astype(np.float32)
    u = rng.poisson(1.5, size=(n, g)).astype(np.float32)
    return s, u


class _Object:
    """Only the three attributes the contract names; no anndata import."""

    def __init__(self, spliced, unspliced, coords, genes=None):
        self.X = np.zeros_like(spliced)
        self.obs = {}
        self.obsm = {"spatial": coords}
        self.layers = {"spliced": spliced, "unspliced": unspliced}
        self.uns = {}
        self.n_vars = int(spliced.shape[1])
        if genes is not None:
            self.var_names = genes


# ------------------------------------------------------------------- input
def test_read_input_accepts_the_dict_and_the_duck_typed_object():
    coords = _grid(12, 10, 100.0)
    s, u = _layers()
    genes = np.array([f"g{i}" for i in range(300)], object)

    s1, u1, c1, target, n_vars, names = _read_input(
        {"spliced": s, "unspliced": u, "coords": coords, "genes": genes},
        "spatial")
    assert target is None and n_vars == 300 and names.size == 300
    assert s1.dtype == np.float32 and u1.dtype == np.float32
    assert c1.dtype == np.float64 and c1.shape == (120, 2)
    assert np.array_equal(s1, s) and np.array_equal(u1, u)

    obj = _Object(s, u, coords, genes)
    s2, u2, c2, target2, n_vars2, names2 = _read_input(obj, "spatial")
    assert target2 is obj and n_vars2 == 300 and names2.size == 300
    assert np.array_equal(s2, s1) and np.array_equal(u2, u)
    assert np.array_equal(c2, c1)
    # the entry never writes to X or to the layers on read
    assert not obj.X.any()


def test_read_input_refuses_missing_layers_and_names_them():
    s, u = _layers()
    coords = _grid(12, 10, 100.0)
    obj = _Object(s, u, coords)
    del obj.layers["unspliced"]
    try:
        _read_input(obj, "spatial")
    except ToolError as exc:
        assert exc.code == "missing_velocity_layers", exc.code
        assert exc.message.startswith("layers has no 'unspliced'"), exc.message
        assert "two inputs are raw counts in layers['spliced']" in exc.message
        assert "no expression-only path" in exc.fix
    else:
        raise AssertionError("an object without the unspliced layer was accepted")

    try:
        _read_input({"spliced": s, "coords": coords}, "spatial")
    except ToolError as exc:
        assert exc.code == "missing_velocity_layers"
        assert "'unspliced'" in exc.message and "spliced" in exc.fix
    else:
        raise AssertionError("a dict without 'unspliced' was accepted")


def test_read_input_refuses_a_missing_spatial_key_and_names_the_retry():
    s, u = _layers()
    obj = _Object(s, u, np.zeros((120, 2)))
    try:
        _read_input(obj, "spatial_xy")
    except ToolError as exc:
        assert exc.code == "missing_spatial"
        assert exc.retry_with == {"spatial_key": "spatial"}
    else:
        raise AssertionError("a missing spatial key was accepted")
    try:
        _read_input({"spliced": s, "unspliced": u}, "spatial")
    except ToolError as exc:
        assert exc.code == "missing_spatial" and "coords" in exc.fix
    else:
        raise AssertionError("a dict without coordinates was accepted")


def test_read_input_refuses_mismatched_layers_and_three_columns():
    s, u = _layers()
    coords = _grid(12, 10, 100.0)
    try:
        _read_input({"spliced": s, "unspliced": u[:, :-1], "coords": coords},
                    "spatial")
    except ToolError as exc:
        assert exc.code == "invalid_data_type" and "one gene axis" in exc.message
    else:
        raise AssertionError("layers of different widths were accepted")

    try:
        _read_input({"spliced": s, "unspliced": u,
                     "coords": np.zeros((120, 3))}, "spatial")
    except ToolError as exc:
        assert exc.code == "invalid_data_type" and "2-D section" in exc.message
    else:
        raise AssertionError("3-D coordinates were silently truncated")

    obj = _Object(s, u, coords)
    obj.n_vars = 299
    try:
        _read_input(obj, "spatial")
    except ToolError as exc:
        assert exc.code == "invalid_data_type" and "misalign" in exc.message
    else:
        raise AssertionError("a layer narrower than n_vars was accepted")


def test_read_input_refuses_too_few_spots_and_bad_layers():
    coords = _grid(10, 9, 100.0)
    s, u = _layers(n=90, g=50)
    try:
        _read_input({"spliced": s, "unspliced": u, "coords": coords[:90]},
                    "spatial")
    except ToolError as exc:
        assert exc.code == "too_few_spots" and "100" in exc.message
    else:
        raise AssertionError("90 spots were accepted")

    s2, u2 = _layers()
    bad = u2.copy()
    bad[0, 0] = np.nan
    neg = u2.copy()
    neg[0, 0] = -1.0
    c2 = _grid(12, 10, 100.0)
    for layer, needle in ((bad, "NaN"), (neg, "negative")):
        try:
            _read_input({"spliced": s2, "unspliced": layer, "coords": c2},
                        "spatial")
        except ToolError as exc:
            assert exc.code == "invalid_data_type" and "unspliced" in exc.message
            assert needle in exc.message
        else:
            raise AssertionError(f"an unspliced layer with {needle} was accepted")

    try:
        _read_input({"spliced": s2, "unspliced": u2, "coords": c2,
                     "genes": np.array(["g"] * 299, object)}, "spatial")
    except ToolError as exc:
        assert exc.code == "invalid_data_type" and "one gene name" in exc.fix
    else:
        raise AssertionError("a gene-name width mismatch was accepted")

    try:
        _read_input([1, 2, 3], "spatial")
    except ToolError as exc:
        assert exc.code == "invalid_data_type"
    else:
        raise AssertionError("a list was accepted as input")


# ------------------------------------------------------------------- prep
def _prep_fixture():
    """8 genes, 150 spots; genes 0 and 1 probe the shared-count rule."""
    rng = np.random.RandomState(1)
    s = rng.poisson(2.0, size=(150, 8)).astype(np.float32)
    u = rng.poisson(2.0, size=(150, 8)).astype(np.float32)
    u[:, 0] = 0.0                             # unspliced never appears
    s[:, 1] = 0.0
    u[:, 1] = 0.0
    s[:10, 1] = 2.0                           # spliced in these spots ...
    u[20:30, 1] = 2.0                         # ... unspliced in those: disjoint
    u[:, 3] = rng.poisson(9.0, size=150)      # the most dispersed gene
    return s, u


def test_prepare_filters_shared_counts_on_the_both_positive_spots():
    s, u = _prep_fixture()
    s_n, u_n, idx, passing = _prepare(s, u, n_hvg=6, min_shared_counts=2)
    # gene 0 has no unspliced count at all; gene 1 is positive in both layers
    # but never in the same spot, so scvelo's intersection sum is 0
    shared = _shared_counts(s, u)
    assert shared[0] == 0 and shared[1] == 0
    assert np.all(shared[2:] >= 2)
    # the old min(spliced.sum, unspliced.sum) rule would have kept gene 1
    assert np.minimum(s.sum(0), u.sum(0))[1] >= 2
    assert passing == 6 and s_n.shape == u_n.shape == (150, 6)
    # `subset=True` keeps input order: the selected genes ascend
    assert idx.tolist() == [2, 3, 4, 5, 6, 7]

    assert _prepare(s, u, n_hvg=500, min_shared_counts=2)[2].size == 6  # clamped


def test_prepare_scales_each_layer_to_its_pre_filter_median_without_log():
    s, u = _prep_fixture()
    s_n, u_n, _idx, _passing = _prepare(s, u, n_hvg=6, min_shared_counts=2)
    keep = np.arange(2, 8)
    pre_s = s.sum(axis=1, dtype=np.float64)
    pre_u = u.sum(axis=1, dtype=np.float64)
    med_s, med_u = np.median(pre_s), np.median(pre_u)
    assert med_s != med_u                 # each layer has its own target

    for got, x, pre, med in ((s_n, s, pre_s, med_s), (u_n, u, pre_u, med_u)):
        # scvelo records the initial size before the gene filter, then divides
        # by initial / median(initial) -- full width, this layer's median
        expected = (x[:, keep] / (pre / med)[:, None]).astype(np.float32)
        assert np.allclose(got, expected, atol=1e-6)
        # not a fixed 1e4, and not log1p: both are different matrices
        assert not np.allclose(got, x[:, keep] / pre[:, None] * 1e4, atol=1e-3)
        assert not np.allclose(got, np.log1p(expected), atol=1e-3)

    # using the spliced layer's median for the unspliced layer is wrong
    wrong_u = (u[:, keep] / (pre_u / med_s)[:, None]).astype(np.float32)
    assert not np.allclose(u_n, wrong_u, atol=1e-3)


def test_seurat_dispersion_logs_the_ratio_and_z_scores_each_bin():
    # 100 spots; two mean-1 genes with different variance, a mean-4 pair, and
    # a zero-variance gene beside each high-variance one
    n = 100
    x = np.stack([
        np.ones(n),                                   # mean 1, var 0
        np.r_[np.zeros(50), np.full(50, 2.0)],        # mean 1, high var
        np.full(n, 4.0),                              # mean 4, var 0
        np.r_[np.full(50, 2.0), np.full(50, 6.0)],    # mean 4, high var
        np.r_[np.zeros(10), np.ones(80), np.full(10, 2.0)],  # mean 1, low var
    ], axis=1)
    selected, cut = _seurat_dispersion(x, 2)
    # log(var/mean) within each mean bin: the two high-variance genes win,
    # the lower-variance gene in the same bin scores negative, and a
    # zero-variance gene (dispersion NaN -> z 0) is left out
    assert np.flatnonzero(selected).tolist() == [1, 3]
    assert abs(cut - 1 / np.sqrt(2)) < 1e-12
    # ties at the cutoff are kept: k=3 also takes both zero-z genes
    assert int(_seurat_dispersion(x, 3)[0].sum()) == 4


def test_equal_width_bins_match_pandas_cut_and_keep_the_minimum():
    values = np.array([0.0, 0.5, 1.0, 2.0])
    # edges linspace(0, 2, 3) = [0, 1, 2]; pandas lowers the first by 0.1% of
    # the range, so the minimum lands in bin 0 instead of outside
    assert _equal_width_bins(values, 2).tolist() == [0, 0, 0, 1]
    # a degenerate range is widened 0.1% on each side
    assert _equal_width_bins(np.full(4, 3.0), 5).tolist() == [2, 2, 2, 2]


def test_prepare_refuses_a_filter_that_leaves_nothing():
    s, u = _prep_fixture()
    try:
        _prepare(s, u, n_hvg=10, min_shared_counts=5000)
    except ToolError as exc:
        assert exc.code == "too_few_hvgs" and "5000" in exc.message
        assert "both layers are positive" in exc.message
        assert exc.retry_with == {"min_shared_counts": 1}
    else:
        raise AssertionError("an empty gene filter was accepted")
    # the retry value produces a usable set; genes 0 and 1 still fail (no
    # unspliced counts, and no spot where both layers are positive)
    _s, _u, idx, passing = _prepare(s, u, n_hvg=10, min_shared_counts=1)
    assert idx.size == passing == 6 and 0 not in idx.tolist()
    assert 1 not in idx.tolist()


def test_integer_valued_is_the_counts_precondition_the_card_names():
    s, _u = _prep_fixture()
    assert _integer_valued(s)
    assert not _integer_valued(s + np.float32(0.5))
    assert _integer_valued(normalise(s)) is False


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
    for coords, radius in ((GRID, 0.4), (big, 1000.0)):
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


# ----------------------------------------------------------------- moments
def _line():
    """Three spots on a line, unit spacing, with the loops upstream adds."""
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    rows = np.array([0, 1, 1, 2, 0, 1, 2], np.uint32)   # 0->1, 1->0, 1->2, 2->1
    cols = np.array([1, 0, 2, 1, 0, 1, 2], np.uint32)
    return coords, rows, cols


def test_moments_are_the_neighbour_mean_minus_the_spot():
    coords, src, dst = _line()
    s = np.array([[2.0, 0.0], [0.0, 2.0], [2.0, 0.0]], np.float32)
    u = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], np.float32)
    ds, du, stats = _moments(s, u, src, dst, coords)
    # all distances are 1, so each row's weights normalise to a plain mean
    assert np.allclose(ds[0], s[1] - s[0])
    assert np.allclose(ds[1], 0.5 * (s[0] + s[2]) - s[1])
    assert np.allclose(ds[2], s[1] - s[2])
    assert np.allclose(du, 0.5 * ds)                 # u is half of s here
    assert stats["n_edges"] == 4                     # the loops are not edges
    assert "self-loops excluded" in stats["weight"]
    assert ds.dtype == np.float32 and ds.shape == (3, 2)


def test_moments_refuse_a_target_that_is_cancellation_noise():
    coords, src, dst = _line()
    flat = np.ones((3, 2), np.float32)               # every spot identical
    try:
        _moments(flat, flat, src, dst, coords)
    except ToolError as exc:
        assert exc.code == "empty_graph" and "cancellation noise" in exc.message
        assert not exc.retry_with                    # nothing to retry with
    else:
        raise AssertionError("a zero derivative target was accepted")

    loops = np.array([0, 1, 2], np.uint32)
    try:
        _moments(flat, flat, loops, loops.copy(), coords)
    except ToolError as exc:
        assert exc.code == "empty_graph" and "only self-loops" in exc.message
    else:
        raise AssertionError("a graph of loops only was accepted")


def test_neighbour_mean_is_the_plain_mean_including_the_spot():
    _coords, src, dst = _line()
    v = np.array([[1.0], [2.0], [4.0]])
    mean = _neighbour_mean(v, src, dst)
    assert np.allclose(mean[0], (v[0] + v[1]) / 2.0)
    assert np.allclose(mean[1], (v[0] + v[1] + v[2]) / 3.0)
    assert np.allclose(mean[2], (v[1] + v[2]) / 2.0)


def test_cos_rows_keeps_every_row_and_clamps_a_zero_one():
    a = np.array([[1.0, 0.0], [0.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])
    b = np.array([[2.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    c = _cos_rows(a, b)
    assert np.allclose(c, [1.0, 0.0, 0.0, -1.0])     # orthogonal and zero -> 0
    assert np.allclose(_cos_rows(a, a)[0], 1.0)


# ------------------------------------------------------------------ record
def _record_args(**over):
    """The documented ``_params_record`` arguments, at their defaults."""
    args = {
        "spatial_key": "spatial", "radius": 150.0,
        "graph_stats": {"edges": 23384, "median_degree": 6.0,
                        "isolated_spots": 0},
        "n_epochs": 1000, "losses": [1.9785, 1.9404],
        "fit": {"cos_ds": 0.660, "cos_du": 0.942, "smooth": 0.618},
        "n_hvg": 1000, "min_shared_counts": 2, "genes_passing": 6441,
        "genes_in": 19954, "selected": 1000, "seed": 1234, "lr": 1e-3,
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
    rec = _params_record(**_record_args())
    assert rec["radius"]["rule"] == "the tutorial's rad_cutoff=150 on Visium pixels"
    assert rec["radius"]["evidence"] == {"edges": 23384, "median_degree": 6.0,
                                         "isolated_spots": 0}
    assert "1000" in rec["n_epochs"]["rule"]
    assert rec["n_epochs"]["evidence"]["cos_ds"] == 0.660
    assert rec["n_epochs"]["evidence"]["loss_last"] == 1.9404
    assert rec["n_hvg"]["rule"] == "tool default (unchanged)"
    assert rec["n_hvg"]["evidence"] == {"requested": 1000, "selected": 1000,
                                        "genes_passing_min_shared": 6441}
    assert "Visium" in rec["min_shared_counts"]["rule"]
    assert rec["min_shared_counts"]["evidence"]["genes_in"] == 19954
    assert "1234" in rec["seed"]["rule"]
    assert "Adam" in rec["lr"]["rule"]
    assert rec["model"]["value"]["hidden"] == [512, 30, 512]
    assert rec["model"]["value"]["loss"] == "cosine"
    # This tool does not cluster, so no domain count may appear in its record.
    assert "n_domains" not in rec
    _no_verdict(rec)


def test_params_record_says_caller_when_a_value_was_changed():
    rec = _params_record(**_record_args(radius=200.0, n_epochs=20, seed=7,
                                        lr=0.01, min_shared_counts=1))
    for name in ("radius", "n_epochs", "seed", "lr", "min_shared_counts"):
        assert rec[name]["rule"] == "caller", name
    # the evidence is still this run's, whatever the value was
    assert rec["radius"]["evidence"]["edges"] == 23384


# ------------------------------------------------------------------- write
def test_write_keeps_the_input_width_and_never_touches_x_or_the_layers():
    s, u = _layers(n=120, g=300)
    coords = _grid(12, 10, 100.0)
    adata = _Object(s, u, coords)
    x_before = adata.X.copy()
    rate = 0.25
    gene_idx = np.arange(100, 300)                   # 200 of 300 genes
    velocity = np.full((120, 200), 0.5, np.float32)
    rates = np.full((120, 600), rate, np.float32)
    latent = np.zeros((120, 30), np.float32)
    summary = {"fit": {"cos_ds": 0.9}}
    provenance = {"tool": "stavelo"}
    _write(adata, velocity, rates, latent, gene_idx, 300, None, summary,
           provenance)

    layer = adata.layers["STAVelo_velocity"]
    assert layer.shape == (120, 300) and layer.dtype == np.float32
    assert int(np.isnan(layer).all(axis=0).sum()) == 100
    assert np.allclose(layer[:, 100:], 0.5)
    assert adata.obsm["STAVelo_rates"].shape == (120, 600)
    assert adata.obsm["STAVelo_latent"].shape == (120, 30)
    assert adata.uns["STAVelo_genes"][:2] == [100, 101]
    assert adata.uns["STAVelo_summary"] is summary
    # `publish` wraps the provenance with the run history (see _state.py).
    assert adata.uns["statools"]["tool"] == provenance["tool"]
    assert np.array_equal(adata.X, x_before)
    assert np.array_equal(adata.layers["spliced"], s)
    assert np.array_equal(adata.layers["unspliced"], u)


def test_write_scatters_a_permutation_instead_of_trusting_column_order():
    """The write must follow ``gene_idx``, not assume column j is gene j.

    Today's ``_prepare`` returns selected genes in input order, but the write's
    contract is ``gene_idx`` and a caller may hand it any order (a ranked
    selection, a subset): a write that assumed "all genes, so keep the columns"
    would put each column on the wrong gene.
    """
    s, u = _layers(n=120, g=6)
    adata = _Object(s, u, _grid(12, 10, 100.0))
    gene_idx = np.array([3, 0, 5, 1, 4, 2], np.intp)   # a permutation of 0..5
    velocity = np.tile(np.arange(6, dtype=np.float32), (120, 1))   # col j = j
    _write(adata, velocity, np.zeros((120, 18), np.float32),
           np.zeros((120, 30), np.float32), gene_idx, 6, None, {}, {})
    layer = adata.layers["STAVelo_velocity"]
    assert not np.isnan(layer).any()
    for column, gene in enumerate(gene_idx):
        assert np.all(layer[:, gene] == float(column)), (column, gene)
    assert adata.uns["STAVelo_genes"] == gene_idx.tolist()
