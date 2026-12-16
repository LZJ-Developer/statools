"""The host side of the stavag entry point; no device, no LightGBM fit.

STAVAG has no WGSL kernel: the whole cost is LightGBM's C++ fits on the host,
and those are held against upstream's own functions by ``tests/check_stavag.py``.
What this file checks is the host arithmetic around the fit, i.e. what the
booster is ever handed and what the caller gets back: the input contract, the
normalise-then-cap preparation order, the complete-linkage cut, the record's
rules and evidence, and the in-place write. Nothing here constructs a device or
fits a tree, so the tier stays seconds long.
"""
import inspect
import math

import numpy as np

from statools import _runrecord as record
from statools import prep
from statools.errors import ToolError
from statools.kernels.stavag import GeneTable, Modules, gene_modules
from statools.stavag import (
    StavagResult,
    _cut_linkage,
    _gene_labels,
    _model_inferred,
    _n_modules_rule,
    _params_record,
    _prepare,
    _read_input,
    _threshold_rule,
    _write,
    stavag,
)


class _FakeAnnData:
    """The three attributes the duck-typed contract names, and nothing more."""

    def __init__(self, x, coords, obs=None, spatial_key="spatial"):
        self.X = x
        self.obs = {} if obs is None else obs
        self.obsm = {spatial_key: coords}
        self.layers = {}
        self.uns = {}
        self.var_names = np.array([f"g{i}" for i in range(x.shape[1])])

    @property
    def n_vars(self):
        return int(self.X.shape[1])


def _arrays(n=120, g=30, seed=0):
    rng = np.random.RandomState(seed)
    x = rng.poisson(2.0, size=(n, g)).astype(np.float32)
    coords = rng.uniform(0.0, 1000.0, size=(n, 2))
    return x, coords


# ---------------------------------------------------------------- input
def test_dict_form_returns_arrays_labels_and_the_dict_as_obs():
    x, coords = _arrays()
    d = {"x": x, "coords": coords, "genes": [f"g{i}" for i in range(30)]}
    xo, co, target, names, obs = _read_input(d, "spatial")
    assert target is None
    assert xo.shape == (120, 30) and co.shape == (120, 2)
    assert names.tolist()[:2] == ["g0", "g1"]
    # A top-level key is the obs column, so {'time': t} needs no wrapper.
    assert obs is d


def test_anndata_like_form_is_returned_whole_and_reads_var_names():
    x, coords = _arrays()
    ad = _FakeAnnData(x, coords, obs={"layer": np.array(["A", "B"] * 60)})
    xo, _co, target, names, obs = _read_input(ad, "spatial")
    assert target is ad and obs is ad.obs
    assert xo.shape == (120, 30) and names[0] == "g0"


def test_a_missing_spatial_key_names_the_keys_that_exist():
    x, coords = _arrays()
    ad = _FakeAnnData(x, coords, spatial_key="other")
    try:
        _read_input(ad, "spatial")
    except ToolError as exc:
        assert exc.code == "missing_spatial"
        assert exc.retry_with == {"spatial_key": "other"}
    else:
        raise AssertionError("a missing obsm key was accepted")


def test_missing_x_or_coords_have_their_own_codes():
    x, coords = _arrays()
    try:
        _read_input({"coords": coords}, "spatial")
    except ToolError as exc:
        assert exc.code == "invalid_data_type"
    else:
        raise AssertionError("a dict with no x was accepted")
    try:
        _read_input({"x": x}, "spatial")
    except ToolError as exc:
        assert exc.code == "missing_spatial"
    else:
        raise AssertionError("a dict with no coords was accepted")
    try:
        _read_input([1, 2, 3], "spatial")
    except ToolError as exc:
        assert exc.code == "invalid_data_type"
    else:
        raise AssertionError("a list was accepted as input")


def test_short_or_malformed_inputs_get_their_own_codes():
    x, coords = _arrays(n=99)
    try:
        _read_input({"x": x, "coords": coords}, "spatial")
    except ToolError as exc:
        assert exc.code == "too_few_spots"
    else:
        raise AssertionError("99 spots should be refused")

    x, coords = _arrays()
    try:
        _read_input({"x": x, "coords": coords[:, :1]}, "spatial")
    except ToolError as exc:
        assert exc.code == "missing_spatial"
    else:
        raise AssertionError("one coordinate column should be refused")

    five = np.column_stack([coords, coords[:, 0], coords[:, 1], coords[:, 0]])
    try:
        _read_input({"x": x, "coords": five}, "spatial")
    except ToolError as exc:
        assert exc.code == "invalid_data_type" and "four axes" in exc.message
    else:
        raise AssertionError("five coordinate columns should be refused")

    bad = x.copy()
    bad[0, 0] = np.nan
    try:
        _read_input({"x": bad, "coords": coords}, "spatial")
    except ToolError as exc:
        assert exc.code == "invalid_data_type"
    else:
        raise AssertionError("NaN counts should be refused")

    try:
        _read_input({"x": -x, "coords": coords}, "spatial")
    except ToolError as exc:
        assert exc.code == "invalid_data_type"
    else:
        raise AssertionError("negative counts should be refused")

    try:
        _read_input({"x": x, "coords": coords,
                     "genes": ["g0", "g1"]}, "spatial")
    except ToolError as exc:
        assert exc.code == "invalid_data_type" and "gene names" in exc.message
    else:
        raise AssertionError("a short gene list should be refused")

    try:
        _read_input({"x": x[:, :1], "coords": coords}, "spatial")
    except ToolError as exc:
        assert exc.code == "too_few_hvgs"
    else:
        raise AssertionError("one gene should be refused")

    nan_coords = coords.copy()
    nan_coords[0, 0] = np.inf
    try:
        _read_input({"x": x, "coords": nan_coords}, "spatial")
    except ToolError as exc:
        assert exc.code == "missing_spatial"
    else:
        raise AssertionError("non-finite coordinates should be refused")


def test_gene_labels_default_to_the_original_column_index():
    named = _gene_labels(np.array(["A", "B"]), 2)
    assert named.tolist() == ["A", "B"]
    default = _gene_labels(None, 3)
    assert default.tolist() == ["gene_0", "gene_1", "gene_2"]


# ---------------------------------------------------------------- prep
def test_prepare_normalises_the_full_matrix_then_caps_by_variance():
    rng = np.random.RandomState(0)
    x = rng.poisson(1.0, size=(120, 60)).astype(np.float32)
    # One gene is far more variable; the cap must keep it and keep gene order.
    x[:, 7] *= 40
    matrix, idx = _prepare(x, 10)
    assert idx.size == 10 and np.all(np.diff(idx) > 0)
    assert 7 in idx.tolist()
    assert matrix.dtype == np.float32 and matrix.flags["C_CONTIGUOUS"]
    want = prep.normalise(x)[:, idx]
    assert np.allclose(matrix, want)


def test_a_cap_larger_than_the_gene_count_keeps_every_gene():
    x, _ = _arrays(g=20)
    matrix, idx = _prepare(x, 500)
    assert idx.tolist() == list(range(20)) and matrix.shape == (120, 20)


def test_a_cap_below_two_genes_is_refused():
    x, _ = _arrays(g=20)
    try:
        _prepare(x, 1)
    except ToolError as exc:
        assert exc.code == "too_few_hvgs" and exc.retry_with == {"n_hvg": 2}
    else:
        raise AssertionError("a one-gene cap should be refused")


# ---------------------------------------------------------------- modules
def test_the_cut_takes_the_first_m_minus_t_merges():
    # 4 leaves: (0,1) then (2,3) then the two pairs.
    z = np.array([[0, 1, 0.1, 2],
                  [2, 3, 0.2, 2],
                  [4, 5, 0.9, 4]], np.float64)
    labels, sizes = _cut_linkage(z, 2)
    assert sorted(set(labels.tolist())) == [0, 1]
    assert sizes == [2, 2]
    assert labels[0] == labels[1] != labels[2] == labels[3]
    # Cutting at 3 stops before the last merge: {0,1}, {2}, {3}.
    _, sizes3 = _cut_linkage(z, 3)
    assert sizes3 == [1, 1, 2]
    # A cut beyond the gene count gives singletons, as scipy does.
    labels4, sizes4 = _cut_linkage(z, 10)
    assert sizes4 == [1, 1, 1, 1] and len(set(labels4.tolist())) == 4


def test_the_cut_matches_scipy_maxclust_when_scipy_is_installed():
    try:
        from scipy.cluster.hierarchy import fcluster
    except ImportError:
        return
    rng = np.random.RandomState(0)
    x = rng.randn(120, 40)
    names = np.array([f"g{i}" for i in range(40)])
    modules = gene_modules(x, names, names.tolist())
    for t in (2, 3, 6, 10):
        labels, sizes = _cut_linkage(modules.linkage, t)
        ref = fcluster(modules.linkage, t, criterion="maxclust")
        ours = {frozenset(np.flatnonzero(labels == v).tolist())
                for v in np.unique(labels)}
        theirs = {frozenset(np.flatnonzero(ref == v).tolist())
                  for v in np.unique(ref)}
        assert ours == theirs, t
        # scipy labels are 1-based, so bincount carries a zero at index 0.
        assert sizes == sorted(int(v) for v in np.bincount(ref) if v)


def test_a_malformed_linkage_is_a_named_failure():
    try:
        _cut_linkage(np.zeros(3), 2)
    except ToolError as exc:
        assert exc.code == "gene_modules_failed"
    else:
        raise AssertionError("a 1-D linkage was accepted")


# ---------------------------------------------------------------- record
def _record_params():
    return _params_record("spatial", 2000, 150, 17138, 0.05,
                          {"x": 78, "y": 67}, 1, False, None, True, 1000,
                          134, 6, [5, 11, 17, 23, 32, 46], 0)


def test_params_record_keeps_the_driver_rules_and_this_runs_evidence():
    p = _record_params()
    assert p["n_hvg"]["value"] == 2000
    assert "2000-gene variance cap" in p["n_hvg"]["rule"]
    assert p["n_hvg"]["evidence"]["selected"] == 150
    assert p["n_hvg"]["evidence"]["genes_in"] == 17138
    assert p["threshold"]["evidence"]["n_dvgs"] == {"x": 78, "y": 67}
    assert "one row-shuffled baseline" in p["num_perm"]["rule"]
    assert p["n_modules"]["value"] == 6
    assert "fcluster(maxclust) at 6" in p["n_modules"]["rule"]
    assert p["modules"]["evidence"]["sizes"] == [5, 11, 17, 23, 32, 46]
    assert p["seed"]["rule"] == "tools/run_l2_stavag.py's seed 0"
    assert p["model"]["value"]["importance_type"] == "gain"
    # A caller's value says so, never "tool default".
    assert p["temporal_key"] == {
        "value": None,
        "rule": "the tutorial Case I has no temporal axis"}


def test_params_record_marks_changed_values_as_the_callers():
    p = _params_record("coords", 500, 500, 900, 0.2, {"x": 2, "y": 2}, 100,
                       True, "time", False, 50, 0, 3, None, 7)
    assert p["spatial_key"]["rule"] == "caller"
    assert p["n_hvg"]["rule"] == "caller"
    assert p["threshold"]["rule"] == "caller"
    assert p["num_perm"]["rule"] == "caller"
    assert p["sps"]["rule"] == "caller"
    assert p["temporal_key"]["rule"] == "caller"
    assert p["modules"]["rule"] == "caller"
    assert p["n_module_genes"]["rule"] == "caller"
    assert p["n_modules"]["rule"] == "caller"
    assert p["seed"]["rule"] == "caller"
    assert "empirical null" in p["num_perm"]["evidence"]["baseline"]


def test_the_record_has_a_run_state_and_no_verdict_anywhere():
    manifest = record.build(
        tool="stavag", params=_record_params(),
        inputs={"x": record.digest(np.zeros(4, np.float32))},
        outputs={}, device="cpu", model_inferred=("dvgs",),
        determinism={"class": "seed_sensitive"})
    assert manifest["status"] == "completed"
    assert "verdict" not in _walk_keys(manifest)
    assert "passed" not in _walk_keys(manifest)


def _walk_keys(node):
    if isinstance(node, dict):
        for key, value in node.items():
            yield str(key)
            yield from _walk_keys(value)
    elif isinstance(node, (list, tuple)):
        for value in node:
            yield from _walk_keys(value)


def test_threshold_rule_names_upstream_and_the_window():
    assert "threshold=0.05" in _threshold_rule(0.05)
    assert _threshold_rule(0.2) == "caller"
    assert "fcluster" in _n_modules_rule(6)
    assert _n_modules_rule(4) == "caller"


def test_model_inferred_lists_every_model_output():
    present = object()

    class Fake:
        def __init__(self, tvgs=None, modules=present):
            self.dvgs = {"x": None, "y": None}
            self.tvgs = tvgs
            self.modules = modules

    assert _model_inferred(Fake()) == ["dvgs", "modules"]
    assert _model_inferred(Fake(tvgs=object())) == ["dvgs", "tvgs", "modules"]
    assert _model_inferred(Fake(modules=None, tvgs=object())) == [
        "dvgs", "tvgs"]


# ---------------------------------------------------------------- write
def test_the_object_form_writes_tables_and_modules_without_touching_x():
    x, coords = _arrays()
    ad = _FakeAnnData(x, coords)
    before = x.copy()
    table = GeneTable("x", np.array(["g0", "g1"]),
                      np.array([3.0, 1.0]))
    modules = Modules(gene=np.array(["g0", "g1"]),
                     linkage=np.array([[0, 1, 0.5, 2]], np.float64),
                     corr=np.array([[1.0, 0.5], [0.5, 1.0]], np.float64))
    result = StavagResult(dvgs={"x": table, "y": table}, tvgs=None,
                          modules=modules, module_labels=np.array([0, 0]),
                          module_sizes=[2], summary={"k": 1},
                          provenance={"tool": "stavag"})
    out = _write(ad, result, np.array([0, 0]), [2], {"k": 1},
                 {"tool": "stavag"})
    assert out is None
    assert np.array_equal(ad.X, before)
    assert set(ad.uns["STAVAG_dvgs"]) == {"x", "y"}
    assert ad.uns["STAVAG_dvgs"]["x"]["Feature"].tolist() == ["g0", "g1"]
    assert ad.uns["STAVAG_dvgs"]["x"]["Importance"].tolist() == [3.0, 1.0]
    assert ad.uns["STAVAG_modules"]["labels"].tolist() == [0, 0]
    assert ad.uns["STAVAG_modules"]["sizes"] == [2]
    assert ad.uns["STAVAG_summary"] == {"k": 1}
    assert ad.uns["statools"]["tool"] == "stavag"
    assert "STAVAG_tvgs" not in ad.uns  # no temporal table, no empty one


# ---------------------------------------------------------------- registry
def test_the_entry_point_is_registered_with_the_driver_defaults():
    from statools._registry import TOOLS, schema

    assert "stavag" in TOOLS
    params = {p["name"]: p for p in schema("stavag")["params"]}
    assert params["n_hvg"]["default"] == 2000
    assert params["threshold"]["default"] == 0.05
    assert params["num_perm"]["default"] == 1
    assert params["sps"]["default"] is False
    assert params["modules"]["default"] is True
    assert params["n_module_genes"]["default"] == 1000
    assert params["n_modules"]["default"] == 6
    assert params["seed"]["default"] == 0
    # This tool does not partition spots, so there is no domain count at all.
    assert "n_domains" not in inspect.signature(stavag).parameters
    assert params["threshold"]["ge"] == 0.001
    assert params["threshold"]["le"] == 0.5


def test_the_module_count_rule_is_not_the_ari_clause():
    # n_domains' "comparable to a published ARI" wording would be a false
    # claim here: the tutorial publishes no ARI, only module sizes.
    assert "ARI" not in _n_modules_rule(6)


def test_the_driver_numbers_are_not_rounded_into_the_defaults():
    # The row's 78/67 and [5, 11, 17, 23, 32, 46] are tutorial results, not
    # defaults; a default equal to a result would be tuning to the row.
    params = {p["name"]: p["default"]
              for p in __import__("statools._registry", fromlist=["schema"])
              .schema("stavag")["params"]}
    assert 78 not in params.values() and 67 not in params.values()
    assert math.isfinite(params["threshold"])


def test_single_permutation_sps_includes_tied_and_zero_gains():
    from statools.kernels.stavag._stats import _single_perm_sps

    null = np.array([2., 0., 0., 7., 2., 3.])
    obs = np.array([0., 1., 2., 3., 7., 8.])
    expected = (1 + (null[None, :] >= obs[:, None]).sum(1)) / (null.size + 1)
    np.testing.assert_array_equal(_single_perm_sps(obs, null), expected)
