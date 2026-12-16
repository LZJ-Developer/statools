"""The host side of the stamo entry point; no device and no model.

``kernels/stamo/``'s own host pieces are held against upstream by
``tests/quick/test_stamo_host.py`` and ``test_stamo_fit.py``, and the step is
held against a float64 transcription by ``tests/check_stamo.py``. What this
file checks is the entry's arithmetic around them: the two input forms, the
shared prep order, the guidance graph's vertex/loop/idx assembly, the radius
graph and its measured retry, the collate's block order, and the record's
value/rule/evidence labels. The tier never constructs a ``Device``; the kernel
is imported inside the helper that builds the collate, never here.

This file is not in ``tests/quick/_runner.py`` yet: registering it imports
``statools.stamo`` (which registers the tool), and ``test_skill`` renders every
registered tool -- so the runner line and its card (``statools._cards``) have
to land together. Until then run this file standalone (see the module ``__main__``).
"""
import numpy as np

from statools import _runrecord as _record
from statools.errors import ToolError
from statools.stamo._graph import _adjacency, _build_graph, _radius_value, _resolve_radius
from statools.stamo._guidance import _build_guidance
from statools.stamo._input import _check_scalars, _prepare, _read_input
from statools.stamo._record_params import (
    _evidence_labels,
    _model_inferred,
    _params_record,
)
from statools.stamo._train import _assembled, _between_modalities
from statools.stamo._write import _write


# ------------------------------------------------------------------ fixtures
def _coords(rows=12, cols=10):
    return np.array([[i * 1.0, j * 1.0] for i in range(rows) for j in range(cols)],
                    np.float64)


def _counts(n=120, g=30, seed=0, shift=1.0):
    rng = np.random.RandomState(seed)
    return rng.poisson(shift, (n, g)).astype(np.float32)


def _dicts(n=120, g=30):
    coords = _coords()[:n]
    out = {}
    for name in ("RNA", "CT"):
        out[name] = {"x": _counts(n, g, seed=1 + len(out)),
                     "coords": coords,
                     "genes": [f"{name}:{i}" for i in range(g)]}
    return out


class _Fake:
    """Only the attributes the contract names; no anndata import."""

    def __init__(self, x, coords, names=None, counts=None, rep=None, key="spatial"):
        self.X = x
        self.obs = {}
        self.obsm = {key: coords} if key is not None else {}
        self.layers = {}
        if counts is not None:
            self.layers["counts"] = counts
        if rep is not None:
            self.obsm["X_feat"] = rep
        self.uns = {}
        self.var_names = (np.asarray(names) if names is not None
                          else np.asarray([f"f{i}" for i in range(x.shape[1])]))
        self.n_vars = x.shape[1]


def _mods(n=120, g=30):
    mods = _read_input(_dicts(n, g), "spatial", "X_feat", None)
    _prepare(mods, None, "seurat_v3")
    return mods


# ------------------------------------------------------------------- input
def test_the_dict_form_reads_counts_coords_names_and_a_shared_coord_array():
    data = _dicts()
    for entry in data.values():
        del entry["coords"]
    mods = _read_input(data, "spatial", "X_feat", _coords())
    assert [m["name"] for m in mods] == ["RNA", "CT"]
    assert mods[0]["x"].shape == (120, 30)
    assert mods[0]["coords"].shape == (120, 2)
    assert mods[0]["genes"].tolist()[:2] == ["RNA:0", "RNA:1"]
    assert mods[0]["counts_source"] == "dict['x']"
    assert mods[0]["target"] is None


def test_the_object_form_prefers_the_counts_layer_and_finds_the_representation():
    coords = _coords()
    names = [f"RNA:{i}" for i in range(30)]
    counts = _counts(seed=4)
    rep = np.arange(120 * 5, dtype=np.float32).reshape(120, 5)
    obj = _Fake(counts * 0 + 3, coords, names=names, counts=counts, rep=rep)
    ct = _Fake(_counts(seed=6, g=30), coords,
               names=[f"CT:{i}" for i in range(30)])
    mods = _read_input({"RNA": obj, "CT": ct}, "spatial", "X_feat", None)
    assert mods[0]["counts_source"] == "layers['counts']"
    assert np.array_equal(mods[0]["x"], counts)
    assert mods[0]["rep_source"] == "obsm['X_feat']"
    assert mods[0]["rep"].shape == (120, 5)
    assert mods[0]["target"] is obj


def test_a_missing_spatial_key_names_another_2d_key_as_the_retry():
    coords = _coords()
    obj = _Fake(_counts(), coords, key=None)
    obj.obsm["coords_xy"] = coords
    ct = _Fake(_counts(seed=6), coords, names=[f"CT:{i}" for i in range(30)])
    try:
        _read_input({"RNA": obj, "CT": ct}, "spatial", "X_feat", None)
    except ToolError as exc:
        assert exc.code == "missing_spatial"
        assert exc.retry_with == {"spatial_key": "coords_xy"}
    else:
        raise AssertionError("a missing spatial key should be refused")


def test_input_refusals_name_the_fault_and_use_existing_codes():
    cases = []
    bad = _dicts()
    for name in ("RNA", "CT"):
        bad[name]["x"] = bad[name]["x"][:50]
        bad[name]["coords"] = _coords()[:50]
    cases.append(("too_few_spots", bad))
    bad = _dicts()
    bad["RNA"]["x"][0, 0] = np.nan
    cases.append(("invalid_data_type", bad))
    bad = _dicts()
    bad["RNA"]["x"][0, 0] = -1.0
    cases.append(("invalid_data_type", bad))
    bad = _dicts()
    bad["RNA"]["genes"] = bad["RNA"]["genes"][:4]
    cases.append(("invalid_data_type", bad))
    bad = _dicts()
    bad["CT"]["x"] = bad["CT"]["x"][:100, :]
    bad["CT"]["coords"] = _coords()[:100]
    cases.append(("invalid_data_type", bad))
    bad = _dicts()
    del bad["RNA"]["coords"]
    cases.append(("missing_spatial", bad))
    for code, data in cases:
        try:
            _read_input(data, "spatial", None, None)
        except ToolError as exc:
            assert exc.code == code, (exc.code, code)
        else:
            raise AssertionError(f"expected {code}")
    try:
        _read_input({"RNA": _dicts()["RNA"]}, "spatial", None, None)
    except ToolError as exc:
        assert exc.code == "invalid_data_type" and "at least two" in exc.message
    else:
        raise AssertionError("a single modality should be refused")
    obj = _Fake(_counts(), _coords())
    try:
        _read_input({"RNA": obj, "CT": _dicts()["CT"]}, "spatial", None, None)
    except ToolError as exc:
        assert exc.code == "invalid_data_type" and "mixes" in exc.message
    else:
        raise AssertionError("a mixed object/dict mapping should be refused")


# ------------------------------------------------------------------- prep
def test_no_selection_keeps_every_feature_and_derives_the_representation():
    mods = _mods()
    m = mods[0]
    assert m["model_counts"].shape == (120, 30)
    assert m["rep_used"].shape == (120, 30)
    assert m["selection"] == "all features (no selection)"
    assert "library-size normalisation" in m["rep_source"]


def test_feature_selection_is_sorted_and_the_variance_rank_is_the_flavour():
    rng = np.random.RandomState(0)
    x = rng.poisson(0.5, (120, 10)).astype(np.float32)
    x[:, 7] += (rng.rand(120) < 0.5) * 50.0  # a column with real spread
    data = {"RNA": {"x": x, "coords": _coords(),
                    "genes": [f"g{i}" for i in range(10)]},
            "CT": {"x": _counts(g=10), "coords": _coords(),
                   "genes": [f"c{i}" for i in range(10)]}}
    mods = _read_input(data, "spatial", None, None)
    _prepare(mods, 4, "seurat")
    m = mods[0]
    from statools.prep import normalise, select_hvg
    want = select_hvg(x, 4, "seurat")
    idx = [int(g.split("g")[1]) for g in m["features"]]
    assert m["model_counts"].shape == (120, 4)
    assert idx == want.tolist()
    # `seurat` ranks the variance of the normalised full matrix and keeps that
    # matrix's columns -- not a re-normalisation of the selected subset.
    assert np.allclose(m["rep_used"], normalise(x)[:, want], atol=1e-7)
    assert m["selection"].startswith("top 4 by seurat")


def test_a_supplied_representation_keeps_the_count_width_and_conflicts_clearly():
    data = _dicts()
    for entry in data.values():
        entry["rep"] = np.ones((120, 5), np.float32) * 2.0
    mods = _read_input(data, "spatial", None, None)
    _prepare(mods, None, "seurat_v3")
    assert mods[0]["model_counts"].shape[1] == 30
    assert mods[0]["rep_used"].shape == (120, 5)
    assert "caller representation" in mods[0]["selection"]
    mods = _read_input(data, "spatial", None, None)
    try:
        _prepare(mods, 10, "seurat_v3")
    except ToolError as exc:
        assert exc.code == "invalid_data_type" and "representation" in exc.message
    else:
        raise AssertionError("a representation plus a differing selection "
                             "should be refused")


def test_n_features_below_two_is_refused_with_the_admissible_value():
    mods = _read_input(_dicts(), "spatial", None, None)
    try:
        _prepare(mods, 1, "seurat")
    except ToolError as exc:
        assert exc.code == "too_few_hvgs" and exc.retry_with == {"n_features": 2}
    else:
        raise AssertionError("n_features=1 should be refused")


# ---------------------------------------------------------------- guidance
def test_the_rank_paired_graph_links_rank_i_across_modalities_and_adds_loops():
    mods = _mods(g=3)
    bundle = _build_guidance(None, mods)
    info = bundle["info"]
    # 6 vertices, 6 loops, 3 cross pairs in both directions -> 12 edges.
    assert info == {"source": "rank-paired", "vertices": 6, "edges": 12,
                    "self_loops": 6, "cross_edges": 6}
    assert bundle["idx"][0].tolist() == [0, 1, 2]
    assert bundle["idx"][1].tolist() == [3, 4, 5]
    pairs = set(zip(*bundle["eidx"].tolist()))
    assert (0, 3) in pairs and (3, 0) in pairs
    assert all((i, i) in pairs for i in range(6))
    assert bundle["ewt"].dtype == np.float32


def test_explicit_edges_keep_weight_and_sign_and_loops_fill_the_rest():
    mods = _mods(g=3)
    bundle = _build_guidance([("RNA:0", "CT:0", 2.0, -1)], mods)
    pairs = list(zip(bundle["eidx"].tolist()[0], bundle["eidx"].tolist()[1],
                     bundle["ewt"].tolist(), bundle["esgn"].tolist()))
    assert (0, 3, 2.0, -1.0) in [(int(a), int(b), float(w), float(s))
                                 for a, b, w, s in pairs]
    assert bundle["info"]["self_loops"] == 6
    assert bundle["info"]["cross_edges"] == 1
    # integer endpoints index the concatenated feature order.
    by_index = _build_guidance([(0, 3)], mods)
    assert by_index["info"]["cross_edges"] == 1


def test_guidance_refuses_unknown_labels_duplicates_bad_signs_and_no_cross():
    mods = _mods(g=3)
    cases = [
        ([("nope", "RNA:0")], "invalid_data_type"),
        ([(0, 3, 1.0, 2)], "invalid_data_type"),
        ([(0, 0)], "invalid_data_type"),          # loops only, no cross edge
        ([(9, 0)], "invalid_data_type"),
        ([("x", "y", 1.0)], "invalid_data_type"),
    ]
    for edges, code in cases:
        try:
            _build_guidance(edges, mods)
        except ToolError as exc:
            assert exc.code == code, (edges, exc.code)
        else:
            raise AssertionError(f"expected {code} for {edges}")
    dup = _mods(g=3)
    dup[1]["features"] = dup[0]["features"]
    try:
        _build_guidance(None, dup)
    except ToolError as exc:
        assert exc.code == "invalid_data_type" and "merge" in exc.message
    else:
        raise AssertionError("duplicate feature labels should be refused")


# ------------------------------------------------------------------- graph
GRID = np.array([[i, j] for i in range(3) for j in range(3)], np.float64)


def test_resolve_radius_keeps_a_caller_float_and_derives_twice_the_spacing():
    assert _resolve_radius(GRID, 1.3) == (1.3, None)
    assert _resolve_radius(GRID, None) == (2, 1.0)


def test_graph_adds_self_loops_and_reports_the_median_degree_before_them():
    g = _build_graph(GRID, 1.0)
    assert g["degree"].tolist() == [2, 3, 2, 3, 4, 3, 2, 3, 2]
    assert g["median_degree"] == 3.0
    # every orthogonal pair appears in both directions: 24 directed edges.
    assert g["src"].size == 24 + 9
    assert g["src"][-9:].tolist() == list(range(9))
    assert g["dst"][-9:].tolist() == list(range(9))
    assert g["neighbour_edges"] == 24 and g["self_loops"] == 9


def test_a_sparse_radius_is_refused_with_a_measured_retry_that_lands():
    try:
        _build_graph(GRID, 0.4)
    except ToolError as exc:
        assert exc.code == "empty_graph"
        retry = exc.retry_with["radius"]
    else:
        raise AssertionError("a radius with no edges should be refused")
    again = _build_graph(GRID, retry)
    assert 2 <= again["median_degree"] <= 30 and again["src"].size > 0


def test_coincident_spots_are_an_implausible_radius():
    try:
        _resolve_radius(np.zeros((100, 2)), None)
    except ToolError as exc:
        assert exc.code == "implausible_radius" and "coincide" in exc.message
    else:
        raise AssertionError("coincident coordinates should not derive a radius")


def test_radius_value_reads_a_dict_and_refuses_a_non_positive_number():
    assert _radius_value({"RNA": 1.3}, "RNA") == 1.3
    assert _radius_value({"RNA": 1.3}, "CT") is None
    try:
        _radius_value(0, "RNA")
    except ToolError as exc:
        assert exc.code == "implausible_radius" and exc.retry_with == {
            "radius": None}
    else:
        raise AssertionError("a zero radius should be refused")


# ---------------------------------------------------------------- collate
def test_the_collate_blocks_are_in_upstream_order_and_the_mask_is_all_ones():
    mods = _mods()
    for m in mods:
        g = _build_graph(m["coords"], None)
        m["graph"] = g
        m["adj"] = _adjacency(g, m["coords"].shape[0])
    bundle = _build_guidance(None, mods)
    ann, gd = _assembled(mods, bundle)
    k = len(mods)
    assert ann.size == 120 and ann.getitem_size == 1
    ann.getitem_size = 120  # what `fit` sets from data_batch_size
    item = ann[0]
    assert len(item) == 7 * k + 1
    assert item[0].shape[0] == 120
    assert item[k].shape[0] == 120          # representation block
    assert item[5 * k].shape == (120, 120)  # spatial submatrix
    assert item[7 * k].shape == (120, k)
    assert np.array_equal(item[7 * k], np.ones((120, k)))
    # every feature maps to a guidance vertex inside the graph's V.
    top = max(int(idx.max()) for idx in bundle["idx"]) + 1
    assert bundle["info"]["vertices"] == top
    assert gd.effective_enum == bundle["info"]["edges"]
    assert gd.neg_samples == 10


# ----------------------------------------------------------------- record
def _record_case():
    mods = _mods()
    for m in mods:
        g = _build_graph(m["coords"], None)
        m["graph"] = g
    graph_stats = {m["name"]: m["graph"] for m in mods}
    attrs = {"names": [m["name"] for m in mods], "spatial_key": "spatial",
             "rep_key": "X_feat", "n_features": None, "hvg_flavor": "seurat_v3",
             "epochs_run": 2}
    hyper = {"graph_batch_size": 11, "patience": 7, "reduce_lr_patience": 3}
    params = _params_record(
        mods, attrs, 7, "mclust_eee", "tool default (unchanged)",
        _build_guidance(None, mods)["info"], graph_stats, 300, 50, 50, 128,
        False, 666, hyper, 7.5, 6.0)
    return params


def test_the_record_marks_the_card_choice_and_the_driver_budgets_in_words():
    params = _record_case()
    rule = params["n_domains"]["rule"]
    assert "leiden at 1.3" in rule and "not a published ARI" in rule
    assert "one fit stage" in params["n_epochs"]["rule"]
    assert params["n_epochs"]["evidence"]["vae_loss_first"] == 7.5
    assert params["n_features"]["evidence"]["selected"] == {"RNA": 30, "CT": 30}
    assert params["radius"]["rule"].startswith("2 x median NN spacing")
    assert params["radius"]["evidence"]["RNA"]["nn_p50"] == 1.0
    assert params["guidance"]["rule"].startswith("rank-paired")
    assert params["seed"] == {"value": 666, "rule": "tool default (unchanged)"}
    assert params["cluster"]["value"] == "mclust_eee"
    caller = _params_record(
        mods=_mods(), attrs={"names": ["RNA", "CT"], "spatial_key": "spatial",
                             "rep_key": "X_feat", "n_features": None,
                             "hvg_flavor": "seurat_v3", "epochs_run": 1},
        n_domains=3, cluster_engine="tt", cluster_rule="caller-supplied callable",
        guidance_info={"source": "caller", "vertices": 6, "edges": 12,
                       "self_loops": 6, "cross_edges": 1},
        graph_stats={m["name"]: _build_graph(m["coords"], None)
                     for m in _mods()},
        n_epochs=10, align_burnin=0, latent_dim=8, batch_size=60,
        skip_unimodal=True, seed=3,
        hyper={"graph_batch_size": 1, "patience": 1, "reduce_lr_patience": 1},
        loss_first=1.0, loss_last=2.0)
    assert caller["n_domains"]["rule"] == "caller"
    assert caller["n_epochs"]["rule"] == "caller"
    assert caller["guidance"]["rule"].startswith("caller-supplied")


def test_every_model_inferred_name_carries_a_model_inferred_evidence_line():
    for own in (None, {"RNA": np.zeros(3, int), "CT": np.zeros(3, int)}):
        labels = _evidence_labels(own)
        for name in _model_inferred(own):
            assert "model-inferred" in labels[name], name
        assert ("own_labels" in labels) == (own is not None)


def test_the_run_record_has_no_verdict_field():
    params = _record_case()
    manifest = _record.build(
        tool="stamo", params=params,
        inputs={"x": _record.digest(_counts(g=3))},
        outputs={"latent": _record.digest(np.zeros((2, 2), np.float32))},
        model_inferred=_model_inferred(None),
        determinism={"class": "seed_sensitive", "note": "x"},
        upstream_commit="0" * 40)

    def walk(obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                assert key != "verdict", key
                walk(value)
        elif isinstance(obj, list):
            for value in obj:
                walk(value)

    walk(manifest)
    assert manifest["status"] == "completed"


# ------------------------------------------------------------- neighbours
def test_between_modality_ari_is_one_for_identical_partitions_and_absent():
    names = ["RNA", "CT"]
    labels = {"RNA": np.array([0, 0, 1, 1]),
              "CT": np.array([1, 1, 0, 0])}
    got = _between_modalities(labels, names)
    assert got["pairs"]["RNA|CT"] == 1.0 and got["mean"] == 1.0
    assert "not an external truth" in got["note"]
    assert _between_modalities(None, names) is None


def test_the_scalar_guard_refuses_values_a_shader_would_crash_on():
    for name, args, retry in (
            ("latent_dim", (3, 0, 60, 1, 0), {"latent_dim": 2}),
            ("batch_size", (3, 8, 0, 1, 0), {"batch_size": 2}),
            ("n_epochs", (3, 8, 60, 0, 0), {"n_epochs": 1}),
            ("align_burnin", (3, 8, 60, 1, -1), {"align_burnin": 0})):
        try:
            _check_scalars(*args)
        except ToolError as exc:
            assert exc.code == "invalid_data_type" and exc.retry_with == retry
        else:
            raise AssertionError(f"{name} was not refused")


def test_importing_and_assembling_the_entry_did_not_load_wgpu():
    import sys

    assert "wgpu" not in sys.modules, (
        "the host tier loaded wgpu; the Device must stay inside _train/_encode")


def test_write_sets_the_three_keys_without_touching_x():
    coords = _coords()
    objs = {name: _Fake(_counts(seed=i), coords) for i, name in
            enumerate(("RNA", "CT"))}
    before = objs["RNA"].X.copy()
    names = ["RNA", "CT"]
    latents = [np.zeros((120, 4), np.float32), np.ones((120, 4), np.float32)]
    labels = {name: np.arange(120) % 3 for name in names}
    own = {name: np.arange(120) % 2 for name in names}
    summary = {"evidence": {"latent": "model-inferred"}}
    provenance = {"tool": "stamo"}
    _write(objs, latents, labels, own, summary, provenance, names)
    assert np.array_equal(objs["RNA"].X, before)
    assert objs["RNA"].obsm["STAMO"].shape == (120, 4)
    assert objs["RNA"].obs["STAMO_domain"].shape == (120,)
    assert objs["RNA"].obs["STAMO_domain_own"].shape == (120,)
    assert objs["RNA"].uns["STAMO_summary"] is summary
    # `publish` wraps the provenance with this tool's run history, so the
    # dict is a copy: what must survive is the provenance it was built from.
    assert objs["RNA"].uns["statools"]["tool"] == provenance["tool"]


if __name__ == "__main__":  # standalone until _runner.py registers it
    import sys
    import traceback

    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
            except Exception:  # noqa: BLE001 - a failing test is any exception
                failed += 1
                print(f"FAIL  {name}")
                traceback.print_exc()
            else:
                print(f"ok    {name}")
    print(f"\n{'FAIL' if failed else 'PASS'}")
    sys.exit(1 if failed else 0)


def test_guidance_column_dict_matches_edge_sequence_and_defaults():
    mods = _mods(g=3)
    rows = [("RNA:0", "CT:0", 2.0, -1), ("RNA:1", "CT:2", 0.5, 1)]
    by_rows = _build_guidance(rows, mods)
    by_cols = _build_guidance({
        "source": ["RNA:0", "RNA:1"], "target": ["CT:0", "CT:2"],
        "weights": [2.0, 0.5], "signs": [-1, 1]}, mods)
    assert np.array_equal(by_rows["eidx"], by_cols["eidx"])
    assert np.allclose(by_rows["ewt"], by_cols["ewt"])
    assert np.allclose(by_rows["esgn"], by_cols["esgn"])
    default = _build_guidance({"source": ["RNA:0"], "target": ["CT:0"]}, mods)
    assert default["info"]["cross_edges"] == 1
    assert default["info"]["self_loops"] == 6
    try:
        _build_guidance({"source": ["RNA:0", "RNA:1"],
                         "target": ["CT:0"]}, mods)
    except ToolError as exc:
        assert exc.code == "invalid_data_type"
    else:
        raise AssertionError("mismatched guidance columns should be refused")
