"""Spatial Links: descriptor storage, validation and shared graph construction.

These are host-only checks for ADR 0013 §3: a geometry Link stores a descriptor
and never a CSR, the shared constructor keeps the existing radius-graph
numbers, stale Links are refused, and h5ad-unsafe values are rejected before
they reach ``uns``.
"""
import numpy as np

from statools import _links
from statools.errors import ToolError
from statools.stagate import _radius_graph


class _Obj:
    def __init__(self, n_obs=120):
        gx, gy = np.meshgrid(np.arange(12) * 100.0, np.arange(10) * 100.0)
        self.obs = {}
        self.obsm = {"spatial": np.stack([gx.ravel(), gy.ravel()], axis=1)}
        self.layers = {}
        self.uns = {}
        self.X = np.zeros((n_obs, 4), np.float32)
        self.n_obs = n_obs
        self.n_vars = 4


def _raises(fn, code):
    try:
        fn()
    except ToolError as exc:
        assert exc.code == code, (exc.code, exc.message)
        assert exc.fix, exc.as_dict()
        return exc
    raise AssertionError(f"expected ToolError {code}")


def test_spatial_descriptor_is_registered_without_edges():
    obj = _Obj()
    desc = _links.register_spatial(obj, radius=150)
    stored = obj.uns["statools"]["links"]["spatial"]
    assert stored["link_type"] == desc["link_type"] == "spatial"
    assert stored["key"] == desc["key"] == "spatial"
    assert stored["source"]["key"] == "spatial"
    assert stored["source"]["frame"] == "global"
    assert stored["params"] == {"radius": 150}
    assert stored["producer"] == "geometry"
    assert stored["target"] == {"same": True}
    assert "edges" not in stored
    _links.assert_h5ad_safe(stored)


def test_spatial_registration_is_idempotent_and_rejects_changes():
    obj = _Obj()
    _links.register_spatial(obj, radius=150)
    _links.register_spatial(obj, radius=150)
    assert list(obj.uns["statools"]["links"]) == ["spatial"]
    exc = _raises(lambda: _links.register_spatial(obj, radius=151),
                  "link_key_exists")
    assert obj.uns["statools"]["links"]["spatial"]["params"]["radius"] == 150
    assert exc.retry_with["key_added"]


def test_omitted_radius_is_derived_from_the_slice_spacing():
    obj = _Obj()
    desc = _links.register_spatial(obj)
    assert desc["params"]["radius"] == 200


def test_custom_key_and_missing_spatial_key():
    obj = _Obj()
    desc = _links.register_spatial(obj, radius=150, key_added="alt")
    assert desc["key"] == "alt"
    assert "alt" in _links.links_of(obj)
    _raises(lambda: _links.register_spatial(obj, spatial_key="missing",
                                            radius=150), "missing_spatial")


def test_h5ad_safe_check_rejects_forbidden_containers():
    _raises(lambda: _links.assert_h5ad_safe({"a": None}), "invalid_parameter")
    _raises(lambda: _links.assert_h5ad_safe({"a": [1, "x"]}),
            "invalid_parameter")
    _raises(lambda: _links.assert_h5ad_safe({"a": [1, 2]}),
            "invalid_parameter")
    _raises(lambda: _links.assert_h5ad_safe(
        {"a": np.array([object(), object()], dtype=object)}),
        "invalid_parameter")
    _links.assert_h5ad_safe({
        "s": "x", "b": True, "i": np.int64(3), "f": 1.5,
        "arr": np.array([1, 2], np.int64),
        "strs": np.array(["a", "b"]),
        "nested": {"ok": np.array([0.5], np.float32)},
    })


def test_validation_refuses_stale_ids_frame_and_coordinates():
    obj = _Obj()
    obj.obs_names = np.array([f"c{i}" for i in range(obj.n_obs)])
    _links.register_spatial(obj, radius=150)
    link = _links.links_of(obj)["spatial"]
    _links.validate_link(obj, link)
    obj.obs_names = obj.obs_names[::-1]
    _raises(lambda: _links.validate_link(obj, link), "stale_link")
    obj.obs_names = np.array([f"c{i}" for i in range(obj.n_obs)])
    obj.frame = "other"
    _raises(lambda: _links.validate_link(obj, link), "stale_link")
    obj.frame = "global"
    obj.obsm["spatial"] = obj.obsm["spatial"][:-1]
    _raises(lambda: _links.validate_link(obj, link), "stale_link")
    obj.obsm["spatial"] = np.zeros((obj.n_obs, 2))
    del obj.obsm["spatial"]
    _raises(lambda: _links.validate_link(obj, link), "stale_link")


def test_shared_spatial_graph_keeps_the_old_numbers():
    grid = np.array([[i, j] for i in range(3) for j in range(3)], np.float64)
    src, dst, degree, median = _links.spatial_graph(grid, {"radius": 1.0})
    old = _radius_graph(grid, 1.0)
    assert degree.tolist() == [2, 3, 2, 3, 4, 3, 2, 3, 2]
    assert median == 3.0
    assert src.size == 24 + 9
    assert src[-9:].tolist() == list(range(9))
    assert dst[-9:].tolist() == list(range(9))
    assert np.array_equal(src, old[0]) and np.array_equal(dst, old[1])
    assert np.array_equal(degree, old[2]) and median == old[3]
    exc = _raises(lambda: _links.spatial_graph(grid, {"radius": 0.4}),
                  "empty_graph")
    assert exc.retry_with["radius"] == 2


def test_edges_for_builds_row_major_csr_without_writing_edges():
    obj = _Obj()
    _links.register_spatial(obj, radius=150)
    edges = _links.edges_for(obj, "spatial")
    src, dst, _degree, _median = _links.spatial_graph(
        obj.obsm["spatial"], {"radius": 150})
    assert edges["kind"] == "csr" and edges["directed"] is True
    assert np.array_equal(edges["shape"], np.array([120, 120], np.int64))
    assert edges["indptr"].dtype == np.int64
    assert edges["indices"].dtype == np.int64
    assert edges["indptr"].shape == (121,)
    assert int(edges["indptr"][-1]) == int(src.size)
    rows = np.repeat(np.arange(120), np.diff(edges["indptr"]))
    built = set(zip(rows.tolist(), edges["indices"].tolist()))
    expected = set(zip(src.tolist(), dst.tolist()))
    assert built == expected
    assert "edges" not in _links.links_of(obj)["spatial"]


def test_stored_csr_and_pairs_links_validate_and_return_csr():
    obj = _Obj(n_obs=4)
    obj.obsm["spatial"] = np.zeros((4, 2))
    ids = np.array(["a", "b", "c", "d"])
    obj.obs_names = ids
    base = {
        "source": {"ids": ids, "frame": "global", "key": "spatial"},
        "target": {"same": True},
        "producer": "method",
        "params": {"k": 2},
    }
    csr = {
        "kind": "csr",
        "indptr": np.array([0, 1, 2, 2, 3], np.int64),
        "indices": np.array([1, 2, 0], np.int64),
        "weights": np.array([0.5, 0.6, 0.7], np.float64),
        "shape": np.array([4, 4], np.int64),
        "directed": True,
    }
    pairs = {
        "kind": "pairs",
        "source_idx": np.array([2, 0], np.int64),
        "target_idx": np.array([3, 1], np.int64),
        "weights": np.array([0.1, 0.2], np.float32),
    }
    _links.add_link(obj, {**base, "key": "csr", "link_type": "learned",
                          "edges": csr}, "csr")
    _links.add_link(obj, {**base, "key": "pairs", "link_type": "learned",
                          "edges": pairs}, "pairs")
    _links.validate_link(obj, _links.links_of(obj)["csr"])
    _links.validate_link(obj, _links.links_of(obj)["pairs"])
    got_csr = _links.edges_for(obj, "csr")
    assert np.array_equal(got_csr["indptr"], csr["indptr"])
    assert np.array_equal(got_csr["indices"], csr["indices"])
    got_pairs = _links.edges_for(obj, "pairs")
    assert np.array_equal(got_pairs["indptr"], np.array([0, 1, 1, 2, 2],
                                                       np.int64))
    assert np.array_equal(got_pairs["indices"], np.array([1, 3], np.int64))
    assert got_pairs["weights"].dtype == np.float32
    assert np.array_equal(got_pairs["weights"], np.array([0.2, 0.1],
                                                         np.float32))


def test_bad_edges_are_stale_links():
    obj = _Obj(n_obs=4)
    obj.obsm["spatial"] = np.zeros((4, 2))
    ids = np.array(["a", "b", "c", "d"])
    obj.obs_names = ids
    bad = {
        "kind": "csr",
        "indptr": np.array([0, 1, 2], np.int64),
        "indices": np.array([1], np.int64),
        "shape": np.array([4, 4], np.int64),
        "directed": True,
    }
    _links.add_link(obj, {
        "key": "bad", "link_type": "learned", "params": {},
        "source": {"ids": ids, "frame": "global", "key": "spatial"},
        "target": {"same": True}, "producer": "method", "edges": bad},
        "bad")
    _raises(lambda: _links.validate_link(obj, _links.links_of(obj)["bad"]),
            "stale_link")


def test_edges_for_missing_key_and_suggest_link():
    obj = _Obj()
    exc = _raises(lambda: _links.edges_for(obj, "spatial"), "missing_link")
    assert "statools.link" in exc.fix
    assert _links.suggest_link(obj) == {
        "link_type": "spatial", "spatial_key": "spatial", "radius": 200}


# --------------------------------------------------- precomputed CSR & relations
def test_precomputed_spatial_link_round_trips_exactly_and_refuses_stale_coords():
    obj = _Obj()
    desc = _links.register_spatial(obj, radius=150, precompute=True)
    assert desc["edges"]["kind"] == "csr"
    assert isinstance(desc["source"]["coords_digest"], str)
    _links.assert_h5ad_safe(desc)
    coords = obj.obsm["spatial"]
    src, dst, degree, median = _links.spatial_graph(coords, {"radius": 150})
    entries = _links.precomputed_entries(
        {"data": obj},
        {"data": {"spatial": {"source": "default_key", "key": "spatial",
                              "link_type": "spatial",
                              "params": {"radius": 150}}}})
    old = _links._graph.radius_edges
    _links._graph.radius_edges = lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("precomputed spatial CSR should be consumed"))
    try:
        with _links.use_precomputed(entries):
            got = _links.spatial_graph(coords, {"radius": 150})
    finally:
        _links._graph.radius_edges = old
    assert all(np.array_equal(a, b) for a, b in zip(got[:3], (src, dst, degree)))
    assert got[0].dtype == src.dtype == np.uint32
    assert got[3] == median
    stored = _links.edges_for(obj, "spatial")
    assert stored["kind"] == "csr"
    assert np.array_equal(stored["indices"], desc["edges"]["indices"])
    obj.obsm["spatial"] = coords + 1.0
    _raises(lambda: _links.validate_link(obj, desc), "stale_link")


def test_explicit_edge_links_normalize_labels_and_cross_object_targets():
    obj = _Obj(n_obs=4)
    obj.obsm["spatial"] = np.zeros((4, 2))
    ids = np.array(["a", "b", "c", "d"])
    obj.obs_names = ids
    same = _links.register_relation(
        obj, "reference", [("a", "c", 0.5), ("c", "d")])
    assert same["edges"]["kind"] == "pairs"
    assert same["edges"]["source_idx"].tolist() == [0, 2]
    assert same["edges"]["target_idx"].tolist() == [2, 3]
    assert np.allclose(same["edges"]["weights"], [0.5, 1.0])
    _links.assert_h5ad_safe(same)
    _links.validate_link(obj, same)
    assert np.array_equal(_links.edges_for(obj, "reference")["indices"],
                          np.array([2, 3], np.int64))

    cross = _links.register_relation(
        obj, "slice", [("a", "t10"), ("b", 2)],
        target_ids=["t10", "t11", "t12"], target_object="other",
        key_added="slice_manual")
    assert cross["target"]["same"] is False
    assert cross["target"]["object"] == "other"
    _links.validate_link(obj, cross)
    csr = _links.edges_for(obj, "slice_manual")
    assert np.array_equal(csr["shape"], np.array([4, 3], np.int64))
    assert np.array_equal(csr["indices"], np.array([0, 2], np.int64))
    with_weights = _links.register_relation(
        obj, "image", {"source": [0, 3], "target": ["b", "c"],
                       "weights": [0.25, 0.75]}, key_added="pairs_cols")
    assert with_weights["edges"]["source_idx"].tolist() == [0, 3]
    assert with_weights["edges"]["target_idx"].tolist() == [1, 2]


def test_explicit_links_refuse_bad_endpoints_targets_and_shapes():
    obj = _Obj(n_obs=4)
    obj.obsm["spatial"] = np.zeros((4, 2))
    obj.obs_names = np.array(["a", "b", "c", "d"])
    _raises(lambda: _links.register_relation(obj, "slice", [("a", "nope")]),
            "invalid_parameter")
    _raises(lambda: _links.register_relation(obj, "slice", [(9, "b")]),
            "invalid_parameter")
    _raises(lambda: _links.register_relation(obj, "slice", []),
            "invalid_parameter")
    _raises(lambda: _links.register_relation(
        obj, "slice", [("a", "b")], target_ids=["t0", "t1"]),
        "invalid_parameter")
    _raises(lambda: _links.register_relation(
        obj, "slice", [("a", "nope")], target_ids=["t0"],
        target_object="other"), "invalid_parameter")
    bad_csr = {"kind": "csr",
               "indptr": np.array([0, 0, 0, 0, 0], np.int64),
               "indices": np.zeros(0, np.int64),
               "shape": np.array([4, 4], np.int64), "directed": True}
    _raises(lambda: _links.register_relation(obj, "slice", bad_csr),
            "invalid_parameter")


def test_feature_links_register_on_every_object_and_validate_tables():
    a, b = _Obj(), _Obj()
    import statools as st
    st.link({"a": a, "b": b}, link_type="species",
            homolog_map={"human": ["h1", "h2"], "mouse": ["m1", "m2"]})
    for obj in (a, b):
        link = _links.links_of(obj)["species"]
        _links.assert_h5ad_safe(link)
        _links.validate_link(obj, link)
        assert link["source"]["entity"] == "var"
        assert link["params"]["homolog_map"]["human"].tolist() == ["h1", "h2"]
    st.link({"a": a, "b": b}, link_type="modality",
            guidance=[("h1", "m1", 2.0, -1), ("h2", "m2")])
    for obj in (a, b):
        link = _links.links_of(obj)["modality"]
        cols = link["params"]["guidance"]
        assert cols["source"].tolist() == ["h1", "h2"]
        assert cols["weights"].tolist() == [2.0, 1.0]
        assert cols["signs"].tolist() == [-1, 1]
        _links.assert_h5ad_safe(link)
        _links.validate_link(obj, link)
    _raises(lambda: st.link(
        {"a": a, "b": b}, link_type="modality", guidance=[("h1", 3)]),
        "invalid_parameter")
    _raises(lambda: st.link(
        {"a": a, "b": b}, link_type="species",
        homolog_map={"human": ["h1"], "mouse": ["m1", "m2"]}),
        "invalid_parameter")


def test_multi_object_link_registration_is_atomic_on_conflict():
    a, b = _Obj(), _Obj()
    _links.register_species({"a": a}, {"human": ["g1"], "mouse": ["m1"]})
    _raises(lambda: _links.register_species(
        {"a": a, "b": b}, {"human": ["g2"], "mouse": ["m2"]}),
        "link_key_exists")
    assert "species" not in _links.links_of(b)


def test_radius_edges_follow_cell_ids_after_row_shuffle_and_translation():
    import statools as st

    xy = _Obj().obsm["spatial"]
    expected = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1) <= 150
    rng = np.random.default_rng(2026)
    for _ in range(5):
        obj = _Obj()
        ids = rng.permutation(len(xy))
        obj.obsm["spatial"] = xy[ids] + rng.uniform(-10000, 10000, 2)
        st.link(obj, radius=150, precompute=True)
        edges = obj.uns["statools"]["links"]["spatial"]["edges"]
        src = np.repeat(ids, np.diff(edges["indptr"]))
        dst = ids[edges["indices"]]
        actual = np.zeros_like(expected)
        actual[src, dst] = True
        assert actual.sum() == len(dst)
        np.testing.assert_array_equal(actual, expected)


def test_small_spacing_near_a_distant_origin():
    import statools as st

    grid = np.indices((3, 3)).reshape(2, -1).T
    for step, origin in [(1., 1e8), (1 / 128, 1e6)]:
        obj = _Obj(n_obs=9)
        obj.obsm["spatial"] = grid * step + origin
        st.link(obj, radius=1.1 * step, precompute=True)
        edges = obj.uns["statools"]["links"]["spatial"]["edges"]
        for i, point in enumerate(grid):
            row = edges["indices"][edges["indptr"][i]:edges["indptr"][i + 1]]
            expected = np.flatnonzero(np.abs(grid - point).sum(axis=1) <= 1)
            np.testing.assert_array_equal(np.sort(row), expected)
