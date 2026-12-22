"""Host-side contract of the four user-level verbs (ADR 0013).

No model runs here: these checks cover registration, schema, Link registration
and every refusal path that must fire before a GPU method is invoked. The
numeric direct-vs-verb comparison lives in ``tests/check_verbs.py``.
"""
import numpy as np

import statools
from statools import _links
from statools._registry import schema
from statools.errors import ToolError


class _Obj:
    """A duck-typed AnnData-like object, enough for Link and parameter checks."""

    def __init__(self, links=None):
        gx, gy = np.meshgrid(np.arange(12) * 100.0, np.arange(10) * 100.0)
        coords = np.stack([gx.ravel(), gy.ravel()], axis=1)
        self.X = np.zeros((coords.shape[0], 8), np.float32)
        self.obs = {}
        self.obsm = {"spatial": coords}
        self.layers = {}
        self.uns = {} if links is None else {
            "statools": {"links": dict(links)}}
        self.n_obs = coords.shape[0]
        self.n_vars = 8


def _raises(fn):
    try:
        fn()
    except ToolError as exc:
        return exc
    raise AssertionError("expected ToolError")


def test_verbs_are_exported_and_schema_lists_registered_methods():
    for name in ("link", "domain", "align", "dynamics"):
        assert name in statools.__all__ and hasattr(statools, name)
    verbs = {v["id"]: v for v in schema()["verbs"]}
    assert sorted(verbs) == ["align", "domain", "dynamics", "link"]
    assert [m["id"] for m in verbs["domain"]["methods"]] == [
        "seareg", "stagate", "stamarker", "stax"]
    method_param = next(p for p in verbs["domain"]["params"]
                        if p["name"] == "method")
    assert method_param["enum"] == [
        "seareg", "stagate", "stamarker", "stax"]
    assert [m["id"] for m in verbs["align"]["methods"]] == [
        "stacame", "staligner", "stalocator", "stamapper", "stamo",
        "stascan"]
    assert [m["id"] for m in verbs["dynamics"]["methods"]] == [
        "stadiffuser", "stage", "stavag", "stavelo"]
    assert verbs["link"]["link_types"] == [
        "spatial", "slice", "species", "modality", "reference", "image",
        "learned"]
    assert {"stagate", "stax"} <= {t["id"] for t in schema()["tools"]}
    assert schema("domain")["id"] == "domain"


def test_link_registers_a_descriptor_without_edges():
    obj = _Obj()
    out = statools.link(obj, radius=150)
    assert out is obj
    descriptor = obj.uns["statools"]["links"]["spatial"]
    assert descriptor["link_type"] == "spatial"
    assert descriptor["key"] == "spatial"
    assert descriptor["params"] == {"radius": 150}
    assert "edges" not in descriptor
    assert descriptor["source"]["key"] == "spatial"
    assert descriptor["target"] == {"same": True}
    assert _links.links_of(obj)["spatial"] is descriptor
    _links.assert_h5ad_safe(descriptor)


def test_link_is_idempotent_and_rejects_a_changed_descriptor():
    obj = _Obj()
    statools.link(obj, radius=150)
    statools.link(obj, radius=150)
    assert len(obj.uns["statools"]["links"]) == 1
    exc = _raises(lambda: statools.link(obj, radius=151))
    assert exc.code == "link_key_exists"
    assert exc.fix
    assert obj.uns["statools"]["links"]["spatial"]["params"] == {
        "radius": 150}


def test_link_accepts_a_float_radius_for_methods_that_declare_one():
    obj = _Obj()
    statools.link(obj, radius=150.5)
    descriptor = obj.uns["statools"]["links"]["spatial"]
    assert descriptor["params"] == {"radius": 150.5}
    _links.assert_h5ad_safe(descriptor)


def test_link_derives_a_radius_when_it_is_omitted():
    obj = _Obj()
    statools.link(obj)
    descriptor = obj.uns["statools"]["links"]["spatial"]
    assert descriptor["params"] == {"radius": 200}


def test_link_refuses_bad_input_and_bad_parameters():
    obj = _Obj()
    exc = _raises(lambda: statools.link({"x": obj.X}, radius=150))
    assert exc.code == "unsupported_input"
    exc = _raises(lambda: statools.link(obj, link_type="slice"))
    assert exc.code == "invalid_parameter" and "edges" in exc.fix
    exc = _raises(lambda: statools.link(obj, radius=150, k=4))
    assert exc.code == "invalid_parameter" and exc.fix
    exc = _raises(lambda: statools.link(obj, radius=150, spatial_key="nope"))
    assert exc.code == "missing_spatial" and exc.fix
    exc = _raises(lambda: statools.link(obj, radius=0))
    assert exc.code == "invalid_parameter" and exc.fix
    exc = _raises(lambda: statools.link(obj, radius=float("nan")))
    assert exc.code == "invalid_parameter" and exc.fix


def test_domain_missing_link_refuses_before_compute():
    obj = _Obj()
    exc = _raises(lambda: statools.domain(obj, method="stagate",
                                          n_epochs=10))
    assert exc.code == "missing_link"
    assert "statools.link" in exc.fix
    assert exc.retry_with["link_type"] == "spatial"
    assert exc.retry_with["spatial_key"] == "spatial"
    assert exc.retry_with["radius"] == 200


def test_domain_refuses_unknown_method_and_unsupported_input():
    obj = _Obj()
    exc = _raises(lambda: statools.domain(obj, method="nope"))
    assert exc.code == "unknown_method"
    assert "stagate" in exc.fix and "stax" in exc.fix
    exc = _raises(lambda: statools.domain(obj, method="staligner"))
    assert exc.code == "unknown_method"
    exc = _raises(lambda: statools.align(obj, method="stagate"))
    assert exc.code == "unknown_method"
    exc = _raises(lambda: statools.dynamics(obj, method="stamarker"))
    assert exc.code == "unknown_method"
    exc = _raises(lambda: statools.domain({"x": obj.X}, method="stagate"))
    assert exc.code == "unsupported_input"
    exc = _raises(lambda: statools.domain({"a": obj}, method="stagate"))
    assert exc.code == "unsupported_input"


def test_align_mapping_inputs_validate_objects_and_links_before_compute():
    a, b = _Obj(), _Obj()
    exc = _raises(lambda: statools.align({"RNA": a, "CT": b}, method="stamo"))
    assert exc.code == "missing_link" and "RNA" in exc.message
    exc = _raises(lambda: statools.align({"ref": a}, method="stalocator"))
    assert exc.code == "unsupported_input" and "section" in exc.fix
    exc = _raises(lambda: statools.align(
        {"ref": {"x": a.X}, "section": b}, method="stalocator"))
    assert exc.code == "unsupported_input"


def test_domain_refuses_link_parameters_and_invalid_method_parameters():
    obj = _Obj()
    statools.link(obj, radius=150)
    exc = _raises(lambda: statools.domain(obj, method="stagate", radius=100))
    assert exc.code == "invalid_parameter"
    assert "statools.link" in exc.fix
    exc = _raises(lambda: statools.domain(obj, method="stagate",
                                          spatial_key="spatial"))
    assert exc.code == "invalid_parameter"
    exc = _raises(lambda: statools.domain(obj, method="stagate", bogus=1))
    assert exc.code == "invalid_parameter" and "n_domains" in exc.fix
    exc = _raises(lambda: statools.domain(obj, method="stagate",
                                          hvg_flavor="nope"))
    assert exc.code == "invalid_parameter" and exc.fix
    exc = _raises(lambda: statools.domain(obj, method="stagate", n_epochs=1))
    assert exc.code == "invalid_parameter" and exc.fix
    exc = _raises(lambda: statools.domain(obj, method="stagate", n_hvg=10))
    assert exc.code == "invalid_parameter" and exc.fix
    exc = _raises(lambda: statools.domain(obj, method="stagate",
                                          key_added=""))
    assert exc.code == "invalid_parameter" and exc.fix


def test_domain_ambiguous_links_refuse_with_candidates():
    obj = _Obj()
    statools.link(obj, radius=150, key_added="a")
    statools.link(obj, radius=150, key_added="b")
    exc = _raises(lambda: statools.domain(obj, method="stagate"))
    assert exc.code == "ambiguous_link"
    assert "a" in exc.message and "b" in exc.message
    assert exc.retry_with == {"links": "a"}


def test_a_registered_custom_key_resolves_uniquely():
    obj = _Obj()
    statools.link(obj, radius=150, key_added="only")
    # Resolution succeeds; the method then refuses an invalid beta parameter
    # before any device work, proving the Link lookup did not fail.
    exc = _raises(lambda: statools.domain(obj, method="stagate",
                                          links="only", n_epochs=1))
    assert exc.code == "invalid_parameter"


def test_domain_refuses_a_stale_link_and_an_absent_explicit_key():
    obj = _Obj()
    statools.link(obj, radius=150)
    obj.obsm["spatial"] = obj.obsm["spatial"][:-1]
    exc = _raises(lambda: statools.domain(obj, method="stagate"))
    assert exc.code == "stale_link" and exc.fix
    fresh = _Obj()
    statools.link(fresh, radius=150)
    exc = _raises(lambda: statools.domain(fresh, method="stagate",
                                          links="absent"))
    assert exc.code == "missing_link" and exc.fix


def test_optional_links_resolve_or_yield_to_explicit_parameters():
    from statools import _methods
    from statools._verb_inputs import resolve_links_for, validate_params

    stacame = _methods.get("stacame")
    stamo = _methods.get("stamo")
    a, b = _Obj(), _Obj()
    statools.link(a, radius=150)
    statools.link(b, radius=150)
    exc = _raises(lambda: resolve_links_for(
        {"a": a, "b": b}, stacame, None, provided=set()))
    assert exc.code == "missing_link" and "homolog_map" in exc.message
    assert "species" in exc.fix

    statools.link({"a": a, "b": b}, link_type="species",
                  homolog_map={"human": ["h1"], "mouse": ["m1"]})
    kwargs, resolved = resolve_links_for(
        {"a": a, "b": b}, stacame, None, provided=set())
    assert kwargs["homolog_map"]["human"].tolist() == ["h1"]
    assert resolved["a"]["species"]["source"] == "default_key"
    assert resolved["b"]["species"]["key"] == "species"
    kwargs, resolved = resolve_links_for(
        {"a": a, "b": b}, stacame, None, provided={"homolog_map"})
    assert "homolog_map" not in kwargs and "species" not in resolved["a"]

    rna, ct = _Obj(), _Obj()
    statools.link(rna, radius=150)
    statools.link(ct, radius=150)
    kwargs, resolved = resolve_links_for(
        {"RNA": rna, "CT": ct}, stamo, None, provided=set())
    assert "guidance" not in kwargs and set(resolved["RNA"]) == {"spatial"}
    statools.link({"RNA": rna, "CT": ct}, link_type="modality",
                  guidance=[("RNA:0", "CT:0", 1.0, 1)])
    kwargs, resolved = resolve_links_for(
        {"RNA": rna, "CT": ct}, stamo, None, provided=set())
    assert kwargs["guidance"]["source"].tolist() == ["RNA:0"]
    assert resolved["RNA"]["modality"]["key"] == "modality"
    kwargs, resolved = resolve_links_for(
        {"RNA": rna, "CT": ct}, stamo, None, provided={"guidance"})
    assert "guidance" not in kwargs and "modality" not in resolved["RNA"]

    link_args = {"spatial_key", "radius"}
    validate_params(stamo, "stamo", {"guidance": [("RNA:0", "CT:0")]},
                    link_args, {"data"})
    validate_params(stacame, "stacame", {"homolog_map": {"a": ["g"]}},
                    link_args, {"data"})
    validate_params(stamo, "stamo", {}, link_args, {"data"})


def test_link_public_dispatch_covers_feature_and_explicit_types():
    a, b = _Obj(), _Obj()
    a.obs_names = np.array([f"a{i}" for i in range(a.n_obs)])
    statools.link(a, link_type="learned",
                  edges=[("a0", "a1", 0.5), ("a2", "a3")], key_added="edges")
    link = a.uns["statools"]["links"]["edges"]
    assert link["link_type"] == "learned"
    assert link["edges"]["source_idx"].tolist() == [0, 2]
    statools.link(a, link_type="reference",
                  edges=[("a0", 3)], key_added="one")
    assert a.uns["statools"]["links"]["one"]["edges"]["target_idx"].tolist() == [3]
    out = statools.link(a, link_type="spatial", precompute=True, radius=150)
    assert out is a
    assert "edges" in a.uns["statools"]["links"]["spatial"]
    exc = _raises(lambda: statools.link(
        {"a": a, "b": b}, link_type="slice", edges=[("a0", "a1")]))
    assert exc.code == "unsupported_input"
    exc = _raises(lambda: statools.link(
        {"a": a, "bad": {"x": 1}}, link_type="species",
        homolog_map={"human": ["g"]}))
    assert exc.code == "unsupported_input"
    exc = _raises(lambda: statools.link(a, radius=150, spatial_key="spatial",
                                        edges=[(0, 1)]))
    assert exc.code == "invalid_parameter"


def test_link_suggestion_only_on_missing_link():
    from unittest.mock import patch
    from statools import _links, _methods
    from statools._verb_inputs import resolve_links_for

    data = _Obj()
    statools.link(data, radius=150)
    method = _methods.get("stagate")
    with patch.object(_links, "suggest_link", wraps=_links.suggest_link) as suggest:
        resolve_links_for({"data": data}, method, None)
        resolve_links_for({"data": data}, method, "spatial")
        suggest.assert_not_called()
        exc = _raises(lambda: resolve_links_for({"data": data}, method, "absent"))
        assert exc.code == "missing_link" and exc.retry_with["link_type"] == "spatial"
        suggest.assert_called_once_with(data, "spatial")
