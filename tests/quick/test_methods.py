"""Pure host tests for the spatial-verb method registry (ADR 0013).

``_methods.py`` is the single declaration of what each method publishes and
which Link inputs it consumes.  These tests pin its validation rules, the
descriptor path traversal and the register/get/registered lookup semantics
without a device, numpy or any tool import.
"""
from __future__ import annotations

import dataclasses

import statools._methods as methods
from statools.errors import ToolError

WRITES = {"obs": {"label"}, "obsm": {"X_toy"}}


def _spec(**overrides):
    fields = {
        "verb": "domain",
        "method": "toy",
        "link_inputs": {
            "spatial": {"spatial_key": "source.key", "radius": "params.radius"},
        },
        "result_roles": {
            "label": ("obs", "label", False),
            "embedding": ("obsm", "X_toy", False),
        },
    }
    fields.update(overrides)
    return methods.MethodSpec(**fields)


def _runtime_error(fn, needle):
    try:
        fn()
    except RuntimeError as exc:
        text = str(exc)
        assert needle in text, f"expected {needle!r} in {text!r}"
        return text
    raise AssertionError(f"expected RuntimeError containing {needle!r}")


def _stale_error(spec, link_type, link):
    try:
        methods.link_arguments(spec, link_type, link)
    except ToolError as exc:
        assert exc.code == "stale_link"
        assert exc.fix == "rebuild the Link with statools.link(...)"
        assert exc.retry_with == {"link_type": link_type}
        assert exc.message
        return exc
    raise AssertionError("expected stale_link")


def test_verb_names_are_the_three_public_verbs():
    assert methods.VERB_NAMES == ("domain", "align", "dynamics")


def test_method_spec_is_a_frozen_dataclass():
    spec = _spec()
    assert dataclasses.is_dataclass(spec)
    try:
        spec.method = "changed"
    except dataclasses.FrozenInstanceError:
        pass
    else:
        raise AssertionError("MethodSpec must be frozen")


def test_validate_spec_accepts_a_covered_declaration():
    assert methods.validate_spec(_spec(), WRITES) is None


def test_validate_spec_accepts_list_targets_and_optional_writes():
    spec = methods.MethodSpec(
        verb="align",
        method="toy",
        link_inputs={},
        result_roles={
            "label": ["obs", "label", False],
            "map": ["obs", "map", True],
        },
    )
    writes = {"obs": ["label", "map"]}
    optional = {"obs": {"map"}}
    assert methods.validate_spec(spec, writes, optional) is None


def test_validate_spec_rejects_a_bad_verb():
    text = _runtime_error(
        lambda: methods.validate_spec(_spec(verb="cluster"), WRITES),
        "not one of")
    assert "cluster" in text


def test_validate_spec_rejects_empty_or_non_string_method():
    _runtime_error(
        lambda: methods.validate_spec(_spec(method=""), WRITES), "method")
    _runtime_error(
        lambda: methods.validate_spec(_spec(method=7), WRITES), "method")


def test_validate_spec_rejects_empty_result_roles():
    _runtime_error(
        lambda: methods.validate_spec(_spec(result_roles={}), {"obs": {"label"}}),
        "at least one role")


def test_validate_spec_rejects_an_undeclared_result_target():
    _runtime_error(
        lambda: methods.validate_spec(_spec(), {"obs": {"label"}}),
        "not declared in writes")


def test_validate_spec_rejects_an_uncovered_write_key():
    writes = {"obs": {"label"}, "obsm": {"X_toy", "orphan"}}
    text = _runtime_error(
        lambda: methods.validate_spec(_spec(), writes), "does not cover")
    assert "orphan" in text


def test_validate_spec_rejects_a_write_covered_twice():
    spec = _spec(result_roles={
        "label": ("obs", "label", False),
        "label_copy": ("obs", "label", False),
    })
    text = _runtime_error(
        lambda: methods.validate_spec(spec, {"obs": {"label"}}), "more than once")
    assert "label_copy" in text


def test_validate_spec_rejects_a_duplicate_role_name():
    class _RepeatedRoles(dict):
        def __init__(self):
            super().__init__({"label": ("obs", "label", False)})

        def items(self):
            return [("label", ("obs", "label", False)),
                    ("label", ("obs", "label", False))]

    spec = _spec(result_roles=_RepeatedRoles())
    _runtime_error(
        lambda: methods.validate_spec(spec, {"obs": {"label"}}), "more than once")


def test_validate_spec_rejects_optional_flag_mismatches_both_ways():
    required_but_optional = _spec()
    _runtime_error(
        lambda: methods.validate_spec(
            required_but_optional, WRITES, {"obs": {"label"}}),
        "listed in optional")
    optional_but_required = _spec(result_roles={
        "label": ("obs", "label", True),
        "embedding": ("obsm", "X_toy", False),
    })
    _runtime_error(
        lambda: methods.validate_spec(optional_but_required, WRITES),
        "optional but")


def test_validate_spec_rejects_an_optional_key_not_in_writes():
    _runtime_error(
        lambda: methods.validate_spec(_spec(), WRITES, {"obs": {"ghost"}}),
        "not declared in writes")


def test_validate_spec_rejects_bad_slots():
    bad_role = _spec(result_roles={
        "label": ("foo", "label", False),
        "embedding": ("obsm", "X_toy", False),
    })
    _runtime_error(
        lambda: methods.validate_spec(bad_role, WRITES), "invalid slot")
    _runtime_error(
        lambda: methods.validate_spec(_spec(), {"nope": {"x"}}), "invalid slot")
    writes_bad_slot = {"bogus": {"x", "label"}, "obsm": {"X_toy"}}
    _runtime_error(
        lambda: methods.validate_spec(_spec(), writes_bad_slot), "invalid slot")


def test_validate_spec_rejects_malformed_role_targets():
    for target in (("obs", "label"), ("obs", "", False),
                   ("obs", "label", "no"), ("obs", 3, False)):
        spec = _spec(result_roles={"label": target, "embedding": ("obsm", "X_toy", False)})
        try:
            methods.validate_spec(spec, WRITES)
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"target {target!r} was accepted")


def test_validate_spec_rejects_bad_link_inputs():
    cases = (
        [],
        {"spatial": ["source.key"]},
        {"spatial": {"spatial_key": 3}},
        {"spatial": {"spatial_key": ""}},
        {"spatial": {"spatial_key": "source..key"}},
        {"": {"spatial_key": "source.key"}},
        {"spatial": {"": "source.key"}},
    )
    for bad in cases:
        spec = _spec(link_inputs=bad)
        try:
            methods.validate_spec(spec, WRITES)
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"link_inputs {bad!r} was accepted")


def test_primary_role_is_the_first_inserted_role():
    spec = _spec(result_roles={
        "embedding": ("obsm", "X_toy", False),
        "label": ("obs", "label", False),
    })
    assert methods.primary_role(spec) == "embedding"


def test_link_arguments_walks_dotted_paths_through_dicts():
    spec = _spec(link_inputs={
        "spatial": {
            "spatial_key": "source.key",
            "radius": "params.radius",
            "frame": "source.frame.name",
        },
    })
    link = {
        "source": {"key": "spatial", "frame": {"name": "tissue"}},
        "params": {"radius": 8, "k": 6},
        "other": {"x": 1},
    }
    assert methods.link_arguments(spec, "spatial", link) == {
        "spatial_key": "spatial", "radius": 8, "frame": "tissue"}


def test_link_arguments_returns_empty_for_unknown_link_type():
    spec = _spec()
    assert methods.link_arguments(spec, "species", {"source": {}}) == {}
    assert methods.link_arguments(spec, "species", None) == {}


def test_link_arguments_raises_stale_link_on_missing_or_undict_path():
    spec = _spec()
    exc = _stale_error(spec, "spatial", {"source": {"key": "spatial"}})
    assert "params.radius" in exc.message
    _stale_error(spec, "spatial", {"source": {"key": "spatial"}, "params": 8})
    _stale_error(spec, "spatial", {"source": {"key": "spatial"}, "params": {"r": 8}})
    _stale_error(spec, "spatial", {"source": {"key": "spatial"}, "params": None})
    _stale_error(spec, "spatial", [("source", {"key": "spatial"})])


def test_register_get_and_lookup_round_trip():
    snapshot = dict(methods._REGISTRY)
    module = __name__
    try:
        one = _spec(method="_tmp_method_a")
        two = _spec(method="_tmp_method_b", verb="align",
                    result_roles={"label": ("obs", "label", False)})
        writes_one = {"obs": {"label"}, "obsm": {"X_toy"}}
        assert methods.register(one, writes_one, module=module) is one
        assert methods.register(two, {"obs": {"label"}}, module=module) is two
        assert methods.get("_tmp_method_a") is one
        assert methods.get("_tmp_method_missing") is None
        assert one in methods.registered("domain")
        assert two in methods.registered("align")
        assert one in methods.registered()
        ids = methods.methods_for("align")
        assert list(ids) == sorted(ids)
        assert "_tmp_method_b" in ids
        assert list(methods.methods_for("domain")) == sorted(methods.methods_for("domain"))

        replacement = _spec(method="_tmp_method_a",
                            result_roles={"label": ("obs", "label", False)})
        writes_label = {"obs": {"label"}}
        assert methods.register(replacement, writes_label, module=module) is replacement
        assert methods.get("_tmp_method_a") is replacement

        other = _spec(method="_tmp_method_a",
                      result_roles={"label": ("obs", "label", False)})
        _runtime_error(
            lambda: methods.register(other, writes_label, module="not.the.owner"),
            "already registered")
        assert methods.get("_tmp_method_a") is replacement

        bad = _spec(method="_tmp_method_bad", verb="nope")
        _runtime_error(
            lambda: methods.register(bad, writes_label, module=module),
            "not one of")
        assert methods.get("_tmp_method_bad") is None
    finally:
        methods._REGISTRY.clear()
        methods._REGISTRY.update(snapshot)


def test_optional_links_are_validated_and_map_method_kwargs():
    spec = _spec(optional_links={
        "species": {"homolog_map": "params.homolog_map"}})
    assert methods.validate_spec(spec, WRITES) is None
    assert methods.link_arguments(
        spec, "species", {"params": {"homolog_map": {"h": [1]}}}) == {
        "homolog_map": {"h": [1]}}
    assert methods.link_arguments(spec, "modality", {}) == {}
    bad = _spec(optional_links={
        "spatial": {"radius": "params.radius"}})
    _runtime_error(lambda: methods.validate_spec(bad, WRITES),
                   "optional_links repeats")
    bad_shape = _spec(optional_links={"species": {"homolog_map": ""}})
    _runtime_error(lambda: methods.validate_spec(bad_shape, WRITES),
                   "optional_links")
