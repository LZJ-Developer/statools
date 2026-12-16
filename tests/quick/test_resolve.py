"""Link resolution and result-key naming are pure functions of their inputs.

These checks hold ADR 0013 §5.1 and §5.2: explicit links first, then the fixed
default key, then a unique compatible Link, then a structured refusal; and
result keys come only from the method spec, with ``key_added`` renaming the
primary role and cleanup derived from the same role table.
"""
from copy import deepcopy
from types import SimpleNamespace

from statools._resolve import DEFAULT_LINK_KEYS, cleanup_keys, resolve_link, role_keys
from statools.errors import ToolError


def _raises(fn):
    try:
        fn()
    except ToolError as exc:
        return exc
    raise AssertionError("expected a ToolError")


def _spec():
    return SimpleNamespace(
        method="stagate",
        result_roles={
            "domain": ("obs", "domain", False),
            "embedding": ("obsm", "X_stagate", False),
            "summary": ("uns", "summary", True),
        },
    )


def _links():
    return {
        "spatial": {"link_type": "spatial", "params": {"radius": 30.0}},
        "slice": {"link_type": "slice", "params": {"n_slices": 4}},
        "geo_alt": {"link_type": "spatial", "params": {"radius": 50.0}},
    }


def test_default_link_keys_are_fixed():
    assert DEFAULT_LINK_KEYS == {
        "spatial": "spatial", "slice": "slice", "species": "species",
        "modality": "modality", "reference": "reference", "image": "image",
        "learned": "learned"}


def test_explicit_link_key_string_selects_it():
    out = resolve_link(_links(), "slice", "slice")
    assert out == {"source": "explicit", "key": "slice", "link_type": "slice",
                   "params": {"n_slices": 4}}


def test_explicit_link_mapping_selects_its_key():
    out = resolve_link(_links(), "spatial", {"spatial": "geo_alt"})
    assert out["source"] == "explicit"
    assert out["key"] == "geo_alt"
    assert out["params"] == {"radius": 50.0}


def test_fixed_default_key_beats_a_unique_candidate():
    # "spatial" exists, plus "geo_alt" is also compatible: the fixed key wins.
    out = resolve_link(_links(), "spatial")
    assert out["source"] == "default_key"
    assert out["key"] == "spatial"


def test_unique_compatible_link_is_used_without_a_default():
    links = {"geo_a": {"link_type": "spatial", "params": {"radius": 10.0}},
             "slice": {"link_type": "slice", "params": {}}}
    out = resolve_link(links, "spatial")
    assert out == {"source": "unique", "key": "geo_a", "link_type": "spatial",
                   "params": {"radius": 10.0}}


def test_ambiguous_links_name_sorted_candidates_and_offer_the_first():
    links = {"zeta": {"link_type": "spatial", "params": {}},
             "alpha": {"link_type": "spatial", "params": {}}}
    exc = _raises(lambda: resolve_link(links, "spatial"))
    assert exc.code == "ambiguous_link"
    assert "'alpha', 'zeta'" in exc.message
    assert exc.fix == "choose a Link with links=<key>"
    assert exc.retry_with == {"links": "alpha"}


def test_missing_link_passes_retry_with_and_defaults_it():
    links = {"slice": {"link_type": "slice", "params": {}}}
    exc = _raises(lambda: resolve_link(links, "spatial"))
    assert exc.code == "missing_link"
    assert exc.retry_with == {"link_type": "spatial"}
    assert exc.fix == "call statools.link(data, link_type='spatial', ...)"

    repair = {"radius": 40.0}
    exc = _raises(lambda: resolve_link(links, "spatial", retry_with=repair))
    assert exc.retry_with == {"radius": 40.0}
    assert exc.retry_with is not repair


def test_explicit_unknown_key_is_missing_link():
    exc = _raises(lambda: resolve_link(_links(), "spatial", "absent"))
    assert exc.code == "missing_link"
    assert "absent" in exc.message
    assert exc.retry_with == {"link_type": "spatial"}
    assert exc.fix


def test_explicit_wrong_link_type_is_invalid_parameter():
    links = {"spatial": {"link_type": "slice", "params": {}}}
    exc = _raises(lambda: resolve_link(links, "spatial", "spatial"))
    assert exc.code == "invalid_parameter"
    assert exc.fix == "select a Link of this link_type or register one"


def test_malformed_explicit_links_are_invalid_parameter():
    assert _raises(lambda: resolve_link(_links(), "spatial", 123)).code == "invalid_parameter"
    assert _raises(lambda: resolve_link(_links(), "spatial", "")).code == "invalid_parameter"
    assert _raises(lambda: resolve_link(_links(), "spatial", {})).code == "invalid_parameter"
    assert _raises(lambda: resolve_link(_links(), "spatial",
                                        {"spatial": 7})).code == "invalid_parameter"
    assert _raises(lambda: resolve_link(_links(), "spatial",
                                        {"slice": "slice"})).code == "invalid_parameter"
    exc = _raises(lambda: resolve_link(_links(), "spatial", 123))
    assert exc.fix == "pass links as a Link key string or {link_type: key}"


def test_invalid_link_type_is_invalid_parameter():
    assert _raises(lambda: resolve_link(_links(), None)).code == "invalid_parameter"
    assert _raises(lambda: resolve_link(_links(), "")).code == "invalid_parameter"
    assert _raises(lambda: resolve_link(_links(), 5)).code == "invalid_parameter"


def test_links_table_and_descriptors_are_not_mutated():
    links = _links()
    snapshot = deepcopy(links)
    out = resolve_link(links, "spatial")
    out["params"]["radius"] = 999.0
    assert links == snapshot
    assert links["spatial"]["params"] == {"radius": 30.0}


def test_role_keys_default_to_role_method():
    keys = role_keys(_spec())
    assert keys == {
        "domain": ("obs", "domain_stagate"),
        "embedding": ("obsm", "embedding_stagate"),
        "summary": ("uns", "summary_stagate"),
    }


def test_key_added_renames_only_the_primary_role():
    keys = role_keys(_spec(), "custom_domain")
    assert keys == {
        "domain": ("obs", "custom_domain"),
        "embedding": ("obsm", "embedding_stagate"),
        "summary": ("uns", "summary_stagate"),
    }


def test_invalid_key_added_is_invalid_parameter():
    assert _raises(lambda: role_keys(_spec(), "")).code == "invalid_parameter"
    assert _raises(lambda: role_keys(_spec(), "   ")).code == "invalid_parameter"
    assert _raises(lambda: role_keys(_spec(), 5)).code == "invalid_parameter"
    assert _raises(lambda: role_keys(_spec(), [1])).code == "invalid_parameter"
    exc = _raises(lambda: role_keys(_spec(), ""))
    assert exc.fix == "pass a non-empty string key_added or omit it"


def test_cleanup_excludes_written_defaults():
    spec = _spec()
    targets = role_keys(spec)
    assert cleanup_keys(spec, targets) == []


def test_cleanup_collapses_renamed_primary_and_keeps_skipped_optional():
    spec = _spec()
    targets = role_keys(spec, "custom_domain")
    targets.pop("summary")  # optional role not written this call
    assert cleanup_keys(spec, targets) == [
        ("obs", "domain_stagate"),
        ("uns", "summary_stagate"),
    ]
