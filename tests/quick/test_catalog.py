"""The catalog an agent searches before it knows the lab's method names.

``search`` and ``list_tools`` rank and enumerate the same cards the skill
renders, so a hit cannot name a tool the skill does not describe, and a new
entry point appears in both on the next render. What is asserted here is the
join: every registered tool has exactly one category, the ranking puts the
obvious name first for a handful of questions an agent actually asks, and an
unmatched query comes back empty rather than inventing a best match.
"""
import statools
from statools._catalog import CATEGORIES, category_of, list_tools, search
from statools._registry import TOOLS


def test_every_registered_tool_has_exactly_one_category():
    seen = [t for ids in CATEGORIES.values() for t in ids]
    assert sorted(seen) == sorted(TOOLS), (sorted(seen), sorted(TOOLS))
    assert len(seen) == len(set(seen)), "a tool is listed in two categories"
    assert all(category_of(t) in CATEGORIES for t in TOOLS)


def test_an_unknown_category_is_refused_with_the_known_ones():
    try:
        list_tools(category="nope")
    except KeyError as exc:
        assert "domains" in str(exc) and "mapping" in str(exc), str(exc)
    else:
        raise AssertionError("an unknown category was accepted")


def test_list_tools_is_sorted_and_the_category_filter_is_exact():
    every = list_tools()
    assert [t["id"] for t in every] == sorted(TOOLS)
    assert every[0]["category"] in CATEGORIES and every[0]["summary"]
    mapping = [t["id"] for t in list_tools("mapping")]
    assert mapping == ["stalocator", "stamapper", "stascan"], mapping


def test_search_puts_the_obvious_entry_point_first():
    cases = {
        "velocity": "stavelo",
        "motif": "seareg",
        "H&E patches": "stascan",
        "simulate a slice": "stadiffuser",
        "cross-species": "stacame",
    }
    for query, want in cases.items():
        got = search(query)
        assert got and got[0]["id"] == want, (query, [h["id"] for h in got])


def test_a_name_finds_its_tool_and_returns_the_card_fields():
    hit = search("stax")[0]
    assert hit["id"] == "stax" and hit["score"] > 0
    assert set(hit) == {"id", "summary", "category", "question", "cost",
                        "score"}
    assert hit["category"] == category_of("stax")


def test_k_limits_and_an_unmatched_query_is_empty():
    assert len(search("domains", k=2)) == 2
    assert len(search("domains", k=None)) > 2
    assert search("zzzqqqxvv") == []
    assert search("the of a") == []


def test_ranking_is_deterministic():
    first = [h["id"] for h in search("spatial domains across slices", k=None)]
    second = [h["id"] for h in search("spatial domains across slices", k=None)]
    assert first == second


def test_the_public_names_are_exported():
    for name in ("search", "list_tools", "CATEGORIES"):
        assert name in statools.__all__ and hasattr(statools, name)
