"""The card: what an entry point says it is *not* for, before it is called.

A signature accepts anything of the right type. These checks hold the part of
the contract a signature cannot carry -- the wrong input, the plausible wrong
number, and the price -- and hold it on every surface that reads the card, so
the schema an agent queries, the catalogue it searches and the skill it loads
cannot disagree about the same tool.
"""
from statools import _catalog, _skill
from statools._cards import CARDS, not_for_of
from statools._registry import TOOLS, schema
from statools.errors import CODES


def test_every_registered_tool_has_a_card_and_no_card_is_orphaned():
    assert sorted(CARDS) == sorted(TOOLS)


def test_a_card_answers_all_three_questions():
    for tid, card in CARDS.items():
        assert card.question.strip(), tid
        assert card.why.strip(), tid
        assert card.fails_as, tid
        assert card.cost.strip(), tid


def test_not_for_comes_from_the_docstring_not_a_second_copy():
    # The sentence already lives next to the code; a card copy would be the one
    # that drifts. Every docstring's section has to parse to at least one bullet.
    for tid, spec in TOOLS.items():
        bullets = not_for_of(spec["doc"])
        assert bullets, tid
        assert spec["card"]["not_for"] == bullets, tid
        assert not hasattr(CARDS[tid], "not_for")


def test_the_schema_an_agent_reads_carries_the_card():
    spec = schema("stagate")
    assert spec["card"]["cost"]
    assert any("stamarker" in line for line in spec["card"]["not_for"])
    assert schema()["tools"][0]["card"]


def test_the_catalogue_hit_carries_the_cost_so_triage_needs_one_call():
    hits = _catalog.search("domains")
    assert hits
    assert all(h["cost"] for h in hits)


def test_the_rendered_reference_page_opens_with_the_card():
    page = _skill.render_skill()[f"{_skill.SKILL_DIR}/references/seareg.md"]
    assert "## Before you run this" in page
    assert "Not for" in page and "A wrong answer looks like" in page
    assert CARDS["seareg"].cost in page


def test_an_unregistered_card_fails_loudly():
    from statools._cards import card_for

    try:
        card_for("not_a_tool")
    except KeyError as exc:
        assert "statools._cards.CARDS" in str(exc)
    else:
        raise AssertionError("a missing card must not pass silently")


def test_every_card_names_what_the_input_must_carry():
    for tid, card in CARDS.items():
        assert card.requires, tid
        for text, code in card.requires:
            assert text.strip(), tid
            # A code here is a promise: the tool refuses with that code, and
            # `errors.CODES` is where the codes live. A needs row with no code
            # says plainly that nothing enforces it.
            if code is not None:
                assert code in CODES, (tid, code)


def test_the_schema_carries_the_requirement_and_its_refusal():
    requires = schema("stamapper")["card"]["requires"]
    assert any(r["refused_as"] == "missing_labels_key" for r in requires)


def test_the_rendered_page_says_what_the_input_must_carry():
    page = _skill.render_skill()[f"{_skill.SKILL_DIR}/references/stavelo.md"]
    assert "The input must carry" in page
    assert "refused as `missing_velocity_layers`" in page
