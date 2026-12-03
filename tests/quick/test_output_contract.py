"""The output half of the contract: the result class and the AnnData slots.

The schema emits parameters from the signature; what a call hands back is the
other half. An agent that has to parse prose to learn the result cannot chain
two tools or cite a number's provenance, so every tool must say both the
dataclass it returns and the slots it writes.
"""
from statools import _skill, describe
from statools._cards import CARDS, Fidelity
from statools._registry import TOOLS


def test_every_tool_emits_its_result_fields():
    for tid, spec in TOOLS.items():
        assert spec["result"], tid
        assert spec["result"]["type"].endswith("Result"), tid
        names = [f["name"] for f in spec["result"]["fields"]]
        assert "summary" in names, (tid, names)
        assert "provenance" in names, (tid, names)


def test_every_tool_emits_the_anndata_slots_it_writes():
    for tid, spec in TOOLS.items():
        writes = spec["writes"]
        assert writes, tid
        for entry in writes:
            assert entry["slot"] in (
                "obs", "obsm", "layers", "uns", "var", "varm", "obsp"), tid
            assert entry["key"], tid
        # The one slot every object form leaves, whatever else it writes.
        assert any(e["slot"] == "uns" and e["key"] == "statools"
                   for e in writes), tid


def test_describe_and_the_registry_are_one_object():
    from statools import stagate

    spec = describe(stagate)
    assert spec["result"] == TOOLS["stagate"]["result"]
    assert spec["writes"] == TOOLS["stagate"]["writes"]


def test_the_rendered_page_lists_both_forms():
    page = _skill.render_skill()[f"{_skill.SKILL_DIR}/references/stacame.md"]
    assert "## What you get" in page
    assert "StacameResult" in page
    assert "obsm['X_stacame']" in page


def test_every_card_carries_a_parity_class():
    for tid, card in CARDS.items():
        assert card.fidelity.klass in Fidelity.CLASSES, tid
        assert card.fidelity.note.strip(), tid
        assert card.fidelity.evidence.startswith("docs/acceptance.md"), tid
    # The schema and the catalogue read the same card.
    assert TOOLS["stacame"]["card"]["fidelity"]["class"] == "within_spread"
