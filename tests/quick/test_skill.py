"""The agent skill is rendered from the registry, never hand-written.

A skill is a document an agent reads before it calls anything, so it is a
contract in the same sense the schema is: a page that names a parameter the
signature does not have, or omits a tool the registry exposes, teaches the agent
a wrong call. Rendering the pages from `TOOLS` makes that impossible by
construction; these tests hold the committed copy to what a render produces now.
"""
from pathlib import Path

from statools._registry import TOOLS
from statools._skill import ROUTES, check_skill, render_skill

ROOT = Path(__file__).resolve().parents[2]
SKILL = ROOT / "skills" / "statools"


def test_every_registered_tool_has_a_reference_page():
    files = render_skill()
    for tid in TOOLS:
        assert f"references/{tid}.md" in files, tid


def test_the_router_lists_every_tool_and_no_others():
    skill = render_skill()["SKILL.md"]
    for tid in TOOLS:
        assert f"`{tid}`" in skill, tid
    for tid in ROUTES:
        assert tid in TOOLS, f"{tid} has a router row but no entry point"


def test_the_committed_skill_is_what_the_registry_renders():
    # A stale copy is the drift this module exists to prevent: the agent reads
    # the file, not the signature.
    assert check_skill(SKILL) == []


def test_the_skill_announces_itself_to_a_model():
    text = (SKILL / "SKILL.md").read_text(encoding="utf-8")
    assert text.startswith("---\n")
    front = text.split("---\n")[1]
    assert "name: statools" in front
    description = next(line for line in front.splitlines()
                       if line.startswith("description:"))
    assert "Use when" in description, "the trigger branches belong in the description"


def test_a_parameter_reaches_its_page_with_range_and_note():
    page = render_skill()["references/stagate.md"]
    radius = next(p for p in TOOLS["stagate"]["params"] if p["name"] == "radius")
    assert "| `radius` |" in page
    assert f"{radius['ge']} .. {radius['le']}" in page
    assert radius["note"][:40] in page


def test_the_page_says_what_the_tool_is_not_for():
    for tid in TOOLS:
        page = render_skill()["references/" + tid + ".md"]
        assert "## Not for" in page, tid
        assert "## Writes" in page, tid


def test_the_body_and_the_description_stay_within_their_budgets():
    # Claude Code loads the description on every turn and truncates the pair at
    # 1,536 characters; the body is recommended to stay under 500 lines. Both
    # budgets are about what the agent has room to read, so they are checked
    # here rather than left to a reviewer's eye.
    text = (SKILL / "SKILL.md").read_text(encoding="utf-8")
    front = text.split("---\n")[1]
    description = next(line.split(":", 1)[1].strip() for line in front.splitlines()
                       if line.startswith("description:"))
    assert len(description) <= 1024, len(description)
    assert len(text.splitlines()) < 500, len(text.splitlines())


def test_a_choice_becomes_a_basis_on_the_page():
    # `n_domains` has no computable basis; the page must say so and name what
    # evidence would settle it, or an agent changes it silently.
    page = render_skill()["references/stagate.md"]
    assert "## Choosing the defaults" in page
    assert "no computable basis" in page
    # `radius` is a scale of a measured quantity, and both the source and the
    # aim travel -- a factor without the measurement it multiplies is a guess.
    assert "the measured `nn_p50`" in page


def test_basis_travels_in_the_schema_too():
    from statools._registry import schema

    params = {p["name"]: p for p in schema("seareg")["params"]}
    assert params["spatial_weight"]["basis"]["kind"] == "lookup"
    assert params["spatial_neighbors"]["basis"]["from"] == "nn_min"
