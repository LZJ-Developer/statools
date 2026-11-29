"""Finding an entry point by question, not by name.

The registry holds what each tool *is* (signature, parameters, docstring);
``_skill.ROUTES`` holds which question each one answers. Search joins the two,
so an agent that does not yet know the lab's method names still reaches one:
``search("velocity")`` ranks ``stavelo`` first because its route and summary
say "velocity", not because a synonym table somewhere said so.

Deliberately not embeddings. Fourteen cards do not need a model, and a
deterministic rank is a fact a unit test can hold: when a tool's wording
changes, its rank changes with it, and there is no second copy of the
vocabulary to drift.

    >>> statools.search("which genes mark the domains")
    [{'id': 'stamarker', ...}, ...]
    >>> statools.list_tools(category="mapping")
    [{'id': 'stalocator', ...}, {'id': 'stamapper', ...}, ...]
"""
from __future__ import annotations

import re

from statools._registry import TOOLS
from statools._skill import ROUTES

# Which family a tool belongs to: a fact about the method, not derivable from
# its signature, so it is written once, here. A tool missing from every family
# (or listed twice) fails `tests/quick/test_catalog.py` rather than silently
# dropping out of `list_tools(category=...)`.
CATEGORIES: dict[str, tuple[str, ...]] = {
    "domains": ("seareg", "stagate", "stamarker", "stax"),
    "integration": ("stacame", "staligner", "stamo"),
    "mapping": ("stalocator", "stamapper", "stascan"),
    "reconstruction": ("stadiffuser", "stage"),
    "dynamics": ("stavag", "stavelo"),
}

# Query words that carry no signal here. A method card says "the", "a section",
# "this" constantly; matching those ranks nothing and would make every query
# return every tool.
_STOP = frozenset({
    "a", "an", "the", "of", "for", "to", "in", "on", "with", "and", "or",
    "is", "are", "was", "be", "do", "does", "can", "i", "my", "me", "this",
    "that", "these", "those", "it", "its", "which", "what", "where", "when",
    "how", "tool", "tools", "method", "methods", "section", "sections",
    "slice", "slices", "spot", "spots", "data",
})

# Hyphens separate words ("cross-species" is "cross" and "species"); a single
# letter is noise, since it matches unrelated ids.
_TERM = re.compile(r"[a-z0-9][a-z0-9_.+]*")


def category_of(tool_id: str) -> str:
    for name, ids in CATEGORIES.items():
        if tool_id in ids:
            return name
    raise KeyError(f"{tool_id!r} is in no category; add it to CATEGORIES")


def _card(tool_id: str) -> dict:
    spec = TOOLS[tool_id]
    question, why = ROUTES[tool_id]
    return {"id": tool_id, "summary": spec["summary"],
            "category": category_of(tool_id), "question": question,
            "why": why, "doc": spec["doc"]}


def list_tools(category: str | None = None) -> list[dict]:
    """Every entry point, or one family of them, as ``id``/``summary``/``category``.

    Sorted by id so two calls cannot disagree, and no scoring: this is the
    inventory, ``search`` is the ranking.
    """
    if category is not None and category not in CATEGORIES:
        known = ", ".join(sorted(CATEGORIES))
        raise KeyError(f"no category {category!r}; known: {known}")
    ids = sorted(TOOLS)
    return [{"id": t, "summary": TOOLS[t]["summary"], "category": category_of(t)}
            for t in ids if category is None or category_of(t) == category]


def _score(terms: list[str], phrase: str, card: dict) -> int:
    """Weighted substring hits: the id first, then the routing prose.

    The id is what a caller types, the route and summary are what an agent
    describes its question with, and the docstring is detail. A hit in the id
    is worth as much as a hit in four other fields, which is what makes
    ``search("stax")`` land on ``stax`` rather than on everything that mentions
    a VAE.
    """
    fields = ((card["id"].lower(), 8), (card["question"].lower(), 4),
              (card["summary"].lower(), 4), (card["category"].lower(), 3),
              (card["doc"].lower(), 1))
    score = sum(weight for text, weight in fields for t in terms if t in text)
    if len(phrase) > 3:
        score += sum(weight for text, weight in fields if phrase in text)
    return score


def search(query: str, k: int | None = 5) -> list[dict]:
    """Rank entry points by how well their card matches ``query``.

    ``k=None`` returns every tool that matched at all; an unmatched query
    returns ``[]`` -- an empty list is the honest answer, and the caller can
    fall back to ``list_tools()``.
    """
    phrase = " ".join(query.lower().replace("-", " ").split())
    terms = sorted({t for t in _TERM.findall(phrase)
                    if t not in _STOP and len(t) > 1})
    if not terms and len(phrase) <= 3:
        return []
    scored = []
    for tool_id in sorted(TOOLS):
        score = _score(terms, phrase, _card(tool_id))
        if score > 0:
            card = _card(tool_id)
            # ``cost`` rides along because it is what an agent weighs between
            # two hits that both answer the question; the rest of the card is
            # one `schema <tool>` away, where the caller has already chosen.
            scored.append((-score, tool_id, {
                "id": tool_id, "summary": card["summary"],
                "category": card["category"],
                "question": card["question"],
                "cost": TOOLS[tool_id]["card"]["cost"], "score": score}))
    scored.sort(key=lambda row: (row[0], row[1]))
    hits = [row[2] for row in scored]
    return hits if k is None else hits[:int(k)]
