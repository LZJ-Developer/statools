"""The agent-facing skill, rendered from the registry.

An agent reaches a method through knowledge it already has: which method
answers this kind of question, when that method is the wrong one, and what its
result does and does not say. That knowledge is not a parameter list -- the
parameter list is emitted by `describe()` -- and it is the part a model is
worst at, because the lab's methods are rarer in the training corpus than the
defaults.

So this module renders a skill: ``SKILL.md`` routes a question to an entry
point, and ``references/<id>.md`` carries that tool's own contract. Both come
from the registry and from docstrings already written next to the code, so the
skill cannot say something a tool does not -- a method that gains a parameter
gains it in the reference on the next render, and a tool that is removed
disappears from both.

The rendered copy is a *plugin*, because that is the shape both ways of loading
it accept: Claude Code's `--plugin-dir` (and the Agent SDK's `plugins` option,
which is the same flag) reads ``.claude-plugin/plugin.json`` and looks for
``skills/<name>/SKILL.md``, while a personal install reads
``~/.claude/skills/<name>/SKILL.md``. A bare skill directory loads through one
and not the other, measured: `--plugin-dir` answered from it and the SDK
session listed no skill at all. So the plugin root ships, and `--install`
renders the personal layout from the same dict rather than copying it.

    python -m statools skill           # render into the package (src/statools/plugin)
    python -m statools skill --check   # exit 1 if the shipped copy is stale
    python -m statools skill --install # render to ~/.claude/skills/statools

The router row is the one hand-written part: "which question does this tool
answer" is judgement, not something a signature can be read for. It lives in
the tool's card (``statools._cards``), which the router and the reference page
both read -- there is no second table.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from statools._cards import SECTIONS
from statools._registry import TOOLS, VERBS

# The tutorial recipes ship inside the package: a user who installs the wheel
# has no repository, and the call sequence is method knowledge, not project
# documentation.
PACKAGE_RECIPES = Path(__file__).resolve().parent / "recipes"

# The skill ships inside the package, next to the registry it renders from: an
# install that cannot reach this repository still gets the document an agent
# reads. This is the plugin root -- the shape a host loads whole.
DEFAULT_ROOT = Path(__file__).resolve().parent / "plugin"

# Where a skill lives inside a plugin root, and where a personal install keeps
# one. The two differ by this one segment, which is why `bare()` exists.
SKILL_DIR = "skills/statools"
MANIFEST = ".claude-plugin/plugin.json"

#: The sentence a host shows to decide when to load this skill. The frontmatter
#: and the plugin manifest both quote it, so it is one string: the manifest
#: used to re-split the rendered header at the first ". ", which stopped at
#: "numpy and wgpu." -- a different width from the trigger the skill declares.
DESCRIPTION = ("Run the lab's spatial methods on a section -- spatial domains, "
               "the genes that mark those domains, cross-slice and "
               "cross-species correspondence, reference mapping -- through "
               "typed, torch-free entry points that need only numpy and wgpu. "
               "Use when the question is which domains a section has, which "
               "genes mark them, which region corresponds to which across "
               "slices or species, or where a reference label holds on a new "
               "slice, and the answer should be the lab's method rather than a "
               "scanpy or Seurat default.")

HEADER = ("---\nname: statools\ndescription: " + DESCRIPTION + "\n---\n\n"
          + """\
# statools

The lab's spatial methods, ported off torch. Each one is a typed function,
registered where it is defined, and callable with an AnnData-like object or a
plain dict. What makes them usable is not the list of methods but the contract
around them: parameters are emitted from the signature, a refusal is a code
with a repair, and every result says which numbers came from the data and which
came from the model.

## First run

```bash
pip install statools            # numpy + wgpu, about 47 MB
python -m statools doctor       # is there a Vulkan adapter on this machine?
```

`doctor` exits 0 only when a device answered. Without one, the fix it prints is
the install step -- the tools run on the GPU path and have no CPU fallback.

## The four steps

1. **Pick the method** from the table below. Done when you have one row and its
   "not for" clause does not describe your question. If no row reads like your
   question, rank the cards by your own words instead of guessing a name:
   `statools.search("the domains and the genes that mark them")` in Python, or
   `python -m statools find <words>` from a shell; `statools.list_tools(category=...)`
   lists one family (domains, integration, mapping, reconstruction, dynamics).
2. **Read its contract**: `python -m statools schema <id>`. Done when every
   parameter you pass came from that output, not from memory or a tutorial
   written against an older API -- and, for a default the tool's page lists
   under *Choosing the defaults*, when you can say what made your value right
   for this slice.
3. **Check its preconditions against the data you hold**: the coordinates key,
   the count matrix, `n_obs`. Done when each one is true on this object, or you
   have said which one is not.
4. **Call it, then read what it says.** A `ToolError` carries `code`, `fix` and
   `retry_with`: act on those and change the call. Done when, for every number
   you plan to report, you can say whether it is measured, model-inferred or
   absent.

Repeating the same call after a refusal is not a repair; the code says what to
change.

```python
import statools
res = statools.stagate({"x": counts, "coords": coords})
res.labels, res.provenance["params"]      # the partition, and what produced it
```

`n_domains` is omitted on purpose: left alone, the engine fits mclust EEE over
G in 4..12 and BIC keeps the maximum, and the summary carries the curve, the
margin and whether the choice counts as settled. Pass an int only when you have
a reason you can write down -- an annotation's level count, a stated prior --
because the record then says the caller chose it, and the number nobody will
defend is the one a reviewer asks about.

## Chaining two tools

A second call takes the object the first returned; nothing else is needed.
The record links them by content: when the second tool reads something the
first wrote (a label column, an embedding), its manifest lists the first's
fingerprint under `upstream_runs`. A number that travelled through two tools
can therefore name both records.

```python
import statools
statools.stagate(adata, n_domains=7)
statools.stamarker(adata, n_domains=7, truth_key="domain")
adata.uns["statools"]["runs"]["stamarker"]["upstream_runs"]
```

Two tools that merely share an object are not chained: several write
`obs['domain']`, and the link is a digest of what was read, not the order of
calls.

## What the numbers mean

Three kinds of quantity travel out of these tools, and mixing them is the way a
correct run becomes a wrong claim:

- **measured** -- read from the input (counts, coordinates, the peaks that
  survived a filter);
- **model-inferred** -- produced by the fitted model (domains, embeddings,
  correspondence scores);
- **absent** -- a quantity the port does not compute, reported as such rather
  than as zero. SEAREG's motif activity is the standing example.

A result's `summary` names which is which for that tool, and its `provenance`
records the parameters, the device and the upstream commit the numbers came
from. Quote both when the numbers go into a figure.

How closely each port matches the paper it reproduces is on its card as a
parity class (`exact`, `close`, `within_spread`, `structural`, `partial`);
`python -m statools acceptance` prints the table with the evidence pointer for
every entry point.

## Which method for which question

| The question | Entry point | Why this one |
| --- | --- | --- |
""")

PITFALLS = """
## Before you report a number

Each of these produces a result that looks fine and is not. The full list, with
the check that catches each one, is `docs/guide/usage-errors.md` in the repository.

- **The spots.** Score on the set the comparison uses, not every row in the
  file: 25 layer-less spots in DLPFC 151676 moved a tutorial's 19,954-edge
  graph to 23,495.
- **The order.** Normalise before subsetting, or the library size is computed
  on the wrong denominator. The HVG flavour and count belong to the tutorial:
  `seurat` and `seurat_v3` select different gene sets, they are not spellings
  of one choice.
- **The graph.** Message passing needs `G + I`; a neighbour mean must not have
  the self-loops, where a zero distance becomes a weight of 1e9 and the target
  turns into cancellation noise.
- **The budget.** A readout taken while the loss is still falling is still a
  number: STASCAN reads 0.72 at 50 epochs and 0.86 at 200.
- **The readout.** The clusterer is half the result -- one STAligner latent
  scores 0.32 under k-means and 0.57 under mclust EEE. Quote the engine.
- **The spread.** Two runs of one recipe can differ by ARI 0.57 while their
  Gram correlation is 0.98. Report the envelope, and do not call a difference
  smaller than it a finding.
"""

FOOTER = """
Registered here: {registered}

The other algorithm lines in this repository are engines, not entry points.
`python -m statools schema` is the complete list of what can be called today,
and a method that is missing from it cannot be run however well it is described.

## Each method's contract

{pages}
"""

REFERENCE_HEADER = """\
# {id}

{doc}
"""

PARAMS_HEADER = """
## Parameters

| name | type | default | range | what it is |
| --- | --- | --- | --- | --- |
"""

RECIPE_HEADING = "\n## The tutorial's path\n\n"

REFERENCE_FOOTER = """
## Where it lives

`{module}` -- the schema above is emitted from this signature, so
`python -m statools schema {id}` is the authoritative copy at call time.
"""


def _result_block(spec: dict) -> str:
    """What the call hands back, in both forms, before the call is made.

    This block is the index an agent scans: the dataclass fields for the array
    form, the slot keys for the object form. Both are derived -- the fields
    from the module's ``RESULT`` class, the keys from its ``WRITES`` table,
    which is the same object ``publish`` consumes. Nothing here parses prose.
    """
    result = spec.get("result")
    writes = spec.get("writes") or []
    out = ["\n## What you get\n"]
    if result:
        fields = ", ".join(f"`{f['name']}` ({f['type']})"
                           for f in result["fields"])
        out.append(f"**Array/dict form** returns `{result['type']}`: "
                   f"{fields}.\n")
    if writes:
        lines = []
        for entry in writes:
            line = f"- `{entry['slot']}['{entry['key']}']`"
            if entry.get("what"):
                line += f" -- {entry['what']}"
            lines.append(line)
        out.append("**AnnData form** writes:\n\n" + "\n".join(lines) + "\n")
    if not result and not writes:
        out.append("The return value is described in the sections above.\n")
    return "".join(out)



def _prose(text: str) -> str:
    """The docstring as markdown.

    The docstrings are also read by `help()` and the API docs, so they stay RST
    -- but four-space indentation is a code block in markdown, and `` ``x`` ``
    renders as literal backticks. This turns the three named sections into
    headings with bullets and the doctest into a fenced block, so the page an
    agent reads is the same contract, laid out for the medium it is read in.
    """
    text = re.sub(r":(?:class|meth|func):`([^`]+)`", r"`\1`", text)
    text = text.replace("``", "`")
    out: list[str] = []
    fenced = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped in SECTIONS:
            if fenced:
                out.append("```")
                fenced = False
            if out and out[-1].strip():
                out.append("")
            out.append(f"## {stripped}")
            continue
        if fenced:
            # A doctest block runs to the first blank line: its output lines
            # do not start with ``>>>`` and are part of the code.
            if not stripped:
                out.append("```")
                fenced = False
            else:
                out.append(line)
            continue
        if stripped.startswith(">>>"):
            out.append("```python")
            fenced = True
            out.append(line)
            continue
        if line.startswith("    - "):
            out.append(line[4:])
        elif line.startswith("    "):
            out.append("  " + stripped)  # a wrapped bullet, or a postscript
        else:
            out.append(line)
    if fenced:
        out.append("```")
    return "\n".join(out)


def _cell(text) -> str:
    """A table cell that cannot break the table."""
    return str(text).replace("|", "\\|").replace("\n", " ")


def _basis_lines(spec: dict) -> str:
    """How a caller justifies leaving a default, one line per parameter.

    Three kinds, one vocabulary: a default derived from the slice (`scale`),
    read from a table (`lookup`), or defensible only by naming evidence
    (`claim`). A parameter with none of these is a fact of the method and is
    passed as it stands.
    """
    lines = []
    for p in spec["params"]:
        basis = p.get("basis")
        if not basis:
            continue
        kind = basis.get("kind")
        if kind == "scale":
            lo, hi = basis["factor"]
            aim = basis.get("aim")
            aim_text = f"; aim {aim[0]}--{aim[1]}" if aim else ""
            lines.append(f"- `{p['name']}` -- {lo}--{hi} x the measured "
                         f"`{basis['from']}`{aim_text}.")
        elif kind == "lookup":
            values = ", ".join(f"{k} -> {v}" for k, v in basis["values"].items())
            lines.append(f"- `{p['name']}` -- by `{basis['by']}`: {values}.")
        elif kind == "claim":
            evidence = "; ".join(basis.get("evidence", []))
            lines.append(f"- `{p['name']}` -- no computable basis; name the "
                         f"evidence: {evidence}.")
    if not lines:
        return ""
    return ("\n## Choosing the defaults\n\nThe defaults below are choices, not "
            "facts of the method. Leaving one means saying what made it the "
            "value for this slice.\n\n" + "\n".join(lines) + "\n")


def _default(value, required=False) -> str:
    if required:
        return "required"
    if value is None:
        return "None"
    if isinstance(value, str):
        return f"`{value}`" if value else '""'
    return f"`{value}`"


def _range(param: dict) -> str:
    ge, le = param.get("ge"), param.get("le")
    if param.get("enum"):
        return ", ".join(str(v) for v in param["enum"])
    if ge is None and le is None:
        return ""
    if ge is not None and le is not None:
        return f"{ge} .. {le}"
    return f">= {ge}" if ge is not None else f"<= {le}"


def _description() -> str:
    """The manifest repeats the skill's own trigger sentence, from one string."""
    return DESCRIPTION


def _manifest() -> str:
    from statools._version import __version__

    return json.dumps({
        "name": "statools",
        "version": __version__,
        "description": _description(),
    }, indent=2) + "\n"


def _recipe(tid: str) -> str:
    """The tutorial's call sequence, inlined into the tool's page.

    It ships as a file inside the skill rather than a link because the two
    layouts this skill is read from put the page at different depths; a section
    travels with the page and cannot point at the wrong level.
    """
    path = PACKAGE_RECIPES / f"{tid}.md"
    if not path.is_file():
        return ""
    lines = path.read_text(encoding="utf-8").splitlines()
    # The first heading names the file it came from, which the section heading
    # already says on the page.
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    return RECIPE_HEADING + "\n".join(lines).strip() + "\n"


def _card_block(spec: dict) -> str:
    """What a signature cannot answer, on the tool's page.

    ``not_for`` is not repeated here: it is the page's own ``## Not for``
    section, rendered from the same docstring this block sits beside.
    """
    card = spec["card"]
    needs = "\n".join(
        f"- {r['needs']}" + (f" (refused as `{r['refused_as']}`)"
                             if r["refused_as"] else "")
        for r in card["requires"])
    return ("\n## Before you run this\n\n**The input must carry**\n\n"
            + needs
            + "\n\n**A wrong answer looks like**\n\n"
            + "\n".join(f"- {line}" for line in card["fails_as"])
            + f"\n\n**Cost.** {card['cost']}\n"
            + f"\n**Parity with upstream.** `{card['fidelity']['class']}` -- "
            + f"{card['fidelity']['note']} "
            + f"({card['fidelity']['evidence']}).\n")


def _verb_block() -> str:
    """Route to the four user-level verbs, from the verb registry.

    The method list and link types are read from the registries, so a newly
    wired method appears here on the next render without a second table.
    """
    from statools import _links, _methods

    lines = [
        "\n## User-level verbs\n\n",
        ("On an AnnData-like object the four verbs wrap the methods below. "
         "A verb resolves the Link, runs the method through the same "
         "implementation, and writes role-named results under "
         "`<role>_<method>`; `uns['statools']['runs'][method]` records the "
         "Link resolution and output keys. Multi-object align methods take a "
         "mapping of object name to AnnData-like (stacame/stamo by section or "
         "modality, stalocator with ref/section); each object that consumes a "
         "spatial Link registers its own with `st.link`.\n\n"),
        "| Verb | What it does | Registered methods / link types |\n",
        "| --- | --- | --- |\n",
    ]
    for vid in sorted(VERBS):
        spec = VERBS[vid]
        if vid == "link":
            right = ", ".join(f"`{k}`" for k in _links.SUPPORTED_LINK_TYPES)
        else:
            ids = _methods.methods_for(vid)
            right = ", ".join(f"`{m}`" for m in ids) or "(none registered yet)"
        lines.append(f"| `{vid}` | {_cell(spec['summary'])} | {right} |\n")
    lines.append(
        "\n```python\nimport statools as st\n"
        "st.link(adata, radius=150)\n"
        "st.domain(adata, method=\"stagate\")\n```\n")
    return "".join(lines)


def render_skill() -> dict[str, str]:
    """Every file of the plugin, keyed by its path under the plugin root.

    The router row comes from the tool's card, which registration guarantees
    exists -- there is no second table to fall out of step with the registry.
    """
    rows = "\n".join(
        f"| {TOOLS[tid]['card']['question']} | `{tid}` "
        f"| {TOOLS[tid]['card']['why']} |"
        for tid in sorted(TOOLS))
    pages = "\n".join(
        f"- [{tid}](references/{tid}.md) -- {TOOLS[tid]['card']['why']}"
        for tid in sorted(TOOLS))
    files = {MANIFEST: _manifest(),
             f"{SKILL_DIR}/SKILL.md": HEADER + rows + "\n" + _verb_block()
             + PITFALLS + FOOTER.format(
                 registered=", ".join(f"`{t}`" for t in sorted(TOOLS)),
                 pages=pages)}
    for tid in sorted(TOOLS):
        spec = TOOLS[tid]
        lines = _prose(spec["doc"]).splitlines()
        # The docstring's first line is the summary, which the registry already
        # carries; printing both says the same sentence twice.
        if lines and lines[0].strip() == spec["summary"].strip():
            lines = lines[1:]
        body = REFERENCE_HEADER.format(
            id=tid, doc="\n".join(lines).strip())
        body += _card_block(spec)
        params = "\n".join(
            f"| `{p['name']}` | {p['type']} "
            f"| {_default(p.get('default'), p['required'])} "
            f"| {_cell(_range(p))} | {_cell(p.get('note') or '')} |"
            for p in spec["params"])
        body += PARAMS_HEADER + params + "\n" + _basis_lines(spec)
        body += _result_block(spec)
        body += _recipe(tid)
        body += REFERENCE_FOOTER.format(module=spec["module"], id=tid)
        files[f"{SKILL_DIR}/references/{tid}.md"] = body
    return files


def bare(files: dict[str, str] | None = None) -> dict[str, str]:
    """The skill laid out where a personal install keeps one.

    ``~/.claude/skills/<name>/SKILL.md`` is the same document one level up from
    a plugin's ``skills/<name>/``, so the personal layout is the plugin's files
    with that segment removed -- not a second copy with its own edits.
    """
    files = render_skill() if files is None else files
    prefix = SKILL_DIR + "/"
    return {name[len(prefix):]: text for name, text in files.items()
            if name.startswith(prefix)}


def write_skill(root: Path = DEFAULT_ROOT,
                files: dict[str, str] | None = None) -> list[Path]:
    """Write the skill files under ``root``; returns the files written."""
    written = []
    for name, text in (render_skill() if files is None else files).items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        written.append(path)
    return written


def check_skill(root: Path = DEFAULT_ROOT) -> list[str]:
    """Paths whose committed copy differs from what the registry renders."""
    stale = []
    for name, text in render_skill().items():
        path = root / name
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            stale.append(name)
    return sorted(stale)

