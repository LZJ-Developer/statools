"""What a run leaves on the object -- and what the next run has to clean up.

Every tool writes into the object it was handed (``obsm`` embeddings, ``obs``
labels, ``uns`` summaries) and publishes its provenance in
``uns['statools']``. Two things follow from that, and both only matter when the
caller is an agent, which retries:

* **A re-run must not leave the previous run's output behind.** Most keys are
  overwritten, so calling a tool twice is harmless. The exception is a key the
  run emits only for some inputs: SEAREG writes ``uns['seareg_motif']`` only
  when motifs were given, so a second run without motifs would leave the first
  run's motif activity on the object, and ``results.h5ad`` would carry a
  measurement this run did not make. ``publish`` removes every key carrying
  this tool's name that the run did not write.
* **One slot for one run is not enough.** Three tools write ``obs['domain']``
  (stagate, staligner, stamarker); the second one overwrites the first's
  labels *and* its provenance, so a section that was clustered twice loses the
  record of the first fit. ``uns['statools']['runs'][tool]`` keeps one record
  per tool, replaced in place when that tool runs again, so re-running is still
  idempotent while different tools stop erasing each other. ``record`` at the
  top level stays the latest run's manifest, which is what
  ``run.manifest.json`` writes.

Keys whose name carries no tool (``obs['domain']``, ``obs['mapped']``) are not
removed when a run stops writing them: the name is shared with another tool, so
removing it would delete that tool's result. They are overwritten, not owned.
"""
from __future__ import annotations


def _mine(key, prefixes) -> bool:
    """Whether ``key`` is named after one of ``prefixes``."""
    # `x_` is the embedding prefix some tools use (X_stacame, X_stage): the key
    # still names the tool, it just says "embedding" first.
    name = str(key).lower().removeprefix("x_")
    return any(name == p or name.startswith(p + "_") for p in prefixes)


def publish(obj, tool, provenance, *, obsm=(), obs=(), uns=(),
            extra_prefixes=()):
    """Publish ``provenance`` on ``obj``, dropping keys this run no longer writes.

    ``obsm``/``obs``/``uns`` are the keys this run wrote; the stale sweep only
    looks at those three mappings, and only at keys named after ``tool`` (or an
    ``extra_prefixes`` entry, e.g. a key another module prefixes with ``X_``).
    Returns ``obj`` so a caller can ``return publish(...)``.
    """
    prefixes = (tool.lower(), *(p.lower() for p in extra_prefixes))
    keep = {"obsm": set(obsm), "obs": set(obs), "uns": set(uns)}
    for slot in ("obsm", "obs", "uns"):
        mapping = getattr(obj, slot, None)
        if mapping is None:
            continue
        for key in [k for k in mapping if _mine(k, prefixes)]:
            if key not in keep[slot]:
                del mapping[key]

    record = provenance.get("record")
    previous = obj.uns.get("statools")
    runs = {}
    if isinstance(previous, dict) and isinstance(previous.get("runs"), dict):
        runs = dict(previous["runs"])
    if record is not None:
        runs[tool] = record
    published = dict(provenance)
    if runs:
        published["runs"] = runs
    obj.uns["statools"] = published
    return obj
