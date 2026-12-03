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

from statools._runrecord import fingerprint


def _mine(key, tool: str) -> bool:
    """Whether ``key`` is named after ``tool``.

    ``x_`` is the embedding prefix one entry point uses (``X_stacame``): the
    key still names the tool, it just says "embedding" first. The example is
    the only such key today; a prefix that names nothing would be a rule the
    code does not exercise.
    """
    name = str(key).lower().removeprefix("x_")
    return name == tool or name.startswith(tool + "_")


def _digests(value) -> set[str]:
    """Every content digest under ``value``, however the tool nested it.

    Inputs are recorded as ``{"counts": digest}``, ``{"rna": {...}}`` or a
    mix; the chain is built by walking for ``sha256`` fields rather than by
    assuming one shape, so a tool may nest freely.
    """
    out: set[str] = set()
    stack = [value]
    while stack:
        v = stack.pop()
        if isinstance(v, dict):
            sha = v.get("sha256")
            if isinstance(sha, str):
                out.add(sha)
            stack.extend(v.values())
        elif isinstance(v, (list, tuple)):
            stack.extend(v)
    return out


#: The AnnData slots a tool can write. ``layers`` and ``obsp`` are here
#: because five tools already write a layer named after themselves: the sweep
#: promised to remove "every key carrying this tool's name" and only looked
#: at three of the five, so a layer output that becomes conditional would
#: leave the previous run's matrix on the object.
SLOTS = ("obsm", "obs", "uns", "layers", "obsp")


def publish(obj, tool, provenance, *, writes=None, optional=None):
    """Publish ``provenance`` on ``obj``, using the tool's own ``WRITES`` table.

    ``writes`` is the module's ``WRITES`` constant -- the same table
    ``describe()`` renders into the agent page, so "what this tool writes" has
    one source instead of a docstring paragraph, a per-call key list and the
    assignment lines. ``optional`` names the keys a run may legitimately not
    write (SEAREG's motif activity without motifs); every other declared key
    must be on the object, or the declaration and the write site disagree and
    the run stops here rather than publishing a contract that lies.

    The stale sweep removes tool-named keys the declaration does not list, in
    all five slots. Returns ``obj`` so a caller can ``return publish(...)``.
    """
    declared = {slot: set((writes or {}).get(slot, ())) for slot in SLOTS}
    allowed = {slot: set((optional or {}).get(slot, ())) for slot in SLOTS}
    for slot in SLOTS:
        mapping = getattr(obj, slot, None)
        if mapping is None:
            continue
        for key in [k for k in mapping if _mine(k, tool.lower())]:
            if key not in declared[slot]:
                del mapping[key]
        missing = declared[slot] - allowed[slot] - set(mapping)
        if missing:
            raise RuntimeError(
                f"{tool}: WRITES declares {slot}{sorted(missing)}, which the "
                "run did not write; the declaration and the write site "
                "disagree (declare it under `optional` if it is conditional)")

    record = provenance.get("record")
    previous = obj.uns.get("statools")
    runs = {}
    if isinstance(previous, dict) and isinstance(previous.get("runs"), dict):
        runs = dict(previous["runs"])
    if record is not None:
        record = dict(record)
        # A multi-section tool reuses one provenance dict for every object it
        # publishes on. The copy above inherits whatever the previous publish
        # put there, so a section with no ancestry of its own would claim the
        # first section's chain -- a pointer to a run that is not on this
        # object. Ancestry is a function of this object's runs and this run's
        # inputs, so start from nothing every time.
        record.pop("upstream_runs", None)
        # A run is upstream of this one when it produced something this run
        # read, and the record already says what it read: an input digest that
        # an earlier run lists under its outputs. Sitting on the same object is
        # not ancestry -- stagate and stamarker both write obs['domain'] without
        # either reading the other's labels. Pointers only: one hash per
        # upstream tool, whatever the history's length.
        taken = _digests(record.get("inputs"))
        chain = {t: fingerprint(r) for t, r in runs.items()
                 if t != tool and taken & _digests(r.get("outputs"))}
        if chain:
            record["upstream_runs"] = chain
        # Replacing a record orphans the pointers that named it: a downstream
        # run's hash referred to the manifest this object no longer carries.
        # Drop exactly those pointers, so a chain never resolves to nothing --
        # the alternative is a hash nobody can look up, which reads as a link.
        replaced = fingerprint(runs[tool]) if tool in runs else None
        if replaced is not None:
            for other_id, other in runs.items():
                up = other.get("upstream_runs") if isinstance(other, dict) else None
                if up and up.get(tool) == replaced:
                    other = dict(other)
                    up = dict(up)
                    up.pop(tool)
                    if up:
                        other["upstream_runs"] = up
                    else:
                        other.pop("upstream_runs", None)
                    runs[other_id] = other
        runs[tool] = record
        # This run's own copy: a multi-section run publishes once per object,
        # and a shared dict would carry section 1's chain into section 2's
        # manifest.
        provenance["record"] = record
    published = dict(provenance)
    if runs:
        published["runs"] = runs
    obj.uns["statools"] = published
    return obj
