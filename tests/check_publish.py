"""The write-back's state machine, held to the properties its docstrings claim.

``_state.publish`` and ``__main__.run`` each advertise something a retrying
caller depends on, and each used to break it on a path one input away. The
claims below are written as the *invariant*, so this is a regression check
rather than a description of the code: a FAIL names the file and the sequence
that reaches it.

1. **A refused publish changes nothing.** The completeness check runs over
   every slot before any slot is swept (``_state.py:88-110``). While the two
   shared one pass with the sweep first, a declaration that lied left the
   previous run's keys deleted and its record still claiming them.

2. **A re-run that changed nothing is a no-op.** Publishing an identical
   record keeps the ``upstream_runs`` pointers that named it
   (``_state.py:141-150``). While any replacement dropped them -- including a
   replacement by the same manifest -- running A twice left the object unlike
   running A once, and B's ancestry was gone for good.

3. **A directory that holds a run holds a whole one.** ``_fresh_out`` counts
   only ``.run-complete`` and ``run.manifest.json`` as evidence
   (``__main__.py:298-306``), and every file is placed whole by
   ``os.replace`` (``:352-364``). While the presence of any run file counted,
   a run killed inside ``write_h5ad`` left a truncated ``results.h5ad`` that
   made the next run nest instead of filling the gap.

4. **A manifest cannot describe a run that never finished.** ``build`` has no
   ``status`` parameter and emits ``"completed"``.

Device-free and under a second: nothing here constructs a ``Device``.
"""
from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from statools import _runrecord

SLOTS = ("obsm", "obs", "uns", "layers", "obsp")


class _Obj:
    """The five slots publish() sweeps, and nothing else.

    An AnnData-shaped duck: ``publish`` reads ``getattr(obj, slot)`` and
    never imports anndata, which is why the write-back can be exercised here
    without one.
    """

    def __init__(self):
        for slot in SLOTS:
            setattr(self, slot, {})


class Verdict:
    def __init__(self):
        self.n = self.failed = 0

    def claim(self, name, ok, detail=""):
        self.n += 1
        self.failed += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {name}")
        if not ok and detail:
            for line in str(detail).splitlines():
                print(f"       {line}")


def _record(tool, *, inputs=None, outputs=None):
    """A manifest with the ruled params ``build`` insists on."""
    return _runrecord.build(
        tool=tool,
        params={"n_epochs": _runrecord.param(2, "caller")},
        inputs=inputs or {},
        outputs=outputs or {})


def _snapshot(obj):
    return {slot: dict(getattr(obj, slot)) for slot in SLOTS}


def claim_refusal_is_atomic(V):
    """A publish that refuses must leave the object as it found it."""
    print("\npublish() -- a refused publish")
    obj = _Obj()
    obj.uns["seareg_motif"] = "activity-from-run-1"
    obj.uns["seareg_active"] = "modules-from-run-1"
    from statools._state import publish

    publish(obj, "seareg", {"record": _record(
                "seareg", outputs={"motif": _runrecord.digest(
                    np.zeros(3, np.float32))})},
            writes={"uns": {"seareg_motif", "seareg_active"}})
    before = _snapshot(obj)

    refused = False
    try:
        # A run that writes no motifs and, because of a declaration bug,
        # claims one key it never writes: the second condition is the only
        # one publish() checks, and it is checked after the first is applied.
        publish(obj, "seareg", {"record": _record("seareg")},
                writes={"uns": {"seareg_active", "seareg_never_written"}})
    except RuntimeError as exc:
        refused = True
        print(f"       refused: {str(exc).split(';')[0]}")
    after = _snapshot(obj)

    lost = sorted(set(before["uns"]) - set(after["uns"]))
    claimed = sorted(obj.uns.get("statools", {}).get("record", {})
                     .get("outputs", {}))
    V.claim("a refused publish leaves the object unchanged",
            refused and before == after,
            f"refused, then left {lost} deleted from uns, while the record "
            f"still claims outputs {claimed}.\n"
            f"_state.py:88-110 must check every slot before any is swept; "
            f"the sweep is currently winning")


def claim_republish_is_noop(V):
    """Publishing an unchanged record again must not touch the object."""
    print("\npublish() -- a re-run that changed nothing")
    from statools._state import publish

    obj = _Obj()
    obj.obsm["X_toola"] = np.zeros((2, 2), np.float32)
    obj.obsm["X_toolb"] = np.zeros((2, 3), np.float32)
    emb = _runrecord.digest(np.arange(6, dtype=np.float32).reshape(2, 3))
    a = _record("toola", outputs={"emb": emb})
    b = _record("toolb", inputs={"emb": emb})

    publish(obj, "toola", {"record": a}, writes={"obsm": {"X_toola"}})
    publish(obj, "toolb", {"record": b}, writes={"obsm": {"X_toolb"}})
    runs = obj.uns["statools"]["runs"]
    linked = dict(runs["toolb"].get("upstream_runs") or {})
    V.claim("the first two publishes record toolb's ancestry",
            list(linked) == ["toola"],
            f"toolb's upstream_runs is {linked}, so the claim below would be "
            f"vacuous -- the digests no longer cross, fix this check first")

    publish(obj, "toola", {"record": a}, writes={"obsm": {"X_toola"}})
    runs = obj.uns["statools"]["runs"]
    again = dict(runs["toolb"].get("upstream_runs") or {})
    same_fp = (_runrecord.fingerprint(runs["toola"])
               == _runrecord.fingerprint(a))
    V.claim("re-running a tool unchanged keeps its downstream's pointer",
            linked == again,
            f"toolb pointed at {sorted(linked)} before the re-run and at "
            f"{sorted(again)} after; runs['toola'] kept the same fingerprint "
            f"({same_fp}).\n"
            f"_state.py:141-150 must keep the pointers whose replacement is "
            f"the same fingerprint")


def claim_partial_run_is_not_a_run(V):
    """A directory the next run treats as evidence must hold a whole run."""
    print("\nrun -- a directory left half-written")
    from statools.__main__ import _fresh_out

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        # A run killed inside write_h5ad: the file exists and is truncated.
        (out / "results.h5ad").write_bytes(b"\x89HDF\r\n\x1a\nTRUNCATED")
        with contextlib.redirect_stderr(io.StringIO()) as err:
            chosen = _fresh_out(out)
        V.claim("a truncated results.h5ad is not a completed run",
                chosen == out,
                f"_fresh_out sent this run to {chosen} instead, because "
                f"results.h5ad matched _RUN_FILES.\n"
                f"__main__.py:298-306 counts only _OCCUPIED as evidence; a "
                f"truncated results.h5ad is a run that died, not one that "
                f"finished.\n"
                f"the stderr line was {err.getvalue().strip()!r}")


def claim_a_finished_run_is_not_reused(V):
    """The other half of the same invariant: a finished run stays protected."""
    print("\nrun -- a directory a finished run wrote")
    from statools.__main__ import _COMPLETE, _fresh_out

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / _COMPLETE).write_text("", encoding="utf-8")
        with contextlib.redirect_stderr(io.StringIO()):
            chosen = _fresh_out(out)
        V.claim("a directory holding a completed run is not reused",
                chosen != out and chosen.parent == out,
                f"_fresh_out returned {chosen}. The completion marker is what "
                f"lets a crashed run's directory be reused, so it has to "
                f"protect a finished one in the same breath")


def claim_a_manifest_cannot_lie_about_status(V):
    """No caller may hand ``build`` a state the file path never reaches."""
    import inspect

    print("\nrunrecord -- the manifest's status")
    params = inspect.signature(_runrecord.build).parameters
    V.claim("build() takes no status parameter", "status" not in params,
            "build(..., status=...) is back; 'completed' is the only state a "
            "written manifest can honestly carry, and the knob invites the "
            "other one")
    V.claim("a built manifest says status='completed'",
            _record("statuscheck").get("status") == "completed",
            "the field is in statools.run/1 and a reader checks it")


def claim_two_runs_cannot_take_one_directory(V):
    """Two processes starting together: exactly one gets ``out``.

    The assertion is an invariant, not a race caught in the act: the winner is
    whoever creates ``.run-lock`` first, and ``O_CREAT|O_EXCL`` makes exactly
    one caller succeed however the two interleave. Before the lock existed the
    decision was a read of the directory followed later by a write, and both
    processes could read it as empty.
    """
    print("\nrun -- two runs at once")
    import multiprocessing as mp

    from statools.__main__ import _fresh_out

    def child(out, barrier, q):
        barrier.wait(20)
        with contextlib.redirect_stderr(io.StringIO()):
            q.put(str(_fresh_out(Path(out))))

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out"
        out.mkdir()
        ctx = mp.get_context("fork")
        barrier, q = ctx.Barrier(2), ctx.Queue()
        procs = [ctx.Process(target=child, args=(str(out), barrier, q))
                 for _ in range(2)]
        for p in procs:
            p.start()
        seen = [q.get(timeout=60) for _ in procs]
        for p in procs:
            p.join(timeout=60)
        winners = [s for s in seen if s == str(out)]
        V.claim("two runs starting together cannot both take the directory",
                len(winners) == 1,
                f"the two runs chose {seen}; without the exclusive claim both "
                f"write into {out} and the later one silently replaces the "
                f"earlier one's output")


def main():
    V = Verdict()
    claim_refusal_is_atomic(V)
    claim_republish_is_noop(V)
    claim_partial_run_is_not_a_run(V)
    claim_a_finished_run_is_not_reused(V)
    claim_a_manifest_cannot_lie_about_status(V)
    claim_two_runs_cannot_take_one_directory(V)
    verdict = "FAIL" if V.failed else "PASS"
    print(f"\n{verdict} {V.n - V.failed}/{V.n} claims")
    return 0 if not V.failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
