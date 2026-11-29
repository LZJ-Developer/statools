"""A log of this package's own calls: what was asked for, and what came back.

``tools/ttfsc.py`` reads one of these files to answer a question a session
transcript cannot answer on its own: how many turns a cold caller needed before
its first successful run. The log is written by ``python -m statools`` itself,
so the count does not depend on the agent describing its own session -- the
same reason a run carries a record instead of a summary the caller wrote.

Off unless ``STATOOLS_EVENT_LOG`` names a file. A library that writes logs
nobody asked for is one more artifact to find, explain and delete; the metric
is opt-in because measuring is a deliberate act.

The file is JSON Lines, one object per call, appended and flushed so a session
that is killed mid-way still leaves what it did:
``{"at": ..., "cmd": "run", "argv": [...], "exit": 0}``.
"""
from __future__ import annotations

import json
import os
from datetime import UTC, datetime

LOG_ENV = "STATOOLS_EVENT_LOG"


def log(cmd: str, argv, code: int) -> None:
    """Append one call to the log named by ``STATOOLS_EVENT_LOG``, if any.

    Never raises on the log's account: a measurement that breaks the thing it
    measures is worse than a missing line.
    """
    path = os.environ.get(LOG_ENV)
    if not path:
        return
    event = {"at": datetime.now(UTC).isoformat(timespec="seconds"),
             "cmd": cmd, "argv": [str(a) for a in argv], "exit": int(code)}
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")
    except OSError:
        pass


def read(path) -> list[dict]:
    """Every event in ``path``, skipping lines that are not JSON objects.

    A session that was killed mid-write leaves a truncated last line; counting
    it would turn a measurement into a parse error.
    """
    events = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict):
                events.append(event)
    return events


def measure(events) -> dict:
    """Turns to the first successful ``run``, and what it took to get there.

    ``turns`` counts every call the package saw, discovery included: an agent
    that needed three ``schema`` calls to find the right parameter has spent
    three turns, and that is the number the interface is judged by. A session
    that never ran a tool successfully reports ``reached: False`` and the
    failures it hit -- an unreachable interface is a result, not a missing
    measurement.
    """
    probes, failed = 0, []
    for turn, event in enumerate(events, start=1):
        if event.get("cmd") == "run":
            if event.get("exit") == 0:
                return {"reached": True, "turns": turn, "probes": probes,
                        "failed_runs": failed}
            failed.append({"turn": turn, "exit": event.get("exit")})
        else:
            probes += 1
    return {"reached": False, "turns": None, "probes": probes,
            "failed_runs": failed}
