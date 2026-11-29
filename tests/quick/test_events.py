"""The call log, and the cold-start number read off it.

The count has to come from what the package saw, not from what a session says
it did -- so these tests hold the log format, the reader's tolerance of a
truncated line, and the definition of "first successful run".
"""
import contextlib
import io
import json
import os
import tempfile
from pathlib import Path

from statools import _events


@contextlib.contextmanager
def _log_at(path):
    """Point the log at ``path`` for one test, and put the env back after."""
    old = os.environ.get(_events.LOG_ENV)
    os.environ[_events.LOG_ENV] = str(path)
    try:
        yield path
    finally:
        if old is None:
            os.environ.pop(_events.LOG_ENV, None)
        else:
            os.environ[_events.LOG_ENV] = old


def _write(path, *events):
    Path(path).write_text("".join(json.dumps(e) + "\n" for e in events),
                          encoding="utf-8")


def test_a_call_is_appended_as_one_json_line():
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "session.jsonl"
        with _log_at(log):
            _events.log("schema", ["stagate"], 0)
            _events.log("run", ["stagate", "--in", "a.npz"], 2)
        lines = log.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2
        assert json.loads(lines[1])["cmd"] == "run"
        assert json.loads(lines[1])["exit"] == 2


def test_no_log_file_is_written_when_nobody_asked():
    old = os.environ.pop(_events.LOG_ENV, None)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            _events.log("schema", [], 0)
            assert os.listdir(tmp) == []
    finally:
        if old is not None:
            os.environ[_events.LOG_ENV] = old


def test_a_truncated_last_line_is_skipped_not_raised():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "session.jsonl"
        path.write_text('{"cmd": "find", "exit": 0}\n{"cmd": "run", "exi',
                        encoding="utf-8")
        assert [e["cmd"] for e in _events.read(path)] == ["find"]


def test_turns_count_discovery_and_failed_runs():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "session.jsonl"
        _write(path,
               {"cmd": "find", "exit": 0},
               {"cmd": "schema", "exit": 0},
               {"cmd": "run", "exit": 2},        # a refused call is still a turn
               {"cmd": "run", "exit": 0})
        assert _events.measure(_events.read(path)) == {
            "reached": True, "turns": 4, "probes": 2,
            "failed_runs": [{"turn": 3, "exit": 2}]}


def test_a_session_that_never_ran_reports_that_instead_of_a_number():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "session.jsonl"
        _write(path, {"cmd": "find", "exit": 0})
        measured = _events.measure(_events.read(path))
        assert measured["reached"] is False and measured["turns"] is None
        assert measured["probes"] == 1


def test_main_logs_the_command_it_dispatched():
    from statools.__main__ import main

    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "session.jsonl"
        with _log_at(log), contextlib.redirect_stdout(io.StringIO()):
            assert main(["schema", "stagate"]) == 0
        (event,) = _events.read(log)
        assert event["cmd"] == "schema" and event["argv"] == ["stagate"]
        assert event["exit"] == 0
