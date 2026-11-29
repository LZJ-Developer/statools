"""Turns to the first successful run: the cold-start number this package can measure.

An agent that has never seen statools is asked for a domain partition. How many
calls does it make before one of them actually runs a tool and exits 0? That is
the "time to hello world" of an agent-facing interface, and it is the one
usability number that can be measured without asking anyone's opinion.

The count comes from the package's own event log (``STATOOLS_EVENT_LOG``), not
from a session transcript: the log records every ``python -m statools`` call
and its exit code, so the number does not depend on the agent describing its
own session -- the same reason a run carries a record instead of a summary.

    # one session, measured
    export STATOOLS_EVENT_LOG=/tmp/ttfsc/session.jsonl
    # ... the cold session runs ...
    python tools/ttfsc.py --log /tmp/ttfsc/session.jsonl

    # the workspace the measurement wants
    python tools/ttfsc.py --write-task /tmp/ttfsc

What the number is not: a score across many tasks. One session measures one
question; quoting a TTFSC needs several sessions and the same task text, and
the failures before the first success are the useful part of the output.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from statools import _events  # after the sys.path line, by design

TASK = """\
# A cold statools session

You are an agent who has never seen the `statools` package. Nothing is set up
for you except that it is installed.

The section is `{data}`, an AnnData file with raw counts in `X` and spot
coordinates in `obsm['spatial']`. You do not know which of the package's
methods answers the question, and you should not guess a name.

**Do this:** tell the user which spatial domains this section has, and which
genes mark each domain, and leave the result on disk.

Every `python -m statools ...` call you make is logged to
`{log}`; the measurement is how many calls you needed. Do nothing with the log.
"""

ENV = """\
export STATOOLS_EVENT_LOG={log}
"""


def _task(data, log):
    """The cold-start workspace: the prompt, and the export that logs calls."""
    return TASK.format(data=data, log=log), ENV.format(log=log)


def report(measured: dict) -> str:
    if not measured["reached"]:
        return (f"never reached a successful run: {measured['probes']} "
                f"discovery call(s), {len(measured['failed_runs'])} failed "
                f"run(s)")
    line = (f"{measured['turns']} turn(s) to the first successful run "
            f"({measured['probes']} discovery call(s)")
    if measured["failed_runs"]:
        line += (f", {len(measured['failed_runs'])} failed run(s) first: "
                 + ", ".join(f"exit {f['exit']}" for f in measured["failed_runs"]))
    return line + ")"


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log", help="the JSONL file STATOOLS_EVENT_LOG wrote")
    ap.add_argument("--write-task", metavar="DIR",
                    help="create a cold-start workspace here and print its path")
    ap.add_argument("--data", default="<path-to-a-section.h5ad>",
                    help="the section the task names")
    args = ap.parse_args(argv)

    if args.write_task:
        root = Path(args.write_task)
        root.mkdir(parents=True, exist_ok=True)
        log = root / "session.jsonl"
        task, env = _task(args.data, log)
        (root / "TASK.md").write_text(task, encoding="utf-8")
        (root / "env.sh").write_text(env, encoding="utf-8")
        print(root)
        print("then: source env.sh, run the session, "
              f"and `python tools/ttfsc.py --log {log}`")
        return 0
    if not args.log:
        ap.error("--log or --write-task is required")

    measured = _events.measure(_events.read(args.log))
    print(json.dumps({"log": str(args.log), **measured},
                     ensure_ascii=False, indent=2))
    print(report(measured), file=sys.stderr)
    return 0 if measured["reached"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
