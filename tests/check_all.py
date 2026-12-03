"""Run every acceptance check, each under a time limit.

The checks compare numbers, and a number that is wrong fails. A kernel that
never returns compares nothing at all: WebGPU reports a shader that spins
forever as neither an error nor a validation failure -- the queue simply stops,
and a check run by hand looks like a slow one. That is not hypothetical here:
an `act` dispatch with the grid stride left at zero hung a VGG stack until the
dispatch was bisected, and every numeric check in this directory would have
been blind to it.

So liveness is a level of testing the diff tests cannot provide, and it costs
one wrapper: each check runs as a child process with a deadline, and a check
that overruns is reported as a failure with the file that was running, not as a
terminal that never came back.

    python -m tests.check_all              # every check, 900 s each
    python -m tests.check_all --only conv 6   # substring-matched checks
    python -m tests.check_all --strict     # a skipped check fails the run

Each check ends in one of four verdicts, read from its exit code alone (the
codes are defined in ``tests/__init__.py``): PASS, SKIP, FAIL, TIMEOUT. A SKIP
is not a pass -- the check ran what it could and something in it went
unverified because a reference is absent -- so it gets its own line, its own
count, and neither the pass tally nor the failure tally. ``--strict`` turns
every SKIP into a failure, which is what release acceptance wants: a release
record may not have holes in it.

Exit code is 0 only when no check failed or timed out, and no check skipped
(or a skip is acceptable to the caller, i.e. ``--strict`` was not given). A
check's exit code and its printed last line come from one comparison.
"""
import argparse
import glob
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.join(ROOT, "tests")
sys.path.insert(0, ROOT)
from tests import SKIP  # needs ROOT on the path when run as a file

#: Checks whose release verdict needs arguments their bare invocation omits.
#: One entry: the readouts' profile match and its 200-permutation null cost
#: minutes, and a check that silently runs 9 of its 17 rows is not the record
#: the acceptance page quotes (it says 17/17 plus the nulls).
FULL_ARGS = {"check_seareg_readouts": ["--match", "--perms", "200"]}


def run(path, timeout):
    t0 = time.perf_counter()
    extra = FULL_ARGS.get(os.path.basename(path)[:-3], [])
    try:
        mod = f"tests.{os.path.basename(path)[:-3]}"
        out = subprocess.run([sys.executable, "-m", mod, *extra], cwd=ROOT,
                             capture_output=True, text=True, timeout=timeout,
                             check=False)
    except subprocess.TimeoutExpired:
        return "TIMEOUT", timeout, ""
    secs = time.perf_counter() - t0
    text = out.stdout + out.stderr
    # the exit code is the verdict: every check raises SystemExit from the
    # same comparison its last line prints, so matching the text as well would
    # only add a second, weaker source of truth
    if out.returncode == 0:
        verdict = "PASS"
    elif out.returncode == SKIP:
        verdict = "SKIP"
    else:
        verdict = "FAIL"
    tail = [ln for ln in text.splitlines()
            if ln.startswith(("WORST", "PASS", "FAIL", "SKIP", "Traceback"))
            or "Error" in ln][-1:] or [f"exit {out.returncode}"]
    return verdict, secs, tail[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="substring filter on the file name")
    ap.add_argument("--strict", action="store_true",
                    help="a SKIP fails the run, as it must for release acceptance")
    ap.add_argument("timeout", nargs="?", type=float, default=900.0)
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(HERE, "check_*.py")))
    files = [f for f in files if args.only in os.path.basename(f)
             and os.path.basename(f) != "check_all.py"]
    if not files:
        raise SystemExit("no check_*.py matched")
    counts = dict.fromkeys(("PASS", "SKIP", "FAIL", "TIMEOUT"), 0)
    skipped = []
    for path in files:
        verdict, secs, note = run(path, args.timeout)
        counts[verdict] += 1
        if verdict == "SKIP":
            skipped.append(os.path.basename(path)[:-3])
        print(f"{verdict:<8} {os.path.basename(path):<24} {secs:7.1f}s  {note}",
              flush=True)
    n = len(files)
    failed = counts["FAIL"] + counts["TIMEOUT"]
    summary = (f"\n{n} checks: {counts['PASS']} pass, {counts['SKIP']} skip, "
               f"{counts['FAIL']} fail")
    if counts["TIMEOUT"]:
        summary += f", {counts['TIMEOUT']} timeout"
    print(summary)
    if skipped:
        print(f"\n  skipped, not passed -- unverified: {', '.join(skipped)}")
    if counts["TIMEOUT"]:
        print("  a TIMEOUT is a failure: see the module docstring")
    if args.strict and counts["SKIP"]:
        print(f"  --strict: {counts['SKIP']} skipped check(s) fail this run")
    return 1 if failed or (args.strict and counts["SKIP"]) else 0


if __name__ == "__main__":
    sys.exit(main())
