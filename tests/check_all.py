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

Exit code is 0 only when every check exited 0 and stayed inside the deadline.
A check's exit code and its printed last line come from one comparison.
"""
import argparse
import glob
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.join(ROOT, "tests")


def run(path, timeout):
    t0 = time.perf_counter()
    try:
        mod = f"tests.{os.path.basename(path)[:-3]}"
        out = subprocess.run([sys.executable, "-m", mod], cwd=ROOT,
                             capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "TIMEOUT", timeout, ""
    secs = time.perf_counter() - t0
    text = out.stdout + out.stderr
    # the exit code is the verdict: every check raises SystemExit from the
    # same comparison its last line prints, so matching the text as well would
    # only add a second, weaker source of truth
    verdict = "PASS" if out.returncode == 0 else "FAIL"
    tail = [ln for ln in text.splitlines()
            if ln.startswith(("WORST", "PASS", "FAIL", "Traceback"))
            or "Error" in ln][-1:] or [f"exit {out.returncode}"]
    return verdict, secs, tail[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="substring filter on the file name")
    ap.add_argument("timeout", nargs="?", type=float, default=900.0)
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(HERE, "check_*.py")))
    files = [f for f in files if args.only in os.path.basename(f)
             and os.path.basename(f) != "check_all.py"]
    if not files:
        raise SystemExit("no check_*.py matched")
    worst = 0
    for path in files:
        verdict, secs, note = run(path, args.timeout)
        worst = max(worst, verdict != "PASS")
        print(f"{verdict:<8} {os.path.basename(path):<24} {secs:7.1f}s  {note}",
              flush=True)
    print(f"\n{len(files) - worst}/{len(files)} checks passed"
          f"{'  (a TIMEOUT is a failure: see the module docstring)' if worst else ''}")
    return 1 if worst else 0


if __name__ == "__main__":
    sys.exit(main())
