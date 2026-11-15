"""Break the fast VVV start in four ways and confirm ``check_hcvvv`` sees each.

``tests/check_hcvvv.py`` compares ``_hcvvv.py`` to ``mclust_py``'s own linkage.
A comparison is only worth its cost if it can go red, and the failure modes
here are quiet ones: the criterion is a log-determinant, so a term dropped from
the wrong place changes every height by a fraction of a percent, and a merge
tree with one pair swapped still looks like a merge tree. Each mutation below
is applied in memory and has to turn at least one claim red; the exit status is
the number that were **not** caught.

    python tools/mutate_hcvvv.py          # all four
    python tools/mutate_hcvvv.py beta_0999

Requires ``mclust_py`` (``pip install -e ".[cluster]"``), as the check does.
"""
import subprocess
import sys

MODES = {
    "alpha_1e-9": "the singleton regulariser is off in the 10th digit",
    "beta_0999": "beta is 0.999 instead of 1.0",
    "height_1e-9": "every merge height is scaled by 1 + 1e-9",
    "sizes_plus_one": "the leaf count of every merge is one too many",
}

DRIVER = '''
import sys

import numpy as np
import tests.check_hcvvv as C
import statools._hcvvv as H

mode = sys.argv[1]
orig = H.linkage_vvv

if mode == "alpha_1e-9":
    a = H._hcvvv_alpha
    H._hcvvv_alpha = lambda X: a(X) + 1e-9
elif mode == "beta_0999":
    H.linkage_vvv = lambda X, alpha=None, beta=1.0: orig(X, alpha=alpha, beta=0.999)
elif mode == "height_1e-9":
    def scaled(X, **kw):
        Z = orig(X, **kw).copy()
        Z[:, 2] *= 1.0 + 1e-9
        return Z
    H.linkage_vvv = scaled
elif mode == "sizes_plus_one":
    def sized(X, **kw):
        Z = orig(X, **kw).copy()
        Z[:, 3] += 1.0
        return Z
    H.linkage_vvv = sized

C.linkage_vvv = H.linkage_vvv
C._hcvvv_alpha = H._hcvvv_alpha
C.main()
'''


def main(argv):
    modes = argv[1:] or list(MODES)
    unknown = [m for m in modes if m not in MODES]
    if unknown:
        raise SystemExit(f"unknown mode(s) {unknown}; choose from {list(MODES)}")
    missed = 0
    for mode in modes:
        print(f"=== {mode}: {MODES[mode]}")
        r = subprocess.run([sys.executable, "-u", "-c", DRIVER, mode],
                           check=False, capture_output=True, text=True)
        claims = [ln for ln in r.stdout.splitlines() if "FAIL" in ln]
        for ln in claims[:4]:
            print("   ", ln.strip())
        # A nonzero exit is not enough: a driver that crashes on its own looks
        # caught. The mutation counts only when a *claim* went red.
        if claims:
            verdict, missed_one = "caught", False
        elif r.returncode != 0:
            verdict, missed_one = "DRIVER ERROR (no claim fired)", True
            print("   ", r.stderr.strip().splitlines()[-1] if r.stderr else "")
        else:
            verdict, missed_one = "MISSED (exit 0)", True
        print(f"    {verdict}  ({len(claims)} failing claims, exit {r.returncode})")
        missed += missed_one
    print(f"\n{len(modes) - missed}/{len(modes)} mutations caught")
    return missed


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
