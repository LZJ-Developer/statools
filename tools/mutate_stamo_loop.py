"""Break one piece of STAMO's host side and confirm ``check_stamo_loop`` sees it.

A check that compares a function to a transcription of the same function can
pass while the pair is wrong together; so can a check whose loop and reference
share a substitution.  This drives the loop check with each of the mutations
below applied in memory, and each one has to turn at least one row red.  It is
deliberately five hand-written perturbations rather than a mutation framework --
each is a failure mode this port has already had, or the single-set guidance
graph it replaced.

    python tools/mutate_stamo_loop.py            # all five
    python tools/mutate_stamo_loop.py anneal_zero

The exit status is the number of mutations that were *not* caught.
"""
import subprocess
import sys

MODES = {
    "no_neighbours": "AnnDataset drops the one-hop expansion",
    "anneal_zero": "the burn-in schedule is always 0",
    "norm_identity": "normalize_edges returns its input",
    "seed_shift": "fit's seed is off by one",
    "one_epoch_order": "the graph loader reshuffles to a different order",
}

DRIVER = '''
import sys
import numpy as np
import tests.check_stamo_loop as C

mode = sys.argv[1]
S = C.S
if mode == "no_neighbours":
    S.AnnDataset._k_hop_subgraph = staticmethod(
        lambda idx, adj: np.asarray(idx, np.int64))
elif mode == "anneal_zero":
    S.anneal_at = lambda e, b: 0.0
elif mode == "norm_identity":
    S.normalize_edges = lambda eidx, ewt, method="keepvar": np.asarray(ewt, np.float64)
elif mode == "seed_shift":
    orig = S.fit
    def fit(*a, **k):
        k["random_seed"] = k.get("random_seed", 0) + 1
        return orig(*a, **k)
    S.fit = fit
elif mode == "one_epoch_order":
    orig = S.GraphDataset.propose_shuffle
    S.GraphDataset.propose_shuffle = lambda self, seed: orig(self, seed + 1)
w = C.main()
print(f"WORST OVERALL {w:.2f}x its bar  {'PASS' if w <= 1.0 else 'FAIL'}")
raise SystemExit(0 if w <= 1.0 else 1)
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
        fails = [ln for ln in (r.stdout + r.stderr).splitlines()
                 if " FAIL " in ln or "Traceback" in ln]
        for ln in fails[:4]:
            print("   ", ln.strip())
        caught = r.returncode != 0
        print(f"    {'caught' if caught else 'MISSED'} "
              f"({len(fails)} failing lines, exit {r.returncode})")
        missed += not caught
    print(f"\n{len(modes) - missed}/{len(modes)} mutations caught")
    return missed


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
