"""The VVV start, against ``mclust_py``'s own linkage -- the oracle it lacked.

``statools/_hcvvv.py`` is a hand-written classic: the agglomerative pass mclust
runs before its EM. It exists because the library materialises ``n^2`` p-by-p
scatters for the singleton pairs (~100 GB at 3,611 spots, where the unfitted
path dies), and it was verified in the product, not here -- until this check,
it was the one module in the package whose docstring claimed a comparison that
nothing in the repository ran. The reimplementation boundary's fourth rule
(every hand-written classic carries an oracle) is what this file restores.

What is compared, and against what. The library exposes two paths, and both are
used as oracles:

* :func:`mclust_py.hc._hcvvv_linkage` -- the O(n^2) routine the product runs
  for ``n > 200`` (``_HCVVV_FAST_THRESHOLD``). :func:`linkage_vvv` must
  reproduce its **merge pairs exactly** and its heights to 1e-12;
* :func:`mclust_py.hc._hcvvv_linkage_exact` -- the O(n^3) routine the library
  keeps for ``n <= 200``, which materialises the scatters the port replaces
  with a Gram product. Small ``n`` so this stays a few seconds, and a second,
  independently written reading of the same recurrence.

Small cached trees must match even on ties. For the large-tree path: :func:`_init_delta` sums the
same ``p`` terms in a different order (one BLAS product instead of ``p``
factorisations), so the seed deltas differ by ~1e-13. On distinct distances
that is invisible. On an input with **exact** duplicates it decides which of
two tied deltas wins, and the two trees diverge from there -- every partition
below is a measurement, not a claim, and the check asserts only what must hold
(a valid tree) plus the divergence being confined to ties. The docstrings in
``_hcvvv.py`` used to promise the cuts agree there too; measured here, they do
not in general, and the module now says so.

Two real embeddings were the original evidence (3,639 spots, 7,312 spots) and
are not carried in the repository: real embeddings have no exact ties, and the
tie-free case below is the same arithmetic without the data dependency.

    python -m tests.check_hcvvv            # or: python -m tests.check_all --only hcvvv
"""
import importlib
import os
import sys
import time

import numpy as np
from scipy.cluster.hierarchy import fcluster

from statools._hcvvv import _hcvvv_alpha, install, linkage_vvv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests import SKIP

EXACT = 1e-12          # heights: the two paths sum p terms in a different order
TREE_TOL = 1e-13       # tie-free merge heights, stated where the port is used


def _library():
    """``mclust_py.hc`` by module, not by attribute.

    ``import mclust_py.hc as hc`` binds a *function*: the package's ``__init__``
    exports a name ``hc`` that shadows the submodule attribute. The kernel
    module itself does ``importlib.import_module("mclust_py.hc")`` for the same
    reason; this mirrors it rather than teaching a different convention.
    """
    try:
        return importlib.import_module("mclust_py.hc")
    except ImportError:
        return None


def _whiten(x):
    """The caller's whitening, kept here so both sides get the same input.

    ``mclust_py.hc.hc`` whitens with SVD before the linkage; the pair of
    functions compared here take an already-whitened matrix, so this stands in
    for the one line of ``hc()`` that neither of them performs.
    """
    return (x - x.mean(axis=0)) / x.std(axis=0)


class Verdict:
    def __init__(self):
        self.worst = 0.0
        self.failed = 0
        self.n = 0

    def claim(self, name, ratio, detail=""):
        ratio = float(ratio)
        ok = ratio <= 1.0
        self.n += 1
        self.failed += not ok
        self.worst = max(self.worst, ratio if ok else max(ratio, 1e6))
        print(f"  {'ok  ' if ok else 'FAIL'} {name:<56} {ratio:7.3f}x"
              f"{'  ' + detail if detail else ''}")

    def close(self, name, got, want, bar):
        got = np.asarray(got, dtype=float)
        want = np.asarray(want, dtype=float)
        err = float(np.abs(got - want).max()) if got.size else 0.0
        self.claim(name, err / bar, f"max abs err {err:.3e}")

    def true(self, name, ok, detail=""):
        self.claim(name, 0.0 if ok else 1e6, detail)

    def info(self, name, detail):
        print(f"  .... {name:<56} {detail}")


def _tree_is_valid(z, n):
    """scipy's linkage layout, and the invariants a merge tree must keep."""
    z = np.asarray(z)
    if z.shape != (n - 1, 4):
        return False, f"shape {z.shape} for n={n}"
    a, b = z[:, 0].astype(int), z[:, 1].astype(int)
    # a merge's children exist before it: leaves < n, merge i is node n+i
    if not (0 <= a).all() or not (0 <= b).all():
        return False, "negative cluster id"
    live = n + np.arange(n - 1)
    if (a >= live).any() or (b >= live).any():
        return False, "a merge references a cluster that does not exist yet"
    if (a == b).any():
        return False, "a merge joins a cluster to itself"
    if (np.diff(z[:, 2]) < -1e-12).any():
        return False, "heights are not monotone"
    if (np.asarray(z[:, 3]) < 2).any():
        return False, "a merge counts fewer than two leaves"
    return True, ""


def check_tie_free(V, hc):
    """The real path: distinct distances, where the port must be the library."""
    rng = np.random.default_rng(0)
    n, p = 300, 5
    x = _whiten(rng.normal(size=(n, p)))
    ref = hc._hcvvv_linkage(x)
    got = linkage_vvv(x)
    V.true("tie-free n=300: merge pairs identical",
           np.array_equal(got[:, :2], ref[:, :2]),
           f"{int((got[:, :2] != ref[:, :2]).any(axis=1).sum())} "
           f"of {len(got)} merges differ")
    V.close("tie-free n=300: merge heights", got[:, 2], ref[:, 2], TREE_TOL)
    # counts are integers: an off-by-one is a wrong tree, not a rounding
    V.true("tie-free n=300: cluster sizes identical",
           np.array_equal(got[:, 3], ref[:, 3]),
           f"{int((got[:, 3] != ref[:, 3]).sum())} of {len(got)} merge sizes differ")
    V.close("tie-free n=300: alpha agrees", _hcvvv_alpha(x),
            hc._hcvvv_alpha(x), EXACT)


def check_exact_path(V, hc):
    """The library's second reading: the O(n^3) routine, also tie-free."""
    rng = np.random.default_rng(1)
    n, p = 140, 3
    x = _whiten(rng.normal(size=(n, p)))
    ref = hc._hcvvv_linkage_exact(x, hc._hcvvv_alpha(x), 1.0)
    got = linkage_vvv(x)
    V.true("exact path n=140: merge pairs identical",
           np.array_equal(got[:, :2], ref[:, :2]),
           f"{int((got[:, :2] != ref[:, :2]).any(axis=1).sum())} "
           f"of {len(got)} merges differ")
    V.close("exact path n=140: merge heights", got[:, 2], ref[:, 2], EXACT)


def check_single_column(V, hc):
    """``p == 1`` is the branch ``_init_delta`` keeps exact (no Gram product)."""
    rng = np.random.default_rng(2)
    x = _whiten(rng.normal(size=(300, 1)))
    got, ref = linkage_vvv(x), hc._hcvvv_linkage(x)
    V.true("p=1 n=300: merge pairs identical",
           np.array_equal(got[:, :2], ref[:, :2]))
    V.close("p=1 n=300: merge heights", got[:, 2], ref[:, 2], EXACT)


def check_ties(V, hc):
    """Tied distances: measure where the two trees part, assert only validity.

    ``fcluster(..., 'maxclust')`` is the library's own cut -- ``hclass`` is a
    one-line wrapper around exactly this call -- so the partitions below are
    the ones the product would actually assign.
    """
    # Retiring nodes 0 and 1 reuses physical slot 0. On a tie, node 2
    # still precedes the newly-created node in the logical merge order.
    tied = linkage_vvv(np.zeros((8, 3)))
    expected = [[0, 1], [2, 8], [3, 9], [4, 10], [5, 11], [6, 12], [7, 13]]
    V.true("reused slots preserve logical tie order",
           np.array_equal(tied[:, :2], expected), str(tied[:, :2]))
    rng = np.random.default_rng(3)
    cases = {
        "2-D, 300 points doubled": _whiten(np.concatenate(
            [rng.normal(size=(300, 2))] * 2)),
        "3-D, 300 points doubled": _whiten(np.concatenate(
            [rng.normal(size=(300, 3))] * 2)),
    }
    for tag, x in cases.items():
        got, ref = linkage_vvv(x), hc._hcvvv_linkage(x)
        differs = int((got[:, :2] != ref[:, :2]).any(axis=1).sum())
        ok, why = _tree_is_valid(got, len(x))
        V.true(f"ties {tag}: the port's tree is well formed", ok, why)
        cuts = {k: np.array_equal(fcluster(got, k, "maxclust"),
                                  fcluster(ref, k, "maxclust"))
                for k in (3, 6, 12)}
        V.info(f"ties {tag}: merges differ / cuts identical",
               f"{differs}/{len(got)} merges; "
               + (",".join(str(k) for k, same in cuts.items() if same)
                  or "no cut"))


def check_small_cache(V, hc):
    """Compare every linkage column, even when several merges tie."""
    from statools._hcvvv import _cached_exact

    rng = np.random.default_rng(19)
    grid = np.indices((6, 6)).reshape(2, -1).T
    cases = [
        ("threshold", rng.normal(size=(200, 6)), None, 1.0),
        ("one column", rng.normal(size=(27, 1)), 0.125, 0.75),
        ("identical", np.zeros((12, 3)), None, 1.0),
        ("duplicates", np.repeat(rng.normal(size=(18, 2)), 2, axis=0), None, 1.0),
    ]
    for seed in range(20):
        perm = np.random.default_rng(seed).permutation(len(grid))
        # Mclust whitens before calling the linkage. The resulting near-ties
        # are precisely where the large-tree Gram shortcut changed the cut.
        x = hc._whiten(grid[perm].astype(np.float64), "SVD")
        cases.append((f"grid permutation {seed}", x, None, 1.0))
    for tag, data, alpha, beta in cases:
        x = np.asarray(data, dtype=np.float64)
        ref = hc._hcvvv_linkage(x, alpha=alpha, beta=beta)
        got = _cached_exact(x, _hcvvv_alpha(x) if alpha is None else alpha, beta)
        V.true(f"cached exact tree: {tag}", np.array_equal(got, ref))


def check_install(V, hc):
    """``install()`` must be the only switch, and it must be idempotent."""
    threshold = int(getattr(hc, "_HCVVV_FAST_THRESHOLD", 200))
    rng = np.random.default_rng(4)
    big = _whiten(rng.normal(size=(threshold + 60, 3)))
    small = _whiten(rng.normal(size=(40, 3)))
    before_big, before_small = hc._hcvvv_linkage(big), hc._hcvvv_linkage(small)
    V.true("install() reports it installed the patch", install() is True)
    V.true("install() is idempotent", install() is False)
    V.true("above the threshold the patch is the port",
           np.array_equal(hc._hcvvv_linkage(big), linkage_vvv(big)))
    from unittest.mock import patch

    from statools import _hcvvv

    with patch.object(_hcvvv, "_cached_exact", wraps=_hcvvv._cached_exact) as cached:
        result = hc._hcvvv_linkage(small)
    V.true("small trees use the pair cache", cached.call_count == 1)
    V.true("the cache preserves the reference exactly", np.array_equal(result, before_small))
    patched = hc._hcvvv_linkage(big)
    V.true("the patch keeps the library's merges above the threshold",
           np.array_equal(patched[:, :2], before_big[:, :2]))
    V.close("the patch keeps the library's heights above the threshold",
            patched[:, 2], before_big[:, 2], EXACT)


def main():
    t0 = time.perf_counter()
    print("statools._hcvvv against mclust_py's own VVV linkage\n")
    hc = _library()
    V = Verdict()
    if hc is None:
        print("  .... mclust_py is not installed: pip install statools[cluster]")
        print("\nSKIP  check_hcvvv -- the oracle is not installed "
              "(this is not a pass)")
        raise SystemExit(SKIP)
    check_tie_free(V, hc)
    check_exact_path(V, hc)
    check_single_column(V, hc)
    check_ties(V, hc)
    check_small_cache(V, hc)
    check_install(V, hc)
    elapsed = time.perf_counter() - t0
    print(f"\n{V.n - V.failed}/{V.n} claims passed   ({elapsed:.2f} s)")
    print(f"WORST OVERALL {V.worst:.3g}x its bar "
          f"{'PASS' if V.failed == 0 else 'FAIL'}")
    raise SystemExit(0 if V.failed == 0 else 1)


if __name__ == "__main__":
    main()
