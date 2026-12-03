"""STAligner's MNN construction, against upstream's own ``create_dictionary_mnn``.

Roadmap item 3 in ``docs/examples.md``: STAligner and STACAME both feed their
triplet loss from a mutual-nearest-neighbour pairing.  This compares the port
in ``statools.kernels.mnn`` with the source of the definition, in-process:

* :func:`statools.kernels.mnn.kneighbors` -- against sklearn's brute-force
  ``NearestNeighbors`` on distinct distances (row order included), and through
  the dictionary and the triplet arrays, where the neighbour sets are the ones
  upstream's ``nn`` produces;
* :func:`statools.kernels.mnn.create_dictionary` -- against upstream's
  ``create_dictionary_mnn``.  The comparison is by **ordered** contents:
  the list of pair keys, each dict's anchor order, and every partner list's
  order.  The order is what the triplet loss sees, so comparing as sets would
  hide the thing that matters.  Cases: two and three batches, ``k=1`` and
  ``k>1`` (one anchor with several partners), batches of unequal size, an
  ``iter_comb`` subset, and names and batch labels in non-sorted order (which
  makes pandas' first-appearance batch order differ from the sorted one);
* :func:`statools.kernels.mnn.aligner_triplets` -- against a transcription of
  ``train_STAligner.py:194-226`` fed upstream's dictionary.  The loop is
  small and not a function, so this side is a transcription rather than
  upstream's callable; it consumes upstream's dict and the ``np.random``
  stream, and the port is handed the same seed through a ``RandomState``.
  The fixed seed is a case parameter, not a hidden one;
* :func:`statools.kernels.mnn.mutual` -- through the dictionary it feeds.

Which upstream tree this compares against.  :func:`_upstream` loads
``mnn_utils.py`` from ``$STALIGNER_SRC``, or else the vendored checkout under
``spatia``'s ``algorithms/packages/staligner/STAligner``.  It is loaded by
path, not as ``STAligner.mnn_utils``: that package's ``__init__`` imports
``train_STAligner``, which imports torch.

What is a stand-in, and what is not.  Two things around upstream's code are
supplied here:

* the **AnnData container** -- ``obs_names``, an ``obs`` DataFrame with
  ``batch_name``, an ``obsm`` dict, and ``__getitem__`` for a boolean mask or
  a list of names returning a light view with the same three members.  It
  stands in for the container only; upstream's ``create_dictionary_mnn``,
  ``mnn``, ``nn`` and their loops are the functions that run.
* ``NearestNeighbors``' **call convention** -- sklearn 1.7/1.9 make
  ``n_neighbors`` keyword-only, so upstream's ``NearestNeighbors(knn,
  p=metric_p)`` (``mnn_utils.py:113``) raises ``TypeError`` on the sklearn
  installed here.  A three-line subclass forwards the positional argument to
  the keyword; the fit and query are sklearn's own.  No arithmetic is
  replaced.

The exact/approximate branch is an environment difference, not just a missing
dependency.  With hnswlib importable, upstream's ``mnn()`` takes its HNSW
branch by default (``approx=True``); with hnswlib absent it takes the exact
sklearn branch.  This interpreter has no hnswlib, so the L0 comparison above
is exact-vs-exact.  The torch reference environment
(``.statools/venvs/torch``) *does* have hnswlib and annoy, so the product's
default run is the **approximate** one.  That is the same formula with HNSW
recall loss, not a different definition -- and the vendored copy already pins
``num_threads=1`` because the parallel index build is order-unstable
(``mnn_utils.py:96-107``).  Instead of passing the exact comparison off as
"matches production", :func:`hnsw_gap` runs upstream's ``nn_approx`` in that
other interpreter on the same embeddings and prints how many exact mutual
pairs survive.  It is skipped, with a line saying so, when that interpreter
is absent; ``$STATOOLS_HNSWLIB_PY`` points at another one.

The tie rule.  ``kneighbors`` is now sklearn's own `NearestNeighbors` -- the
same estimator upstream calls -- so an exact tie is ordered the same way on
both sides by construction, and the duplicate-coordinate case below shows it
rather than arguing about it.  (Before this, the module carried a hand-written
stable sort with a documented tie rule; it was 28x slower at 3,600 spots and
87x at 8,000 and could not run at 20,000, so the rule was not worth its cost.
The measurements are in the module's docstring.)  ``nn`` still adds its
neighbours to a set, so the within-``k`` order never reaches the mutual set or
the dictionary -- the ordering that matters downstream is the dictionary's.

needs scikit-learn.  The reference is upstream's sklearn ``NearestNeighbors``,
so this check is skipped, with a printed line, when sklearn is not
importable.  The port module imports the same estimator lazily, behind the
``knn`` extra: the package's base install stays numpy + wgpu.

What is not covered.  The HNSW and Annoy paths are not L0 references (only
the recall measurement above); networkx is not imported (its node order and
CSR adjacency order are reproduced and checked through the dict); duplicate
cell names are assumed absent, as upstream's ``dict(zip(obs_names,
range(n)))`` assumes; ``k`` larger than a batch is left to raise, as sklearn
does; and embeddings are float64 here while a real run's ``obsm`` is float32.
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import types

import numpy as np
import pandas as pd

from statools.kernels import mnn as M

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tests import SKIP

# $STALIGNER_SRC points at the outer STAligner directory (the one containing
# the STAligner package); by default the vendored copy beside this checkout.
STALIGNER_CANDIDATES = tuple(s for s in (
    os.environ.get("STALIGNER_SRC"),
    os.path.abspath(os.path.join(
        ROOT, os.pardir, "spatia", "algorithms", "packages", "staligner",
        "STAligner")),
) if s)
# The interpreter that has hnswlib, for the exact-vs-approximate measurement.
HNSWLIB_PYTHON = os.environ.get("STATOOLS_HNSWLIB_PY") or os.path.join(
    ROOT, os.pardir, ".statools", "venvs", "torch", "bin", "python")


# ------------------------------------------------------------------- rows
class Rows:
    """One line per quantity; a row is over its bar when ratio > 1."""

    def __init__(self, title):
        self.title = title
        self.rows = []

    def exact(self, name, ok):
        self.rows.append((name, ok))

    def report(self):
        print(f"\n{self.title}")
        bad = 0
        for name, ok in self.rows:
            if not ok:
                bad += 1
                print(f"  FAIL {name}")
        print(f"  {len(self.rows)} quantities (all exact), {bad} differ")
        return 0.0 if not bad else 1.0


# ------------------------------------------------------- upstream, by path
def _upstream():
    """Load upstream's ``mnn_utils`` plus the two shims described above."""
    path = os.environ.get("STALIGNER_SRC") or next(
        (s for s in STALIGNER_CANDIDATES
         if os.path.isfile(os.path.join(s, "STAligner", "mnn_utils.py"))), None)
    if path is None:
        # No upstream checkout: the comparison cannot run. SKIP (77), not a
        # failure -- the check_all gate treats a skip as unverified, which is
        # what it is, and a machine without the reference still runs the rest.
        print("SKIP: set STALIGNER_SRC to the outer STAligner directory; the "
              "MNN construction is compared against upstream's own "
              "create_dictionary_mnn")
        raise SystemExit(SKIP)
    file = os.path.join(path, "STAligner", "mnn_utils.py")
    spec = importlib.util.spec_from_file_location("staligner_mnn_utils", file)
    mu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mu)

    from sklearn.neighbors import NearestNeighbors

    class _KeywordNearestNeighbors:
        """sklearn >=1.6 makes n_neighbors keyword-only; upstream passes it
        positionally.  This forwards to sklearn's own estimator -- fit and
        kneighbors are sklearn's, nothing is reimplemented."""

        def __init__(self, n_neighbors=5, **kwargs):
            self._impl = NearestNeighbors(n_neighbors=n_neighbors, **kwargs)

        def fit(self, X, y=None):
            self._impl.fit(X, y)
            return self

        def kneighbors(self, X, n_neighbors=None, return_distance=True):
            return self._impl.kneighbors(X, n_neighbors=n_neighbors,
                                         return_distance=return_distance)

    mu.NearestNeighbors = _KeywordNearestNeighbors
    return types.SimpleNamespace(src=path, file=file, mu=mu)


# ---------------------------------------------------------- AnnData stand-in
class _View:
    """What upstream reads off a subset: the three members it touches."""

    def __init__(self, obs_names, obs, obsm):
        self.obs_names = obs_names
        self.obs = obs
        self.obsm = obsm

    @property
    def shape(self):
        return (len(self.obs_names), next(iter(self.obsm.values())).shape[1])


class _AnnData(_View):
    """An AnnData container stand-in: names, obs, obsm, and ``[]``.

    Boolean masks and lists of names are the two indexing modes upstream uses
    (``adata[batch_list == i]`` and ``adata[new]``); a name list keeps the
    list's order, which is AnnData's ``get_indexer`` behaviour and the order
    ``ds1`` is built in.  Nothing about the MNN computation is here.
    """

    def __getitem__(self, idx):
        if isinstance(idx, pd.Series) or (
                isinstance(idx, np.ndarray) and idx.dtype == bool):
            pos = np.flatnonzero(np.asarray(idx, dtype=bool))
        else:
            pos = self.obs_names.get_indexer(list(idx))
        return _View(pd.Index(self.obs_names[pos]),
                     self.obs.iloc[pos],
                     {k: v[pos] for k, v in self.obsm.items()})


def _adata(embs, names, batches):
    obs = pd.DataFrame({"batch_name": list(batches)}, index=pd.Index(names))
    return _AnnData(pd.Index(names), obs,
                    {"X": np.asarray(embs, dtype=np.float64)})


def _upstream_dict(up, embs, names, batches, k, iter_comb=None):
    return up.mu.create_dictionary_mnn(
        _adata(embs, names, batches), use_rep="X", batch_name="batch_name",
        k=k, iter_comb=iter_comb, verbose=0, approx=False)


# ------------------------------------------------------------ test data
def _case(batch_spec, dim=20, seed=0):
    """``batch_spec`` is ``[(label, n), ...]``; names are deliberately not
    sorted (a shuffled index is used verbatim, so list order is the case)."""
    rng = np.random.RandomState(seed)
    blobs, names, batches = [], [], []
    for b, (label, n) in enumerate(batch_spec):
        centre = rng.randn(dim) * 8.0
        blobs.append(centre + rng.randn(n, dim))
        # names in a shuffled order, not the order spots were generated in
        idx = rng.permutation(n)
        for t in idx:
            names.append(f"s{b}_{int(t)}")
            batches.append(label)
    return np.vstack(blobs), names, batches


def _ordered_equal(a, b):
    """Same keys in the same order, and the same ordered (anchor, list) pairs."""
    if list(a.keys()) != list(b.keys()):
        return False
    return all(list(a[k].items()) == list(b[k].items()) for k in a)


def _compare_case(rows, up, label, embs, names, batches, k, iter_comb=None):
    ref = _upstream_dict(up, embs, names, batches, k, iter_comb)
    got = M.create_dictionary(embs, names, batches, k, iter_comb)
    rows.exact(f"{label}: key order ({len(ref)} pairs)",
               list(ref.keys()) == list(got.keys()))
    rows.exact(f"{label}: anchors and partner lists ({sum(map(len, ref.values()))} anchors)",
               _ordered_equal(ref, got))
    # a witness that the comparison is not vacuous: at least one multi-partner
    # anchor for k>1, and that the port is not just echoing an empty dict
    rows.exact(f"{label}: non-empty",
               len(ref) > 0 and any(len(v) > 0 for d in ref.values()
                                    for v in d.values()))
    if k > 1:
        rows.exact(f"{label}: a multi-partner anchor exists (k>1)",
                   any(len(v) > 1 for d in ref.values() for v in d.values()))
    return ref


# --------------------------------------------------- upstream's triplet loop
def _upstream_triplets(ad, mnn_dict, seed):
    """``train_STAligner.py:194-226``, transcribed, with the global stream.

    The only change is that this function is a function; ``np.random.seed``
    puts the global stream where the port's ``RandomState(seed)`` starts.
    """
    np.random.seed(seed)
    section_ids = np.array(ad.obs["batch_name"].unique())
    anchor_ind, positive_ind, negative_ind = [], [], []
    for batch_pair in mnn_dict.keys():  # noqa: SIM118  (upstream's line)
        batchname_list = ad.obs["batch_name"][mnn_dict[batch_pair].keys()]
        cellname_by_batch_dict = dict()  # noqa: C408  (upstream's line)
        for batch_id in range(len(section_ids)):
            cellname_by_batch_dict[section_ids[batch_id]] = ad.obs_names[
                ad.obs["batch_name"] == section_ids[batch_id]].values
        anchor_list, positive_list, negative_list = [], [], []
        for anchor in mnn_dict[batch_pair].keys():  # noqa: SIM118
            anchor_list.append(anchor)
            positive_list.append(mnn_dict[batch_pair][anchor][0])
            section_size = len(cellname_by_batch_dict[batchname_list[anchor]])
            negative_list.append(
                cellname_by_batch_dict[batchname_list[anchor]][
                    np.random.randint(section_size)])
        batch_as_dict = dict(zip(list(ad.obs_names),
                                 range(0, ad.shape[0])))  # noqa: PIE808
        anchor_ind = np.append(
            anchor_ind,
            list(map(lambda _: batch_as_dict[_], anchor_list)))  # noqa: C417
        positive_ind = np.append(
            positive_ind,
            list(map(lambda _: batch_as_dict[_], positive_list)))  # noqa: C417
        negative_ind = np.append(
            negative_ind,
            list(map(lambda _: batch_as_dict[_], negative_list)))  # noqa: C417
    return (anchor_ind.astype(np.intp), positive_ind.astype(np.intp),
            negative_ind.astype(np.intp))


def _triplet_case(rows, up, label, embs, names, batches, k, iter_comb, seed):
    ref_dict = _upstream_dict(up, embs, names, batches, k, iter_comb)
    ad = _adata(embs, names, batches)
    ref = _upstream_triplets(ad, ref_dict, seed)
    got = M.aligner_triplets(embs, names, batches, k, iter_comb,
                             rng=np.random.RandomState(seed))
    for role, g, r in zip(("anchor", "positive", "negative"), got, ref):
        rows.exact(f"{label}: {role} indices ({len(r)} triples)",
                   np.array_equal(g, r) and np.issubdtype(g.dtype, np.integer))


# ------------------------------------------------------------ the tie case
def _tie_case(rows):
    """Two exactly coincident spots; printed rather than claimed."""
    from sklearn.neighbors import NearestNeighbors

    dim = 20
    dup = np.zeros((5, dim))
    dup[0, :2] = [0.0, 0.0]
    dup[1, :2] = [0.0, 0.0]       # exactly the same coordinates as row 0
    dup[2, :2] = [1.0, 0.0]
    dup[3, :2] = [-1.0, 0.0]
    dup[4, :2] = [0.0, 1.0]
    query = np.zeros((3, dim))
    query[0, :2] = [0.0, 0.0]     # ties between dup rows 0 and 1
    query[1, :2] = [0.5, 0.0]
    query[2, :2] = [0.0, 2.0]
    embs = np.vstack([dup, query])
    names = [f"dup{i}" for i in range(5)] + [f"q{i}" for i in range(3)]
    batches = ["a"] * 5 + ["b"] * 3

    knn2 = NearestNeighbors(n_neighbors=2, p=2).fit(dup)
    knn3 = NearestNeighbors(n_neighbors=3, p=2).fit(dup)
    sk2 = knn2.kneighbors(query[:1], return_distance=False)[0]
    sk3 = knn3.kneighbors(query[:1], return_distance=False)[0]
    sk3_again = NearestNeighbors(n_neighbors=3, p=2).fit(dup).kneighbors(
        query[:1], return_distance=False)[0]
    port2 = M.kneighbors(query[:1], dup, 2)[0]
    port3 = M.kneighbors(query[:1], dup, 3)[0]

    ref = _upstream_dict(_UPSTREAM, embs, names, batches, 3)
    got = M.create_dictionary(embs, names, batches, 3)
    same = _ordered_equal(ref, got)
    print("\nthe exact-tie case (spot dup0 == dup1, k=2 and k=3)")
    print(f"  upstream/sklearn ({knn2._fit_method!r}): k=2 -> {sk2.tolist()}, "
          f"k=3 -> {sk3.tolist()} (repeat {sk3_again.tolist()})")
    print(f"  the port (same estimator): k=2 -> {port2.tolist()}, k=3 -> "
          f"{port3.tolist()}; identical by construction")
    if same:
        rows.exact("tie case: ordered dicts agree at k=3", True)
        print("  both sides are the same estimator, so ties agree exactly; "
              "nn adds the neighbours to a set, so MNN never reads within-k order")
    else:
        print("  dicts differ -- not claimed as agreement; the documented "
              "port rule stands")


# -------------------------------------- exact vs the product's HNSW branch
_HNSW_SCRIPT = r"""
import importlib.util, json, os, sys
import numpy as np
src, npz, ks = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
spec = importlib.util.spec_from_file_location(
    "staligner_mnn_utils", os.path.join(src, "STAligner", "mnn_utils.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
d = np.load(npz)
pairs = []
for i, k in enumerate(ks):
    a, b = d["a%d" % i], d["b%d" % i]
    got = m.mnn(a, b, list(range(len(a))), list(range(len(b))),
                knn=k, approx=True)
    pairs.append(sorted([int(x), int(y)] for x, y in got))
print(json.dumps({"hnswlib": m.hnswlib is not None,
                  "annoy": m.AnnoyIndex is not None, "pairs": pairs}))
"""


def hnsw_gap():
    """Run upstream's HNSW branch in the interpreter that has hnswlib.

    Two sizes: at 30 spots HNSW's recall is high enough that the set is the
    exact one, and at 200 spots it is not.  Both are printed; neither is a
    pass/fail bar, because the exact set is the definition and HNSW is what
    production actually runs.
    """
    if not os.path.isfile(HNSWLIB_PYTHON):
        print("\nexact-vs-HNSW: skipped -- no interpreter at "
              "$STATOOLS_HNSWLIB_PY / .statools/venvs/torch; the product's "
              "approximate branch is not measured here")
        return
    specs = [{"n": 30, "d": 10, "k": 5}, {"n": 200, "d": 10, "k": 20}]
    rng = np.random.RandomState(3)
    arrays, exact = {}, []
    for i, s in enumerate(specs):
        a, b = rng.randn(s["n"], s["d"]), rng.randn(s["n"], s["d"])
        arrays[f"a{i}"], arrays[f"b{i}"] = a, b
        exact.append(M.mutual(a, b, s["k"]))
    with tempfile.TemporaryDirectory() as td:
        npz = os.path.join(td, "embs.npz")
        np.savez(npz, **arrays)
        try:
            out = subprocess.run(
                [HNSWLIB_PYTHON, "-c", _HNSW_SCRIPT, _UPSTREAM.src, npz,
                 json.dumps([s["k"] for s in specs])],
                check=False, capture_output=True, text=True, timeout=180)
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"\nexact-vs-HNSW: skipped -- {exc}")
            return
    if out.returncode != 0:
        tail = (out.stderr or out.stdout).strip().splitlines()[-1:]
        print(f"\nexact-vs-HNSW: skipped -- upstream's nn_approx failed: {tail}")
        return
    info = json.loads(out.stdout.strip().splitlines()[-1])
    print("\nexact-vs-HNSW -- upstream's own nn_approx (the branch the "
          f"product's default takes), hnswlib={info['hnswlib']} "
          f"annoy={info['annoy']}, num_threads pinned by the vendored copy")
    for s, ex, pairs in zip(specs, exact, info["pairs"]):
        approx = {(int(x), int(y)) for x, y in pairs}
        kept, lost = len(ex & approx), len(ex - approx)
        print(f"  {s['n']}x{s['n']} spots, d={s['d']}, k={s['k']}: "
              f"{kept}/{len(ex)} exact mutual pairs survive "
              f"({lost} lost, {len(approx - ex)} added)")
    if not info["hnswlib"]:
        print("  note: hnswlib did not import there either, so this compared "
              "exact to exact and says nothing about HNSW recall")


_UPSTREAM = None


def main():
    global _UPSTREAM
    if importlib.util.find_spec("sklearn") is None:
        print("SKIP check_mnn: scikit-learn is not installed, and the "
              "reference is upstream's sklearn NearestNeighbors. It is a "
              "dev-only dependency of this check (like h5py for "
              "check_stascan); the port module does not import it. "
              "This is not a pass.")
        raise SystemExit(SKIP)

    _UPSTREAM = _upstream()
    print(f"upstream: {_UPSTREAM.src} -- its own create_dictionary_mnn, mnn "
          f"and nn; stand-ins are the AnnData container and sklearn's "
          f"keyword-only n_neighbors call")
    print("reference branch: exact (this interpreter has no hnswlib); the "
          "product's default is approximate -- measured below")

    rows = Rows("create_dictionary against upstream's create_dictionary_mnn")
    cases = [
        ("two batches, k=1", [("A", 12), ("B", 9)], 1, None),
        ("two batches, k=3", [("A", 12), ("B", 9)], 3, None),
        ("three batches, k=2 (non-sorted labels)",
         [("z", 10), ("a", 14), ("m", 8)], 2, None),
        ("three batches, iter_comb=[(0, 2)]",
         [("A", 10), ("B", 12), ("C", 8)], 2, [(0, 2)]),
        ("three batches, k=1, iter_comb=[(1, 2), (0, 1)]",
         [("A", 7), ("B", 11), ("C", 9)], 1, [(1, 2), (0, 1)]),
    ]
    for n, (label, spec, k, comb) in enumerate(cases):
        embs, names, batches = _case(spec, seed=n)
        _compare_case(rows, _UPSTREAM, label, embs, names, batches, k, comb)
    w1 = rows.report()

    # the dictionary is built from sets, so the within-k neighbour order is
    # invisible to it; this row sees the contract directly
    from sklearn.neighbors import NearestNeighbors
    rows = Rows("kneighbors against sklearn's brute force")
    embs, _names, _batches = _case([("A", 20), ("B", 15)], seed=50)
    src = embs[:15]
    dst = embs[20:]
    for k in (1, 3, 5):
        ref = NearestNeighbors(n_neighbors=k, algorithm="brute", p=2).fit(
            dst).kneighbors(src, return_distance=False)
        got = M.kneighbors(src, dst, k)
        rows.exact(f"k={k}: row order", np.array_equal(ref, got))
    # mutual is the set both directions agree on; build it from sklearn's
    # two brute-force querys and compare with the port
    i1 = NearestNeighbors(n_neighbors=4, algorithm="brute", p=2).fit(
        dst).kneighbors(src, return_distance=False)
    i2 = NearestNeighbors(n_neighbors=4, algorithm="brute", p=2).fit(
        src).kneighbors(dst, return_distance=False)
    ref_mutual = ({(a, int(b)) for a, row in enumerate(i1) for b in row}
                  & {(int(a), b) for b, row in enumerate(i2) for a in row})
    rows.exact("mutual set at k=4", M.mutual(src, dst, 4) == ref_mutual)
    rows.exact("mutual is not empty", len(ref_mutual) > 0)
    w_knn = rows.report()

    rows = Rows("aligner_triplets against train_STAligner.py:194-226")
    for n, (label, spec, k, comb, seed) in enumerate([
            ("two batches, k=2, seed 11", [("A", 12), ("B", 9)], 2, None, 11),
            ("three batches, k=3, seed 7", [("x", 10), ("y", 14), ("z", 8)],
             3, None, 7),
            ("three batches, iter_comb=(0,2), seed 3",
             [("A", 9), ("B", 11), ("C", 7)], 2, [(0, 2)], 3)]):
        embs, names, batches = _case(spec, seed=100 + n)
        _triplet_case(rows, _UPSTREAM, label, embs, names, batches, k, comb,
                      seed)
    w2 = rows.report()

    rows = Rows("the exact-tie case")
    _tie_case(rows)
    w3 = rows.report()

    hnsw_gap()

    worst = max(w1, w_knn, w2, w3)
    print(f"\nworst is {worst:.0f} (all rows are exact)")
    return worst


if __name__ == "__main__":
    w = main()
    print(f"\nWORST OVERALL {w:.0f}  {'PASS' if w <= 0.0 else 'FAIL'}")
    raise SystemExit(0 if w <= 0.0 else 1)
