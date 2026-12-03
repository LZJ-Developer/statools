"""stavag's acceptance test: this port against upstream's own functions.

The reference is upstream's code, run in-process. ``DVG_detection``,
``TVG_detection`` and ``gene_modules`` from ``STAVAG.py`` are loaded by path
from ``$STAVAG_SRC`` (or the vendored checkout beside this one) and called on
the same array this port is fed, so the comparison is against the definition
rather than a transcription of it -- the port's statistic is a LightGBM gain
with no closed form, and a re-implementation of it would only prove the
transcription.

What is supplied, and what is not.  Three things around upstream's code are
stand-ins; none touches a formula:

* the **AnnData container** -- ``X``, ``var.index``, and ``adata[:, genes]
  .to_df()`` for ``gene_modules``.  ``DVG_detection``, ``TVG_detection`` and
  ``gene_modules`` themselves, their fits, their permutation loops and their
  p-value arithmetic are upstream's;
* the **progress widget** ``tqdm_notebook`` -- replaced by an identity
  iterator, because the notebook widget needs a kernel.  The product's own
  runner makes the same replacement (with plain ``tqdm``); it is not part of
  the computation;
* the **booster's seed** -- upstream passes none, so the check injects the
  port's seed through the estimator factory described under Seed below.

Upstream's other module-level imports (``scanpy``, ``tqdm``, ``matplotlib``)
are needed to load ``STAVAG.py`` but are not used by the three functions run
here: ``from __future__ import annotations`` keeps ``sc.AnnData`` a string,
``tqdm_notebook`` is replaced, and no plotting call happens.  They are
imported for real, not stubbed, so this check needs the interpreter that
already runs the other upstream-model checks.

Seed.  Upstream calls ``np.random.seed(0)`` for its row shuffles but passes no
``random_state`` to the booster, so its fits take LightGBM's C++ defaults.
Those are not the trees of ``random_state=0`` -- on this fixture the unpinned
importances differ from the pinned ones, and the line is printed below rather
than hidden.  The port therefore pins one ``seed`` into both halves, and
:func:`_seeded` gives upstream the same pin: it replaces ``STAVAG.lgb`` with a
factory that adds ``random_state=seed`` to the params upstream already builds.
Every fit is still LightGBM's; ``MultiOutputRegressor`` clones the real
estimator the factory returns.

Threads.  Both sides run at LightGBM's default thread count.  On this fixture
the two sides agree bit for bit, so a thread pin is not needed to make the
comparison hold; ``num_threads`` is not set on either side.

Comparisons: per-gene gain importances and ``sps`` scores on the
``num_perm=1`` / ``sps=True`` branch, the selected-gene sets at the card's
threshold 0.05, the per-gene ``pval`` and ``null_mean`` of the ``num_perm=100``
branch (with the whole p-value vector visible via ``threshold=1.0``, a
kernel-level call -- the card's own window is [0.001, 0.5]), the TVG branches,
and the two module matrices.  The empirical branch is compared for DVG only;
TVG shares ``empirical_pvalues`` and the same per-axis fit, so its
``num_perm>1`` path is the same code on one axis and is not rerun here.

Bar.  Gains, sps and p-values are compared with ``EXACT = 1e-12``: the measured
difference is 0.0.  The module matrices are compared with ``MODULE_TOL =
1e-12``: scipy's C correlation distance and the port's numpy one differ in the
last bit (measured 2.2e-16), which the linkage matrix inherits.

``python -m tests.check_stavag``
"""
import importlib.util
import os
import time
import types
from unittest import mock

import numpy as np
import pandas as pd

from statools.errors import ToolError
from statools.kernels.stavag import (
    dvg,
    empirical_pvalues,
    gene_modules,
    select_hvg,
    stavag,
    tvg,
)
from tests import SKIP

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# $STAVAG_SRC is the directory containing STAVAG.py; by default the vendored
# checkout beside this one.
STAVAG_CANDIDATES = tuple(s for s in (
    os.environ.get("STAVAG_SRC"),
    os.path.abspath(os.path.join(
        ROOT, os.pardir, "spatia", "algorithms", "packages", "stavag",
        "STAVAG")),
) if s)

EXACT = 1e-12       # gain, sps, pval: measured difference 0.0
MODULE_TOL = 1e-12  # scipy vs numpy correlation distance: measured 2.2e-16
NUM_PERM = 100      # the smallest accepted empirical-null count
THRESHOLD = 0.05
SEED = 0            # passed to both sides; upstream's own default differs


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
        print(f"  {'ok  ' if ok else 'FAIL'} {name:<52} {ratio:7.3f}x"
              f"{'  ' + detail if detail else ''}")

    def close(self, name, got, want, bar=EXACT):
        got = np.asarray(got, dtype=float)
        want = np.asarray(want, dtype=float)
        finite = np.isfinite(got) & np.isfinite(want)
        err = float(np.abs(got[finite] - want[finite]).max()) if finite.any() else 0.0
        nan_mismatch = int(np.count_nonzero(np.isnan(got) != np.isnan(want)))
        self.claim(name, max(err / bar, nan_mismatch / bar),
                   f"max abs err {err:.3e}, {nan_mismatch} NaN mismatches")

    def true(self, name, ok, detail=""):
        self.claim(name, 0.0 if ok else 1e6, detail)

    def info(self, name, detail):
        print(f"  .... {name:<52} {detail}")


def expect(code, fn):
    """Run ``fn``; True only when it raises ToolError with this card code."""
    try:
        fn()
    except ToolError as exc:
        return exc.code == code
    except Exception:  # noqa: BLE001 - a wrong exception is a failure, not a crash
        return False
    return False


# ---------------------------------------------------------------- upstream
def _upstream():
    """Upstream's ``STAVAG.py`` as a module, loaded by path."""
    path = os.environ.get("STAVAG_SRC") or next(
        (s for s in STAVAG_CANDIDATES
         if os.path.isfile(os.path.join(s, "STAVAG.py"))), None)
    if path is None:
        print("SKIP: set STAVAG_SRC to the directory containing STAVAG.py; "
              "the statistic is compared against upstream's own "
              "DVG_detection")
        raise SystemExit(SKIP)
    spec = importlib.util.spec_from_file_location(
        "stavag_upstream", os.path.join(path, "STAVAG.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Var:
    def __init__(self, names):
        self.index = pd.Index(names)


class _GeneView:
    def __init__(self, values, names):
        self._values, self._names = values, names

    def to_df(self):
        return pd.DataFrame(self._values, columns=self._names)


class AnnDataStandIn:
    """The container only: ``X``, ``var.index``, and ``adata[:, genes]``.

    ``DVG_detection`` reads ``X`` and ``var.index``; ``gene_modules`` slices
    columns and calls ``to_df()``.  Nothing else of AnnData is reproduced and
    no arithmetic moves into this class.
    """

    def __init__(self, values, names):
        self.X = values
        self.var = _Var(names)
        self._names = [str(name) for name in names]

    def __getitem__(self, key):
        rows, columns = key
        if not isinstance(rows, slice):
            raise TypeError("the stand-in supports adata[:, genes] only")
        genes = [str(gene) for gene in columns]
        index = [self._names.index(gene) for gene in genes]
        return _GeneView(self.X[:, index], genes)


def _seeded(up, seed):
    """Give upstream's estimator construction the port's pin.

    ``STAVAG.lgb`` becomes a namespace whose ``LGBMRegressor`` is a factory
    that adds ``random_state=seed`` to the params upstream passes.  The
    estimator returned is the real one, so ``MultiOutputRegressor`` clones
    and fits it normally; the progress widget is made an identity iterator.
    """
    import lightgbm as lgb

    def make(**params):
        return lgb.LGBMRegressor(**params, random_state=int(seed))

    up.lgb = types.SimpleNamespace(LGBMRegressor=make)
    up.tqdm_notebook = lambda iterable, **kwargs: iterable


# ---------------------------------------------------------------- fixtures
def synthetic():
    """60 spots x 8 genes with a known structure.

    g0 rises along x, g1 is x^2 (a non-linear, non-monotone shape), g2 rises
    along y, g3..g5 are noise, g6 and g7 are constant, so the fixture carries
    signal, null and zero-gain genes at once.  It has enough spots that
    LightGBM's default ``min_data_in_leaf=20`` leaves leaves splittable; on
    fewer than 20 spots every gain is 0 and both sides would agree on nothing.
    """
    rng = np.random.RandomState(7)
    n = 60
    coords = rng.uniform(0.0, 1.0, (n, 2))
    x = rng.randn(n, 8) * 0.1
    x[:, 0] = coords[:, 0] + 0.05 * rng.randn(n)
    x[:, 1] = coords[:, 0] ** 2 + 0.05 * rng.randn(n)
    x[:, 2] = coords[:, 1] + 0.05 * rng.randn(n)
    x[:, 3:6] = rng.randn(n, 3)
    x[:, 6:8] = 2.0
    names = [f"g{i}" for i in range(8)]
    return x, coords, names


def _by_gene(features, values, names):
    """A table's per-gene vector, reordered into the fixture's gene order."""
    index = {str(name): i for i, name in enumerate(names)}
    out = np.full(len(names), np.nan)
    for feature, value in zip(features, values):
        out[index[str(feature)]] = float(value)
    return out


def _frame_by_gene(frame, column, names):
    return _by_gene(frame["Feature"].to_numpy(), frame[column].to_numpy(), names)


def _feature_set(table):
    if isinstance(table, pd.DataFrame):
        return {str(feature) for feature in table["Feature"]}
    return {str(feature) for feature in table.feature}


# ---------------------------------------------------------------- DVG
def check_dvg_sps(V, up, x, coords, names):
    print("DVG, num_perm=1 / sps=True: upstream's calculate_sps branch")
    port = dvg(x, coords, var_names=names, num_perm=1, sps=True, seed=SEED)
    ref = up.DVG_detection(AnnDataStandIn(x, names), coords, sps=True,
                           threshold=THRESHOLD, num_perm=1)
    planted = {"x": {"g0", "g1"}, "y": {"g2"}}
    for axis in ("x", "y"):
        table = port[axis]
        V.true(f"{axis}: sps keeps every gene",
               len(table) == len(names), f"{len(table)} rows")
        V.true(f"{axis}: same gene set as upstream",
               _feature_set(table) == _feature_set(ref[axis]))
        V.close(f"{axis}: gain importance per gene",
                _by_gene(table.feature, table.importance, names),
                _frame_by_gene(ref[axis], "Importance", names))
        V.close(f"{axis}: sps per gene",
                _by_gene(table.feature, table.sps, names),
                _frame_by_gene(ref[axis], "sps", names))
        V.true(f"{axis}: table is in descending gain",
               bool(np.all(np.diff(table.importance) <= 0)))
        top = {str(gene) for gene in table.feature[:len(planted[axis])]}
        V.true(f"{axis}: the planted genes are the top {len(planted[axis])} "
               "by gain", top == planted[axis], f"{sorted(top)}")


def check_dvg_threshold(V, up, x, coords, names):
    print("\nDVG, num_perm=1: upstream's keep_variant_genes branch")
    port = dvg(x, coords, var_names=names, num_perm=1, sps=False,
               threshold=THRESHOLD, seed=SEED)
    ref = up.DVG_detection(AnnDataStandIn(x, names), coords, sps=False,
                           threshold=THRESHOLD, num_perm=1)
    planted = {"x": {"g0", "g1"}, "y": {"g2"}}
    for axis in ("x", "y"):
        table = port[axis]
        V.true(f"{axis}: same selected set at threshold {THRESHOLD}",
               _feature_set(table) == _feature_set(ref[axis]),
               f"port {sorted(_feature_set(table))}, "
               f"upstream {sorted(_feature_set(ref[axis]))}")
        V.true(f"{axis}: the planted genes survive the cut",
               planted[axis] <= _feature_set(table))
        V.close(f"{axis}: gain of the selected genes",
                _by_gene(table.feature, table.importance, names),
                _frame_by_gene(ref[axis], "Importance", names))


def check_dvg_empirical(V, up, x, coords, names):
    print(f"\nDVG, num_perm={NUM_PERM}: upstream's empirical-null branch")
    # threshold=1.0 keeps every gene so the whole p-value vector is visible;
    # the card's own window is [0.001, 0.5] and this is a kernel-level call.
    port = dvg(x, coords, var_names=names, num_perm=NUM_PERM, sps=False,
               threshold=1.0, seed=SEED)
    ref = up.DVG_detection(AnnDataStandIn(x, names), coords, sps=False,
                           threshold=1.0, num_perm=NUM_PERM)
    for axis in ("x", "y"):
        table = port[axis]
        V.true(f"{axis}: every gene is reported at threshold=1.0",
               len(table) == len(names), f"{len(table)} rows")
        V.true(f"{axis}: same gene set as upstream",
               _feature_set(table) == _feature_set(ref[axis]))
        V.close(f"{axis}: observed gain per gene",
                _by_gene(table.feature, table.importance, names),
                _frame_by_gene(ref[axis], "Importance", names))
        V.close(f"{axis}: null_mean per gene",
                _by_gene(table.feature, table.null_mean, names),
                _frame_by_gene(ref[axis], "null_mean", names))
        V.close(f"{axis}: pval per gene",
                _by_gene(table.feature, table.pval, names),
                _frame_by_gene(ref[axis], "pval", names))
        kept = {str(name) for name, value in zip(table.feature, table.pval)
                if value <= THRESHOLD}
        ref_kept = {str(name) for name, value
                    in zip(ref[axis]["Feature"], ref[axis]["pval"])
                    if value <= THRESHOLD}
        V.true(f"{axis}: same selected set at pval <= {THRESHOLD}",
               kept == ref_kept, f"port {sorted(kept)}")


def check_tvg(V, up, x, coords, names):
    print("\nTVG, num_perm=1: upstream's TVG_detection")
    temporal = coords[:, 0]
    ref_adata = AnnDataStandIn(x, names)
    port = tvg(x, temporal, var_names=names, num_perm=1, sps=True, seed=SEED)
    ref = up.TVG_detection(ref_adata, temporal.reshape(-1, 1), sps=True,
                           threshold=THRESHOLD, num_perm=1)["T"]
    V.true("sps branch: same gene set", _feature_set(port) == _feature_set(ref))
    V.close("sps branch: gain per gene",
            _by_gene(port.feature, port.importance, names),
            _frame_by_gene(ref, "Importance", names))
    V.close("sps branch: sps per gene",
            _by_gene(port.feature, port.sps, names),
            _frame_by_gene(ref, "sps", names))

    port = tvg(x, temporal, var_names=names, num_perm=1, sps=False,
               threshold=THRESHOLD, seed=SEED)
    ref = up.TVG_detection(ref_adata, temporal.reshape(-1, 1), sps=False,
                           threshold=THRESHOLD, num_perm=1)["T"]
    V.true(f"threshold branch: same selected set at {THRESHOLD}",
           _feature_set(port) == _feature_set(ref),
           f"port {sorted(_feature_set(port))}, "
           f"upstream {sorted(_feature_set(ref))}")
    V.close("threshold branch: gain of the selected genes",
            _by_gene(port.feature, port.importance, names),
            _frame_by_gene(ref, "Importance", names))


# ---------------------------------------------------------------- modules
def check_modules(V, up, x, names):
    print("\ngene_modules against upstream's pandas + scipy")
    genes = ["g0", "g1", "g2", "g3", "g4", "g5"]
    port = gene_modules(x, names, genes, n_module_genes=50)
    Z, corr, _frame = up.gene_modules(AnnDataStandIn(x, names), genes)
    V.close("Pearson gene-gene correlation", port.corr, np.asarray(corr),
            MODULE_TOL)
    V.close("complete-linkage matrix", port.linkage, np.asarray(Z),
            MODULE_TOL)


# ---------------------------------------------------------------- seed
def check_seed(V, up, x, coords, names):
    print("\nthe seed upstream does not pass")
    seeded_ns = up.lgb
    import lightgbm as lgb
    up.lgb = lgb  # upstream's own import, with its implicit C++ default seed
    try:
        ref = up.DVG_detection(AnnDataStandIn(x, names), coords, sps=True,
                               threshold=THRESHOLD, num_perm=1)
    finally:
        up.lgb = seeded_ns
    port = dvg(x, coords, var_names=names, num_perm=1, sps=True, seed=SEED)
    for axis in ("x", "y"):
        unpinned = _frame_by_gene(ref[axis], "Importance", names)
        pinned_v = _by_gene(port[axis].feature, port[axis].importance, names)
        n_diff = int(np.count_nonzero(np.abs(unpinned - pinned_v) > EXACT))
        V.info(f"{axis}: upstream unpinned gain vs the pinned port",
               f"{n_diff}/{len(names)} genes differ; the pin changes the trees")
    V.true("the seeded shim is still in place after the unpinned run",
           up.lgb is seeded_ns)


# ---------------------------------------------------------------- failures
def check_failures(V, x, coords, names):
    print("\nfailure codes and the optional engine")
    # A 12-spot fixture: every call below either fails before a fit or is
    # allowed to, so the default min_data_in_leaf=20 leaving it with no
    # splittable leaf does not matter here.
    small = np.arange(12.0)
    small_coords = np.column_stack([small, small ** 2])
    small_x = np.column_stack([small, np.ones(12), -small])
    small_names = np.array(["a", "b", "c"])

    # num_perm is validated before any LightGBM work.
    for bad in (0, 2, 50, 99, 1001):
        V.true(f"num_perm={bad} -> invalid_num_perm",
               expect("invalid_num_perm",
                      lambda bad=bad: dvg(small_x, small_coords, num_perm=bad)))
    V.true("tvg also rejects num_perm=2",
           expect("invalid_num_perm",
                  lambda: tvg(small_x, small_coords[:, 0], num_perm=2)))
    V.true("no genes -> no_dvgs",
           expect("no_dvgs", lambda: dvg(small_x[:, :0], small_coords)))
    V.true("one coordinate column -> no_dvgs",
           expect("no_dvgs", lambda: dvg(small_x, small_coords[:, :1])))
    V.true("no genes -> no_tvgs",
           expect("no_tvgs", lambda: tvg(small_x[:, :0], small_coords[:, 0])))
    V.true("constant temporal axis -> temporal_axis_constant",
           expect("temporal_axis_constant", lambda: tvg(small_x, np.ones(12))))
    V.true("non-finite temporal axis -> missing_temporal_key",
           expect("missing_temporal_key",
                  lambda: tvg(small_x, np.r_[np.nan, np.arange(11.0)])))

    V.true("missing obs key -> missing_temporal_key",
           expect("missing_temporal_key",
                  lambda: stavag(small_x, small_coords, var_names=small_names,
                                 obs={}, temporal_key="time")))
    V.true("non-numeric obs key -> missing_temporal_key",
           expect("missing_temporal_key",
                  lambda: stavag(small_x, small_coords, var_names=small_names,
                                 obs={"time": np.array(["a"] * 11 + ["b"])},
                                 temporal_key="time")))
    V.true("constant obs key -> temporal_axis_constant",
           expect("temporal_axis_constant",
                  lambda: stavag(small_x, small_coords, var_names=small_names,
                                 obs={"time": np.ones(12)},
                                 temporal_key="time")))

    V.true("one gene -> no_module_genes",
           expect("no_module_genes",
                  lambda: gene_modules(small_x, small_names, ["a"])))
    V.true("constant gene -> gene_modules_failed",
           expect("gene_modules_failed",
                  lambda: gene_modules(small_x, small_names, ["a", "b"])))
    V.true("unknown gene -> no_module_genes",
           expect("no_module_genes",
                  lambda: gene_modules(small_x, small_names, ["a", "zzz"])))

    # Structure of the two branches, on a fixture big enough for a tree to
    # split (with fewer than 20 spots LightGBM's default min_data_in_leaf
    # makes every gain 0, on either side).
    sps = dvg(x, coords, var_names=names, num_perm=1, sps=True)["x"]
    V.true("sps branch keeps every gene", len(sps) == len(names), str(len(sps)))
    V.true("sps branch has sps, no pval",
           sps.sps is not None and sps.pval is None)
    V.true("sps is a right-tail proportion in [0, 1]",
           bool(np.all(sps.sps >= 1.0 / (len(names) + 1.0))
                and np.all(sps.sps <= 1.0)),
           str(np.round(sps.sps[:3], 3)))
    kept = dvg(x, coords, var_names=names, num_perm=1, sps=False)["x"]
    V.true("threshold branch reports a non-empty subset",
           0 < len(kept) < len(names), str(list(kept.feature)))
    null = dvg(x, coords, var_names=names, num_perm=100, sps=True)["x"]
    V.true("empirical branch ignores sps",
           null.sps is None and null.pval is not None)

    # empirical_pvalues is the formula both branches share; check the
    # boundary conventions (ties count against the gene, +1 smoothing).
    p, mean = empirical_pvalues(np.array([0.5, 0.25]),
                                np.array([[0.5, 0.0], [0.4, 0.0], [0.1, 0.0]]))
    V.close("empirical p includes ties and +1 smoothing", p, [2.0 / 4.0, 1.0 / 4.0])
    V.close("null_mean is the per-gene mean", mean, [1.0 / 3.0, 0.0])

    V.true("n_hvg keeps original gene order",
           bool(np.all(np.diff(select_hvg(x, 2)) > 0)))

    # A missing lightgbm is a named failure with the extra as the fix, not an
    # ImportError out of the middle of a fit.
    import builtins

    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "lightgbm":
            raise ModuleNotFoundError("No module named 'lightgbm'")
        return real_import(name, *args, **kwargs)

    with mock.patch("builtins.__import__", side_effect=blocked):
        try:
            dvg(x, coords, var_names=names)
        except ToolError as exc:
            V.true("missing lightgbm -> hvg_failed", exc.code == "hvg_failed",
                   exc.code)
            V.true("the fix names pip install statools[lgbm]",
                   "statools[lgbm]" in exc.fix, exc.fix)
        else:
            V.true("missing lightgbm -> hvg_failed", False, "no ToolError")

    # End to end through the driver's card-shaped signature.
    result = stavag(x, coords, var_names=names,
                    obs={"time": coords[:, 0]}, temporal_key="time",
                    modules=True, n_module_genes=3, num_perm=1,
                    threshold=THRESHOLD)
    V.true("driver returns x and y tables", set(result.dvgs) == {"x", "y"},
           str(sorted(result.dvgs)))
    V.true("driver returns the T table", result.tvgs is not None
           and result.tvgs.axis == "T")
    V.true("driver returns modules", result.modules is not None)
    V.true("summary counts match the tables",
           result.summary["n_dvgs"] == {axis: len(table)
                                       for axis, table in result.dvgs.items()})
    V.true("summary records the statistic and the seed",
           result.summary["importance"] == "lightgbm_gain"
           and result.summary["seed"] == SEED)


def main():
    t0 = time.perf_counter()
    up = _upstream()
    _seeded(up, SEED)
    print("statools.kernels.stavag against upstream's own STAVAG.py\n")
    x, coords, names = synthetic()

    V = Verdict()
    check_dvg_sps(V, up, x, coords, names)
    check_dvg_threshold(V, up, x, coords, names)
    check_dvg_empirical(V, up, x, coords, names)
    check_tvg(V, up, x, coords, names)
    check_modules(V, up, x, names)
    check_seed(V, up, x, coords, names)
    check_failures(V, x, coords, names)
    elapsed = time.perf_counter() - t0
    print(f"\n{V.n - V.failed}/{V.n} claims passed   ({elapsed:.2f} s)")
    print(f"WORST OVERALL {V.worst:.3g}x its bar "
          f"{'PASS' if V.failed == 0 else 'FAIL'}")
    raise SystemExit(0 if V.failed == 0 else 1)


if __name__ == "__main__":
    main()
