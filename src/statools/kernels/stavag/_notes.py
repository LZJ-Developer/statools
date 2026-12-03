"""stavag: spatially variable genes by LightGBM gain, with no WGSL kernel.

``STAVAG.py`` upstream fits one 1000-tree LightGBM regressor per coordinate
axis and reports that model's gain importance for each gene (``DVG_detection``
at ``STAVAG.py:105``); ``TVG_detection`` (``STAVAG.py:277``) repeats the fit
for a one-dimensional temporal axis, and ``gene_modules`` (``STAVAG.py:437``)
clusters the reported genes by expression correlation. This module runs the
same models with the same parameters and reads the same quantity --
``feature_importances_`` under ``importance_type='gain'`` -- so a table here
answers upstream's question ("how much did this gene's splits reduce squared
error when predicting this axis") rather than a different association
statistic. The permutation machinery is upstream's too: one row-shuffled
refit for ``num_perm=1`` (``sps`` scores, or a percentile cut on the shuffled
model's importances), and an empirical null of at least 100 refits with
``(1 + #{null >= observed}) / (num_perm + 1)`` p-values.

Seeding
    Upstream sets ``np.random.seed(0)`` for its row shuffles but passes no
    ``random_state`` to the booster, so each fit takes LightGBM's C++
    defaults -- which do not reproduce the trees of ``random_state=0``
    (measured on this host: different importances for the same input). This
    port pins both halves from one ``seed``: ``random_state=seed`` on every
    fit and ``np.random.RandomState(seed)`` for the shuffles, so a run is
    reproducible. At ``seed=0`` the shuffle sequence is upstream's exactly and
    the boosters are upstream's under an explicit seed instead of its implicit
    default; ``tests/check_stavag.py`` passes the same seed to the reference.

Why no WGSL kernel
    There are no gradients and no per-spot arithmetic to keep resident. The
    whole cost is ``num_perm`` row shuffles, each followed by one 1000-tree
    LightGBM fit per axis, and that fit is LightGBM's own C++ code on the
    host. ``num_perm`` is the knob that sets the cost: 1 is upstream's single
    random baseline, and the empirical-null branch accepts 100..1000 (2..99
    has no upstream path). The module's own complexity is the permutation
    loop and the table construction, not a device path.

    ``python -m tests.check_stavag`` runs upstream's own ``DVG_detection``,
    ``TVG_detection`` and ``gene_modules`` in-process against this module, and
    checks the failure codes.

LightGBM is an optional extra (``pip install statools[lgbm]``), imported
inside the function that fits, so ``import statools`` does not load it and
``python -m tests.quick`` never does. Without it the tool raises
``hvg_failed`` -- the package's code for an optional engine that is missing --
with that install line as the ``fix``.

Preprocessing is the caller's, as elsewhere in this package: expression
arrives normalised and log-transformed, as the card's recipe does before
``DVG_detection``. ``n_hvg`` caps the gene universe by variance, the
transparent stand-in for the card's scanpy HVG subsetting.
"""

from __future__ import annotations

# Upstream names the first four axes; beyond four there is no name to borrow
# (``generate_coord_dict`` refuses n_dim > 4), so the extra columns are v4, ...
AXIS_NAMES = ("x", "y", "z", "a")


# ---------------------------------------------------------------- statistic
# Upstream's booster, verbatim from ``DVG_detection`` (STAVAG.py:148-160) and
# ``TVG_detection`` (STAVAG.py:325-337). ``importance_type='gain'`` is what
# makes ``feature_importances_`` the gain and not the split count.
LGBM_PARAMS = {
    "n_estimators": 1000,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "objective": "regression",
    "metric": "mse",
    "boosting_type": "gbdt",
    "colsample_bytree": 0.2,
    "subsample": 0.9,
    "subsample_freq": 5,
    "importance_type": "gain",
    "verbosity": -1,
}
