from __future__ import annotations

import numpy as np

from statools.errors import ToolError
from statools.kernels.stavag._notes import LGBM_PARAMS

# The card's accepted permutation counts: 1, or 100..1000. Upstream raises for
# 2..99 at STAVAG.py:211, and the card's range stops at 1000.
MIN_NULL_PERM, MAX_NULL_PERM = 100, 1000


def _centered_norms(r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = r - r.mean(axis=0)
    return c, (c * c).sum(axis=0)


def _lightgbm():
    """LightGBM at the one call site that fits; extra ``statools[lgbm]``."""
    try:
        import lightgbm
    except ImportError as exc:  # the optional extra is not installed
        raise ToolError(
            "hvg_failed",
            "STAVAG's statistic is the gain importance of one 1000-tree "
            "LightGBM regressor per axis, and lightgbm is not installed",
            fix="pip install statools[lgbm]") from exc
    return lightgbm


def _gain_importances(lgb, x: np.ndarray, y: np.ndarray,
                      seed: int) -> np.ndarray:
    """``(n_genes, n_axes)`` gain importances, one cloned booster per axis.

    Upstream wraps ``lgb.LGBMRegressor`` in sklearn's ``MultiOutputRegressor``,
    which clones that estimator once per output column and fits the clones
    independently; this loop is that same computation without sklearn as a
    dependency (``tests/check_stavag.py`` measures the two against each
    other). ``random_state=seed`` is the pin upstream does not make, and
    every fit in a run carries the same one, as upstream's implicit default
    is the same for every fit.
    """
    gains = np.empty((x.shape[1], y.shape[1]), dtype=np.float64)
    for k in range(y.shape[1]):
        model = lgb.LGBMRegressor(**LGBM_PARAMS, random_state=int(seed))
        model.fit(x, y[:, k])
        gains[:, k] = np.asarray(model.feature_importances_, dtype=np.float64)
    return gains


def _single_perm_sps(observed, rand):
    """Count null scores >= each observation without a genes² matrix."""
    lower = np.searchsorted(np.sort(rand), observed, side="left")
    return (1.0 + (rand.size - lower)) / (rand.size + 1.0)


def empirical_pvalues(observed: np.ndarray, null: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Upstream's ``(1 + #{null >= observed}) / (num_perm + 1)`` per gene.

    ``null`` is ``(num_perm, n_genes)``. Ties count against the gene, as in
    ``STAVAG.py:253`` and ``STAVAG.py:416``. Returns ``(pval, null_mean)``.
    """
    obs = np.asarray(observed, dtype=np.float64).reshape(-1)
    mat = np.asarray(null, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] != obs.size:
        raise ValueError("null must be (num_perm, n_genes) matching observed")
    counts = (mat >= obs[None, :]).sum(axis=0)
    pval = (counts + 1.0) / (mat.shape[0] + 1.0)
    return pval, mat.mean(axis=0)


# ---------------------------------------------------------------- validation
def _check_num_perm(num_perm) -> int:
    if isinstance(num_perm, bool) or not isinstance(num_perm, (int, np.integer)):
        raise ToolError(
            "invalid_num_perm", f"num_perm={num_perm!r} is not an integer",
            fix="use 1 for the single random baseline, or 100..1000 for the "
                "empirical null", retry_with={"num_perm": 1})
    num_perm = int(num_perm)
    if num_perm == 1 or MIN_NULL_PERM <= num_perm <= MAX_NULL_PERM:
        return num_perm
    raise ToolError(
        "invalid_num_perm",
        f"num_perm={num_perm} has no upstream path: 2..99 raises at "
        "STAVAG.py:211, and the card accepts 1 or 100..1000",
        fix="use 1 for the single random baseline, or 100..1000 for the "
            "empirical null",
        retry_with={"num_perm": 1 if num_perm < MIN_NULL_PERM else MAX_NULL_PERM})


def _check_threshold(threshold) -> float:
    threshold = float(threshold)
    if not 0.0 < threshold <= 1.0:
        raise ValueError(f"threshold={threshold} must lie in (0, 1]")
    return threshold
