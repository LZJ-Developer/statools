"""The product's domain readout: a named engine at exactly G, or a named callable.

Every entry point that clusters an embedding into domains (stagate, seareg,
stacame and stamarker) names the engine, so the engine must live in one place:
a second copy would let one card's "mclust EEE" drift from another's.

The engine is part of the result, not an implementation detail: the same
STAligner latent scores ARI 0.3242 under k-means and 0.5743 under mclust EEE,
so a record that says only "clustered" cannot be compared to another. Entry
points therefore take a name from :data:`ENGINES` and record the name they
resolved. A callable is kept for tests and doctests only and must arrive with
a name; an unnamed callable is refused rather than recorded as "callable".

``mclust_py`` is optional and imported at its one call site, so a plain install
never loads it. Labels come back 1-based from R's convention and are shifted to
0-based here.

The number of domains is the one parameter that used to be a magic constant
(``n_domains=7``, the tutorial's value for DLPFC, which is also the annotation's
layer count). It is now ``None`` by default, and ``None`` means *the engine
chooses*: mclust's EEE model is fitted over the whole pre-declared range and
BIC picks. The range and the criterion are module constants, fixed before any
data is seen, so the chosen count cannot be whichever value scores best on the
downstream result; the record carries the whole curve next to the choice.
"""
from __future__ import annotations

import numpy as np

from statools.errors import ToolError

# The pre-declared sweep, and what makes a choice count as made. `AMBIGUOUS_BELOW`
# and `MIN_BIC_MARGIN` never change the labels or the chosen G -- they only
# decide whether the record may present it as settled or has to say `unverified`.
SWEEP = (4, 12)
AMBIGUOUS_BELOW = 0.8
MIN_BIC_MARGIN = 10.0


def ari(a, b):
    """Adjusted Rand index, 1.0 for two identical one-class partitions.

    The formula is sklearn's; kept here so a truth column -- or two tools'
    partitions -- can be scored without making the package depend on an
    optional dependency. It is checked against sklearn in the host tests.

    One definition: ``stax`` and ``stamarker`` each carried a verbatim copy and
    ``stamo`` reached into ``stamarker`` for it, which made one tool depend on
    another. How well two partitions agree is this module's fact.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape or a.ndim != 1 or a.size < 2:
        raise ValueError("ARI needs two equally long 1-D labellings")
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    table = np.zeros((int(ai.max()) + 1, int(bi.max()) + 1), np.int64)
    np.add.at(table, (ai, bi), 1)

    def comb(x):
        x = np.asarray(x, np.float64)
        return float((x * (x - 1.0) / 2.0).sum())

    cells = comb(table)
    rows = comb(table.sum(axis=1))
    cols = comb(table.sum(axis=0))
    total = comb(np.array([a.size]))
    expected = rows * cols / total
    maximum = 0.5 * (rows + cols)
    denom = maximum - expected
    if denom == 0:
        # Both partitions are one class, so they agree completely; sklearn
        # returns 1.0 for this case rather than an undefined ratio.
        return 1.0
    return float((cells - expected) / denom)


def mclust_labels(z, n_domains=None):
    """Fit mclust's EEE model at ``n_domains``, or let BIC choose in ``SWEEP``.

    Deliberately not a GMM written here: the card names mclust EEE, and a
    different model would make the partition disagree with the tool's own
    documented behaviour. Labels come back 1-based, as R's are.

    With ``n_domains=None`` the same fit covers every G in the pre-declared
    range and mclust keeps the BIC maximum. Three readings come back with it,
    because a chosen count is not evidence on its own: the per-G BIC curve, the
    margin over the runner-up, and the fraction of spots whose best posterior
    is below ``AMBIGUOUS_BELOW``. A count sitting on either edge of the range,
    or one whose margin is thinner than ``MIN_BIC_MARGIN``, is still reported --
    as ``resolved: false`` with the reason -- rather than being silently kept.
    """
    try:
        from mclust_py import Mclust, em_control
    except ImportError as exc:
        raise ToolError(
            "unknown_clustering_engine",
            f"cluster={DEFAULT_ENGINE!r} needs the mclust engine and "
            "mclust_py is not installed",
            fix="pip install statools[cluster], or pass a named callable: "
                "cluster=<(embedding, n_domains) -> labels> with "
                "cluster_name='<engine>'",
        ) from exc
    # Mclust starts from an agglomerative pass, and that pass -- not the EM --
    # is the cost: minutes on a 3,611-spot embedding versus about a second with
    # the exact closed-form initialisation in `_hcvvv`. It changes no result;
    # it only stops the public entry point from looking like it has hung.
    from statools._hcvvv import install as install_fast_init

    install_fast_init()
    swept = n_domains is None
    grid = list(range(SWEEP[0], SWEEP[1] + 1)) if swept else [int(n_domains)]
    fit = Mclust(np.asarray(z), G=grid, model_names=("EEE",),
                 control=em_control(itmax=200))
    labels = np.asarray(fit.classification).astype(np.int64)
    if labels.shape[0] != z.shape[0]:
        raise ToolError(
            "invalid_clustering_method",
            f"mclust returned {labels.shape[0]} labels for {z.shape[0]} spots",
            fix="this is an engine contract mismatch, not an input problem",
        )
    if fit.G is None:
        raise ToolError(
            "invalid_clustering_method",
            "mclust fitted no component count on this embedding",
            fix="pass n_domains explicitly to fit one count, or check the "
                "embedding is finite and non-degenerate",
        )
    summary = {
        "method": DEFAULT_ENGINE,
        "implementation": "mclust_py",
        "n_domains_requested": None if swept else int(n_domains),
        "n_domains": int(fit.G),
        "converged": getattr(fit, "converged", None),
        "iterations": getattr(fit, "iterations", None),
    }
    if swept:
        bic = {str(int(g)): float(v)
               for g, v in zip(fit.BIC.index, fit.BIC.iloc[:, 0])}
        ranked = sorted(bic.items(), key=lambda kv: kv[1], reverse=True)
        margin = ranked[0][1] - ranked[1][1] if len(ranked) > 1 else float("inf")
        posteriors = np.asarray(fit.z, np.float64)
        ambiguous = float((posteriors.max(axis=1) < AMBIGUOUS_BELOW).mean())
        chosen = int(fit.G)
        why = None
        if chosen in SWEEP:
            why = (f"BIC prefers G={chosen}, the edge of the pre-declared "
                   f"sweep {SWEEP[0]}..{SWEEP[1]}, so the range may be "
                   f"truncating the answer")
        elif margin < MIN_BIC_MARGIN:
            why = (f"the best two counts differ by {margin:.1f} BIC units, "
                   f"below the declared {MIN_BIC_MARGIN:g}")
        summary.update({
            "n_domains_rule": (f"mclust EEE BIC over G in "
                               f"{SWEEP[0]}..{SWEEP[1]} (pre-declared)"),
            "bic": bic,
            "bic_margin": None if margin == float("inf") else round(margin, 3),
            "ambiguous_frac": round(ambiguous, 4),
            "resolved": why is None,
        })
        if why is not None:
            summary["why_unresolved"] = why
    return labels - 1, summary


# The engines this package implements, and the only place a name and its
# implementation are written down: ``ENGINES`` is the tuple of these keys, so a
# name cannot exist without a function or a function without a name.
_ENGINES = {"mclust_eee": mclust_labels}
ENGINES = tuple(_ENGINES)
DEFAULT_ENGINE = ENGINES[0]


def resolve(engine=DEFAULT_ENGINE, *, name=None):
    """``(engine, recorded_name)`` for a name in :data:`ENGINES` or a named callable.

    A bare callable is a test hook, not a public choice: it must carry
    ``name`` so the record can say which engine produced the labels. The name
    is required rather than read off ``__name__`` because a lambda's is
    ``<lambda>``, which would make every doctest engine the same one.
    """
    if callable(engine):
        if not isinstance(name, str) or not name.strip():
            raise ToolError(
                "invalid_clustering_method",
                "a cluster callable has no name, so the record could not say "
                "which engine produced the domains",
                fix=f"pass cluster_name='...' naming the engine, or "
                    f"cluster={DEFAULT_ENGINE!r} for the built-in engine",
            )
        return engine, name.strip()
    if name is not None:
        raise ToolError(
            "invalid_clustering_method",
            f"cluster={engine!r} already names an engine, but "
            f"cluster_name={name!r} was also given",
            fix="pass cluster_name only with a cluster callable",
        )
    if not isinstance(engine, str) or engine not in ENGINES:
        raise ToolError(
            "invalid_clustering_method",
            f"unknown clustering engine {engine!r}; available: "
            f"{', '.join(ENGINES)}",
            fix=f"pass cluster={DEFAULT_ENGINE!r}, or a callable together "
                "with cluster_name",
        )
    return engine, engine


def cluster(z, n_domains=None, engine=DEFAULT_ENGINE, *, name=None):
    """``(labels, summary)`` from a named engine or a named callable.

    ``n_domains=None`` is the default and asks the built-in engine to choose;
    a callable has no model selection to offer, so it is refused rather than
    given a count the caller never picked.
    """
    if not np.isfinite(z).all():
        raise ToolError(
            "nonfinite_embedding",
            "the embedding contains NaN or inf",
            fix="training diverged; re-run with fewer epochs or another seed",
            retry_with={"n_epochs": 100},
        )
    n = z.shape[0]
    engine, recorded = resolve(engine, name=name)
    if callable(engine):
        if n_domains is None:
            raise ToolError(
                "invalid_clustering_method",
                f"cluster_name={name!r} supplies its own partition, so it "
                "needs an explicit n_domains: only the built-in engine can "
                "choose the count",
                fix=f"pass n_domains=<int> with the callable, or "
                    f"cluster={DEFAULT_ENGINE!r} to let its BIC sweep choose",
            )
        labels = engine(z, int(n_domains))
        labels = np.asarray(labels)
        if labels.ndim != 1 or labels.shape[0] != n:
            raise ToolError(
                "invalid_clustering_method",
                f"the cluster callable returned shape {labels.shape} for {n} spots",
                fix="return one integer label per spot (a 1-D array of length n)",
            )
        return labels.astype(np.int64), {
            "method": recorded, "n_domains_requested": int(n_domains),
            "n_domains": int(np.unique(labels).size)}
    labels, summary = _ENGINES[engine](z, n_domains)
    summary["method"] = recorded
    return labels, summary
