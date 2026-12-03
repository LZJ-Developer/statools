from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GeneTable:
    """One axis's reported genes, in report order.

    ``importance`` is LightGBM's gain importance for that axis: the summed
    split gain this gene's features contributed to the boosted model. It is
    non-negative, unnormalised, and not comparable across axes, runs or
    datasets -- only its order within one table is meaningful.
    ``sps`` is present only for the ``num_perm=1`` / ``sps=True`` branch and is
    the right-tail proportion of the single random baseline, as upstream's
    ``calculate_sps`` defines it. ``null_mean`` and ``pval`` are present only
    for the empirical-null branch (``num_perm >= 100``).
    """

    axis: str
    feature: np.ndarray
    importance: np.ndarray
    null_mean: np.ndarray | None = None
    pval: np.ndarray | None = None
    sps: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.feature.size)

    def columns(self) -> dict[str, np.ndarray]:
        """The card's column names, for a CSV writer or a DataFrame."""
        out = {"Feature": self.feature, "Importance": self.importance}
        if self.null_mean is not None:
            out["null_mean"] = self.null_mean
        if self.pval is not None:
            out["pval"] = self.pval
        if self.sps is not None:
            out["sps"] = self.sps
        return out


@dataclass(frozen=True)
class Modules:
    """What ``gene_modules`` returns: the two matrices the card writes.

    ``linkage`` is scipy's ``(m-1, 4)`` convention -- ``[left, right, distance,
    count]``, with cluster ids ``m, m+1, ...`` for merged rows -- but computed
    here by complete linkage on the correlation distance, so no scipy is
    needed. ``corr`` is the gene-by-gene Pearson correlation matrix.
    """

    gene: np.ndarray
    linkage: np.ndarray
    corr: np.ndarray


@dataclass(frozen=True)
class StavagResult:
    """The driver's outputs: one table per axis, the temporal table, modules."""

    dvgs: dict[str, GeneTable]
    tvgs: GeneTable | None
    modules: Modules | None
    summary: dict
