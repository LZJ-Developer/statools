"""STAVAG as a public entry point: LightGBM gain importance per spatial axis.

The authors' pipeline is three host-side stages, all in ``STAVAG.py``:

1. **DVG detection** (``DVG_detection``, ``STAVAG.py:105``): fit one boosted
   regressor per coordinate axis (LightGBM, 1000 trees, ``importance_type=
   'gain'``) and read ``feature_importances_`` for every gene. The number is
   the summed split gain that gene's features contributed, so it says "this
   gene's expression helped predict this axis", never which end is high.
2. **The baseline / null**: with ``num_perm=1`` one row-shuffled refit gives a
   single random baseline and the cut is the ``100*(1-threshold)`` percentile
   of that baseline's importance vector (``keep_variant_genes``); with
   ``num_perm>=100`` the null is refit ``num_perm`` times and a per-gene
   ``pval = (1 + #{null >= observed}) / (num_perm + 1)`` is compared to the
   threshold. ``TVG_detection`` (``STAVAG.py:277``) repeats the fit for one
   one-dimensional temporal axis.
3. **Gene modules** (``gene_modules``, ``STAVAG.py:437``): Pearson correlation
   between the reported genes, then complete linkage on the correlation
   distance. The linkage is returned; the tutorial cuts it with
   ``fcluster(maxclust, 6)``.

This module is the host side ``tools/run_l2_stavag.py`` did by hand for one
fixed case: read counts + coordinates, normalise and log-transform, cap the
gene universe by variance, run both detection passes, cut the linkage. The
statistic itself is ``kernels/stavag.py``; ``tests/check_stavag.py`` holds it
against upstream's own ``DVG_detection`` / ``TVG_detection`` / ``gene_modules``
in-process at a pinned seed. There is no WGSL kernel and no device: the whole
cost is LightGBM's C++ fits on the host.

Measured facts (``docs/acceptance.md``, ``tools/run_l2_stavag.py``)
------------------------------------------------------------------
On tutorial Case I (cSCC, 666 spots x 17,138 genes, 17.6 s) the driver reports
78 DVGs on x and 67 on y from a 2,000-gene variance cap; the modules pass
takes their union (134 distinct genes), and a complete-linkage cut at
``max_clust=6`` gives module
sizes [5, 11, 17, 23, 32, 46]; the export columns are ``Feature, Importance``.
The tutorial prints no number -- it shows a dendrogram and six modules -- so
this is the pipeline's shape on its own input, not a reproduced value. The
statistic is compared against upstream's code at 1e-12 (measured difference
0.0) by ``tests/check_stavag.py``.

What the tutorial does not print, and this entry does not claim
--------------------------------------------------------------
No p-value is claimed on the default branch. ``num_perm=1`` is one shuffled
refit and a percentile cut, upstream's single random baseline; a p-value
requires ``num_perm>=100``. The gain importances are unnormalised and not
comparable across axes, runs or datasets; only the order inside one table
means anything. The module count 6 is the tutorial's cut, not a discovered
number: the linkage is what the data give, and the cut is a choice. No ARI, no
recovery of the tutorial's module sizes, and no claim that a reported gene is
biologically variable rather than merely predictive of a coordinate.

Deviations from the authors' configuration, all recorded
-------------------------------------------------------
* upstream passes no ``random_state`` to the booster, so each fit takes
  LightGBM's C++ default seed; this port pins ``random_state=seed`` on every
  fit and ``np.random.RandomState(seed)`` for the row shuffles, so a run is
  reproducible (at ``seed=0`` the shuffle sequence is upstream's exactly, the
  boosters are upstream's under an explicit seed);
* the input is library-size normalised to 1e4 and ``log1p``'d on the host with
  ``prep.normalise``, the driver's ``normalize_total(1e4) -> log1p`` recipe;
* ``n_hvg`` is a variance cap on that normalised matrix, the driver's
  transparent stand-in for scanpy's HVG subsetting; a gene outside it can never
  appear in any table;
* ``gene_modules`` clusters every gene upstream is handed, with no cap; this
  entry caps the list at ``n_module_genes`` (the driver's 1000 does not bind on
  the tutorial's 134 reported genes) and cuts the returned linkage at
  ``n_modules``, which upstream leaves to its caller.

Two input forms, one result, as in every other entry point: an AnnData-like
object (``obs``/``obsm``/``layers``, duck-typed) is written in place; a dict of
arrays returns a :class:`StavagResult`. This tool does not cluster spots, so
there is no ``n_domains`` and no ARI; it clusters *genes* into modules, and the
module count is ``n_modules``.
"""
from __future__ import annotations

import inspect
import time
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Annotated, Any

import numpy as np

from statools import _runrecord as _record
from statools import _state
from statools import prep as _prep
from statools._registry import tool
from statools._schema import Param
from statools.errors import ToolError

# The driver's recipe: library-size normalise to 1e4, then log1p.
TARGET_SUM = 1e4

# The card's accepted threshold window, and therefore this entry's; the kernel
# keeps (0, 1] for kernel-level checks that need the whole p-value vector.
THRESHOLD_MIN, THRESHOLD_MAX = 0.001, 0.5

# The commit the vendored source is pinned to (upstream/MANIFEST.json).
UPSTREAM_COMMIT = "60dec860287576cfbc2c2b7bf0d7e9c08bbfdb1e"


@dataclass
class StavagResult:
    """What the array form returns: the tables, the modules, the record.

    ``dvgs`` maps each spatial axis (``x``, ``y``, and ``z``/``a`` if the
    coordinates have them) to a :class:`kernels.stavag.GeneTable`. ``tvgs`` is
    the temporal table, present only when ``temporal_key`` names an ``obs``
    column. ``modules`` is the linkage and correlation matrix over the
    reported genes, ``module_labels`` the complete-linkage cut at
    ``n_modules`` (one 0-based id per gene in ``modules.gene`` order), and
    ``module_sizes`` the sorted cluster sizes. Every table's ``feature`` holds
    gene labels; ``importance`` is the model's gain, which only its order
    within that table makes meaningful.
    """

    dvgs: dict
    tvgs: Any
    modules: Any
    module_labels: np.ndarray | None
    module_sizes: list | None
    summary: dict
    provenance: dict


def _package_version() -> str:
    try:
        return version("statools")
    except PackageNotFoundError:  # a checkout that was never installed
        return "0+unknown"


def _rule(name, value) -> str:
    """Whether ``value`` is the signature's default, carried through unchanged."""
    dflt = inspect.signature(stavag).parameters[name].default
    return "tool default (unchanged)" if value == dflt else "caller"


def _threshold_rule(threshold) -> str:
    dflt = inspect.signature(stavag).parameters["threshold"].default
    return ("tools/run_l2_stavag.py's threshold=0.05 (upstream's "
            "DVG_detection default)" if threshold == dflt else "caller")


def _n_hvg_rule(n_hvg) -> str:
    dflt = inspect.signature(stavag).parameters["n_hvg"].default
    return ("tools/run_l2_stavag.py's 2000-gene variance cap (the driver's "
            "stand-in for scanpy HVG subsetting)" if n_hvg == dflt else "caller")


def _num_perm_rule(num_perm) -> str:
    dflt = inspect.signature(stavag).parameters["num_perm"].default
    return ("tools/run_l2_stavag.py's num_perm=1 (one row-shuffled baseline, "
            "no p-value)" if num_perm == dflt else "caller")


def _sps_rule(sps) -> str:
    dflt = inspect.signature(stavag).parameters["sps"].default
    return ("tools/run_l2_stavag.py's sps=False (the threshold branch)"
            if sps == dflt else "caller")


def _modules_rule(modules) -> str:
    dflt = inspect.signature(stavag).parameters["modules"].default
    return ("tools/run_l2_stavag.py's modules=True" if modules == dflt
            else "caller")


def _n_module_genes_rule(n_module_genes) -> str:
    dflt = inspect.signature(stavag).parameters["n_module_genes"].default
    return ("tools/run_l2_stavag.py's 1000-gene cap (upstream clusters every "
            "reported gene)" if n_module_genes == dflt else "caller")


def _n_modules_rule(n_modules) -> str:
    dflt = inspect.signature(stavag).parameters["n_modules"].default
    return ("tools/run_l2_stavag.py's fcluster(maxclust) at 6 (the tutorial's "
            "module count)" if n_modules == dflt else "caller")


def _seed_rule(seed) -> str:
    dflt = inspect.signature(stavag).parameters["seed"].default
    return ("tools/run_l2_stavag.py's seed 0" if seed == dflt else "caller")


def _temporal_rule(temporal_key) -> str:
    dflt = inspect.signature(stavag).parameters["temporal_key"].default
    return ("the tutorial Case I has no temporal axis"
            if temporal_key == dflt else "caller")


def _params_record(spatial_key, n_hvg, selected, genes_in, threshold, n_dvgs,
                   num_perm, sps, temporal_key, modules, n_module_genes,
                   module_genes, n_modules, module_sizes, seed) -> dict:
    """The params half of the record, each value next to the rule behind it.

    The evidence carried next to each cut is this run's measurement, not the
    row's number: ``n_dvgs`` is what this threshold reported, ``selected`` is
    how many genes this matrix kept, and ``sizes`` is what this linkage cut
    to. The booster is recorded whole because its gain is the statistic.
    """
    from statools.kernels.stavag import LGBM_PARAMS

    return {
        "spatial_key": _record.param(spatial_key,
                                     _rule("spatial_key", spatial_key)),
        "n_hvg": _record.param(
            int(n_hvg), _n_hvg_rule(n_hvg),
            {"selected": int(selected), "genes_in": int(genes_in)}),
        "threshold": _record.param(
            float(threshold), _threshold_rule(threshold),
            {"n_dvgs": {str(a): int(c) for a, c in n_dvgs.items()}}),
        "num_perm": _record.param(
            int(num_perm), _num_perm_rule(num_perm),
            {"booster_refits": int(num_perm),
             "baseline": ("one row-shuffled refit (no p-value)"
                          if int(num_perm) == 1
                          else "empirical null of row-shuffled refits")}),
        "sps": _record.param(bool(sps), _sps_rule(sps)),
        "temporal_key": _record.param(temporal_key, _temporal_rule(temporal_key)),
        "modules": _record.param(
            bool(modules), _modules_rule(modules),
            {"module_genes": int(module_genes or 0),
             "n_modules": None if module_sizes is None else len(module_sizes),
             "sizes": module_sizes}),
        "n_module_genes": _record.param(
            int(n_module_genes), _n_module_genes_rule(n_module_genes),
            {"module_genes": int(module_genes or 0)}),
        "n_modules": _record.param(
            int(n_modules), _n_modules_rule(n_modules),
            {"sizes": module_sizes}),
        "seed": _record.param(int(seed), _seed_rule(seed)),
        "model": _record.param(
            dict(LGBM_PARAMS),
            "upstream DVG_detection/TVG_detection's booster "
            "(STAVAG.py:148-160, 325-337); importance_type='gain'"),
    }


@tool
def stavag(
    data: Annotated[Any, Param(
        description="AnnData-like object with obs/obsm/layers and spot "
                    "coordinates, or a dict with 'x' (n x G counts), 'coords' "
                    "(n x 2), and optionally 'genes' and 'obs'.")],
    *,
    spatial_key: Annotated[str, Param(
        description="obsm key holding the spot coordinates, in the slice's own "
                    "coordinate units. Two to four columns; each is one fitted "
                    "spatial axis (x, y, z, a).")] = "spatial",
    n_hvg: Annotated[int, Param(
        description="Gene universe, capped by variance on the normalised "
                    "matrix before any fit; clamped to the input's gene count. "
                    "A gene outside this set can never appear in any table, so "
                    "it also bounds the module pass.",
        ge=500, le=10000,
        basis={"kind": "claim", "evidence": [
            ("tools/run_l2_stavag.py caps the 17,138-gene Case I matrix at "
             "2,000 genes by variance; its 78/67 DVG counts are 2,000-gene "
             "numbers"),
            ("the card's note: a gene outside the HVG set can never appear in "
             "any table")]})] = 2000,
    threshold: Annotated[float, Param(
        description="The cut. With num_perm=1 it is the quantile of one "
                    "shuffled baseline's importance vector that a gene must "
                    "exceed; with num_perm>=100 it is the per-gene p-value "
                    "ceiling. The card's window is [0.001, 0.5]; upstream's "
                    "default is 0.05.",
        ge=THRESHOLD_MIN, le=THRESHOLD_MAX,
        basis={"kind": "claim", "evidence": [
            ("upstream DVG_detection/TVG_detection default threshold=0.05 "
             "(STAVAG.py:76, 109, 281)"),
            "the card's accepted window is [0.001, 0.5]"]})] = 0.05,
    num_perm: Annotated[int, Param(
        description="1 is upstream's single row-shuffled baseline and a "
                    "percentile cut, not a p-value; 100..1000 refits an "
                    "empirical null and reports a per-gene p-value. Values "
                    "2..99 have no upstream path and are refused.",
        ge=1, le=1000,
        basis={"kind": "claim", "evidence": [
            ("STAVAG.py:211 raises for num_perm < 100 on the empirical "
             "branch; the card accepts 1 or 100..1000"),
            "tools/run_l2_stavag.py runs the single-baseline branch"]})] = 1,
    sps: Annotated[bool, Param(
        description="Only on the num_perm=1 branch: keep every gene, sorted by "
                    "gain, and add STAVAG's right-tail proportion against the "
                    "one shuffled baseline (the tutorial's 'sps'). Ignored when "
                    "num_perm>=100, as upstream ignores it.")] = False,
    temporal_key: Annotated[str | None, Param(
        description="obs column (or dict key) with one numeric value per spot, "
                    "for the temporal axis TVG_detection fits. None keeps the "
                    "tool spatial-only, as the tutorial's Case I is.")] = None,
    modules: Annotated[bool, Param(
        description="Cluster the reported genes by expression correlation with "
                    "complete linkage. False skips the pass and returns no "
                    "modules, rather than returning an empty one.")] = True,
    n_module_genes: Annotated[int, Param(
        description="Cap on how many reported genes enter the module pass, in "
                    "x-then-y-then-T report order, deduplicated. Upstream has "
                    "no cap; the driver's 1000 does not bind on the tutorial's "
                    "reported list.",
        ge=2, le=2000,
        basis={"kind": "claim", "evidence": [
            ("tools/run_l2_stavag.py calls stavag(..., modules=True, "
             "n_module_genes=1000); the tutorial reports 134 distinct genes "
             "across both axes, so the cap does not bind"),
            ("upstream gene_modules clusters every gene it is handed "
             "(STAVAG.py:437)")]})] = 1000,
    n_modules: Annotated[int, Param(
        description="Where the returned complete linkage is cut, as scipy's "
                    "fcluster(maxclust). 6 is the tutorial's cut; it is a "
                    "choice about this dendrogram, not a discovered count. "
                    "Ignored when modules=False; a cut larger than the gene "
                    "count gives one singleton module per gene.",
        ge=2, le=100,
        basis={"kind": "claim", "evidence": [
            ("tools/run_l2_stavag.py: fcluster(modules.linkage, 6, "
             "criterion='maxclust') gives sizes [5, 11, 17, 23, 32, 46]"),
            ("upstream's gene_modules returns the linkage only; the cut is "
             "the caller's")]})] = 6,
    seed: Annotated[int, Param(
        description="Seed for the booster's random_state on every fit and for "
                    "the row shuffles. Upstream pins neither, so a pinned run "
                    "differs from its unpinned one; at seed 0 the shuffles are "
                    "upstream's exactly.",
        basis={"kind": "claim", "evidence": [
            "tools/run_l2_stavag.py passes seed=0",
            ("upstream sets np.random.seed(0) for the shuffles and passes no "
             "random_state to the booster (kernels/stavag.py's module "
             "docstring)")]})] = 0,
) -> Any:
    """Rank genes by how much they help a boosted model predict each spatial axis, then cluster them into modules.

    Use when
        - The user asks which genes vary along a spatial axis, and wants the
          ranking the lab's STAVAG produces rather than a scanpy default.
        - The user wants a second axis as a control: one table per coordinate,
          so a gene that ranks on x and not on y is visible.
        - The user asks for the reported genes grouped into co-expressed
          modules, with the linkage left visible rather than only the cut.
        - The user wants a shuffled-baseline check (``num_perm=1``) or a
          per-gene p-value (``num_perm>=100``) on the same statistic.
    Not for
        - Spatial domains of spots, or per-domain markers: use stagate or
          stamarker; this tool ranks genes and does not partition spots.
        - A p-value from the default ``num_perm=1``: one shuffled refit and a
          percentile cut is a baseline, not a test. Use ``num_perm>=100``.
        - More than four coordinate columns: upstream's ``generate_coord_dict``
          refuses ``n_dim > 4``.
        - A section with fewer than 100 spots, a sparse/raw matrix with NaN or
          negative counts, or a gene outside the ``n_hvg`` cap: those are
          refused with the reason rather than silently dropped.
    Writes
        - ``data.uns['STAVAG_dvgs']``: ``{axis: {'Feature', 'Importance', ...}}``
          -- the card's export columns, plus ``sps`` on the single-baseline
          branch or ``null_mean``/``pval`` on the empirical branch. ``Feature``
          holds gene labels from ``var_names`` when present, original column
          indices otherwise.
        - ``data.uns['STAVAG_tvgs']``: the same table for the temporal axis,
          when ``temporal_key`` is set.
        - ``data.uns['STAVAG_modules']``: ``{'gene', 'linkage', 'corr',
          'labels', 'sizes'}`` -- the genes that entered, the complete-linkage
          matrix, the gene-by-gene correlation, the ``n_modules`` labels and
          the sorted cluster sizes.
        - ``data.uns['STAVAG_summary']``: the same summary the array form
          returns -- the per-axis DVG counts, the module cut and sizes, and
          which quantities are model-inferred.
        - ``data.uns['statools']``: the provenance and the run record.
        The array form returns the same tables in a :class:`StavagResult`.
        ``data.X`` is never written.

    Measured facts, and what is not claimed
        On tutorial Case I (cSCC, 666 spots x 17,138 genes; the driver takes
        17.6 s) the pipeline reports 78 DVGs on x and 67 on y from a 2,000-gene
        variance cap, and a complete-linkage cut at 6 gives module sizes
        [5, 11, 17, 23, 32, 46]; the export columns are ``Feature,
        Importance``. The tutorial prints no number -- a dendrogram and six
        modules -- so there is no published value to compare, and this entry
        does not claim an ARI, a recovery of those module sizes, or a
        biological interpretation of any gene. The statistic is held against
        upstream's own ``DVG_detection`` / ``TVG_detection`` / ``gene_modules``
        in-process at a pinned seed by ``tests/check_stavag.py`` (measured
        difference 0.0 against a 1e-12 bar).

    The defaults are ``tools/run_l2_stavag.py``'s protocol. The measured
    matrix is library-size normalised to 1e4 and ``log1p``'d on the host; the
    authors' notebook does the same with scanpy. ``n_hvg`` is a variance cap
    standing in for scanpy's HVG subsetting, and upstream pins no booster
    seed, while every fit here carries ``random_state=seed``.

    >>> import numpy as np
    >>> gx, gy = np.meshgrid(np.arange(12) * 100.0, np.arange(10) * 100.0)
    >>> coords = np.stack([gx.ravel(), gy.ravel()], axis=1)
    >>> rng = np.random.RandomState(0)
    >>> x = rng.poisson(2.0, size=(120, 300)).astype(np.float32)
    >>> x[:, :10] += (coords[:, 0] / 100.0)[:, None] * 2.0
    >>> x[:, 10:20] += (coords[:, 1] / 100.0)[:, None] * 2.0
    >>> names = [f"g{i}" for i in range(300)]
    >>> res = stavag({"x": x, "coords": coords, "genes": names})
    >>> sorted(res.dvgs)
    ['x', 'y']
    >>> res.summary["n_hvg_used"]
    300
    >>> res.modules is not None and res.module_labels is not None
    True
    >>> res.provenance["tool"], res.provenance["seed"]
    ('stavag', 0)
    """
    t0 = time.perf_counter()

    # Validate the cheap scalars before any LightGBM fit: num_perm is the
    # kernel's own check (2..99 has no upstream path), and the threshold is
    # the card's window, which is narrower than the kernel's (0, 1].
    from statools.kernels.stavag import _check_num_perm
    num_perm = _check_num_perm(num_perm)
    thr = float(threshold)
    if not np.isfinite(thr) or not (THRESHOLD_MIN <= thr <= THRESHOLD_MAX):
        raise ToolError(
            "invalid_data_type",
            f"threshold={threshold!r}; the card's window is "
            f"[{THRESHOLD_MIN}, {THRESHOLD_MAX}] and it must be finite",
            fix="pass threshold=0.05, upstream's and the tutorial's default",
            retry_with={"threshold": 0.05},
        )
    n_hvg_int = int(n_hvg)
    if n_hvg_int < 2:
        raise ToolError(
            "too_few_hvgs", f"n_hvg={n_hvg!r} keeps fewer than two genes",
            fix="raise n_hvg; two genes are the least a table can rank",
            retry_with={"n_hvg": 2},
        )
    if bool(modules):
        if int(n_module_genes) < 2:
            raise ToolError(
                "no_module_genes",
                f"n_module_genes={n_module_genes} cannot form a module",
                fix="use at least 2", retry_with={"n_module_genes": 2})
        if int(n_modules) < 2:
            raise ToolError(
                "no_module_genes",
                f"n_modules={n_modules} leaves one module, which is not a "
                "partition",
                fix="use at least 2", retry_with={"n_modules": 2})

    x, coords, target, gene_names, obs = _read_input(data, spatial_key)
    if temporal_key is not None:
        # The kernel's own validator, called before the DVG fit so a typo in a
        # temporal key costs no booster time.
        from statools.kernels.stavag import _temporal_column
        _temporal_column(obs, temporal_key, int(x.shape[0]))

    names = _gene_labels(gene_names, x.shape[1])
    xs, gene_idx = _prepare(x, n_hvg_int)
    names_sub = names[gene_idx]
    k = int(gene_idx.size)

    from statools.kernels.stavag import stavag as _kernel
    result = _kernel(xs, coords, var_names=names_sub, obs=obs, n_hvg=k,
                     threshold=thr, num_perm=num_perm, sps=bool(sps),
                     temporal_key=temporal_key, modules=bool(modules),
                     n_module_genes=int(n_module_genes), seed=int(seed))

    module_labels = module_sizes = None
    module_genes = 0
    if result.modules is not None:
        module_labels, module_sizes = _cut_linkage(result.modules.linkage,
                                                   int(n_modules))
        module_genes = int(result.modules.gene.size)

    n_dvgs = {str(axis): len(table)
              for axis, table in result.dvgs.items()}
    device = "cpu (LightGBM C++, no wgpu device)"
    summary = {
        "n_obs": int(x.shape[0]),
        "n_genes_in": int(x.shape[1]),
        "n_hvg_used": k,
        "importance": "lightgbm_gain",
        "seed": int(seed),
        "num_perm": int(num_perm),
        "threshold": thr,
        "sps": bool(sps),
        "temporal_key": temporal_key,
        "n_dvgs": n_dvgs,
        "n_tvgs": (None if result.tvgs is None else len(result.tvgs)),
        "modules": (None if module_sizes is None else {
            "cut": int(n_modules),
            "n_genes": module_genes,
            "n_modules": len(module_sizes),
            "sizes": list(module_sizes),
        }),
        "evidence": {
            "input": "measured counts and coordinates; library-size normalised "
                     "to 1e4 and log1p'd on the host, then capped by variance",
            "dvg": "model-inferred (LightGBM gain importance of this run's "
                   "fit); the order inside one table is what is meaningful",
            "tvg": ("model-inferred (LightGBM gain importance on the temporal "
                    "axis)" if result.tvgs is not None else "not run"),
            "modules": ("model-inferred gene set (the reported DVGs/TVGs); the "
                        "linkage is complete linkage on measured expression"
                        if result.modules is not None else "not run"),
            "compared_to": "none: the tutorial prints no number (a dendrogram "
                           "and the module count only), so there is no "
                           "published value to compare",
        },
        "device": device,
    }
    provenance = {
        "tool": "stavag",
        "version": _package_version(),
        "seed": int(seed),
        "params": {
            "spatial_key": spatial_key,
            "n_hvg": k,
            "threshold": thr,
            "num_perm": int(num_perm),
            "sps": bool(sps),
            "temporal_key": temporal_key,
            "modules": bool(modules),
            "n_module_genes": int(n_module_genes),
            "n_modules": int(n_modules),
            "seed": int(seed),
        },
        "device": device,
        "upstream_commit": UPSTREAM_COMMIT,
        "runtime_s": round(time.perf_counter() - t0, 3),
    }
    provenance["record"] = _record.build(
        tool="stavag",
        params=_params_record(
            spatial_key, n_hvg_int, k, int(x.shape[1]), thr, n_dvgs, num_perm,
            sps, temporal_key, modules, n_module_genes, module_genes,
            n_modules, module_sizes, seed),
        inputs={"x": _record.digest(x), "coords": _record.digest(coords)},
        outputs=_record_outputs(result, module_labels),
        device=device,
        model_inferred=_model_inferred(result),
        determinism={
            "class": "seed_sensitive",
            "note": "every fit carries random_state=seed and the row shuffles "
                    "draw from one RandomState(seed); tests/check_stavag.py "
                    "measures this port bit-identical to upstream's own "
                    "functions on its fixture (0.0 against a 1e-12 bar), and "
                    "upstream pins no booster seed, so a pinned run differs "
                    "from upstream's unpinned one. No run-to-run envelope on "
                    "the tutorial has been measured for this tool",
        },
        upstream_commit=UPSTREAM_COMMIT,
    )

    if target is None:  # the array form
        return StavagResult(
            dvgs=result.dvgs, tvgs=result.tvgs, modules=result.modules,
            module_labels=module_labels, module_sizes=module_sizes,
            summary=summary, provenance=provenance)
    _write(target, result, module_labels, module_sizes, summary, provenance)
    return target


# ---------------------------------------------------------------- input
def _read_input(data, spatial_key):
    """``(x, coords, object_or_None, gene_names, obs)`` for either input form.

    Duck typing rather than an anndata import, as in stagate: the contract is
    the three attributes, and the array path must not depend on the file layer.
    ``obs`` is returned because the temporal axis is read from it; for the dict
    form a top-level key serves as the obs column, so ``{'time': t}`` works the
    same as ``{'obs': {'time': t}}``. There is no ``n_vars``: this tool writes
    no input-width matrix, so the original width is only needed for the
    gene-name labels.
    """
    if all(hasattr(data, a) for a in ("obs", "obsm", "layers")):
        if spatial_key not in data.obsm:
            available = sorted(k for k in data.obsm
                               if np.asarray(data.obsm[k]).ndim == 2)
            raise ToolError(
                "missing_spatial",
                f"obsm has no {spatial_key!r} entry; found {available or 'none'}",
                fix="store the spot coordinates in obsm['spatial'], or pass "
                    "spatial_key with the key that holds them",
                retry_with={"spatial_key": available[0]} if available else None,
            )
        coords = np.asarray(data.obsm[spatial_key])
        x = _prep.dense(data.X)
        var_names = getattr(data, "var_names", None)
        gene_names = None if var_names is None else np.asarray(var_names, str)
        obs = data.obs
        target = data
    else:
        if not isinstance(data, dict):
            raise ToolError(
                "invalid_data_type",
                f"expected an AnnData-like object or a dict, got "
                f"{type(data).__name__}",
                fix="pass {'x': counts, 'coords': coordinates}, or an object "
                    "with obs/obsm/layers",
            )
        x = data.get("x")
        coords = data.get("coords", data.get(spatial_key))
        if x is None:
            raise ToolError(
                "invalid_data_type",
                "the array form needs data['x'] (n x G counts)",
                fix="pass the expression matrix under 'x'",
            )
        if coords is None:
            raise ToolError(
                "missing_spatial",
                "the array form needs data['coords'] (n x 2 coordinates)",
                fix="pass the spot coordinates under 'coords'",
            )
        x = _prep.dense(x)
        coords = np.asarray(coords)
        names = data.get("genes")
        gene_names = None if names is None else np.asarray(names, str)
        obs = data.get("obs", data)
        target = None

    x = np.asarray(x, np.float32)
    coords = np.asarray(coords, np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ToolError(
            "too_few_spots", f"expression matrix has shape {x.shape}",
            fix="pass an (n_spots, n_genes) matrix with at least 100 spots",
        )
    if coords.ndim != 2 or coords.shape[0] != x.shape[0] or coords.shape[1] < 2:
        raise ToolError(
            "missing_spatial",
            f"coordinates have shape {coords.shape} for {x.shape[0]} spots; "
            "expected (n_spots, 2)",
            fix="pass one x/y row per spot",
        )
    if coords.shape[1] > 4:
        raise ToolError(
            "invalid_data_type",
            f"coordinates have {coords.shape[1]} columns; upstream's "
            "generate_coord_dict refuses more than four axes",
            fix="pass at most four coordinate columns (x, y, z, a)",
        )
    if not np.isfinite(coords).all():
        raise ToolError(
            "missing_spatial", "coordinates contain NaN or inf",
            fix="drop or impute the missing coordinates before calling",
        )
    if x.shape[0] < 100:
        raise ToolError(
            "too_few_spots",
            f"{x.shape[0]} spots; the tool's precondition is 100",
            fix="pass a section with at least 100 spots (a pilot budget is a "
                "lower n_hvg, not fewer spots)",
        )
    if x.shape[1] < 2:
        raise ToolError(
            "too_few_hvgs", f"the expression matrix has {x.shape[1]} gene(s)",
            fix="pass a matrix with at least two genes",
        )
    if not np.isfinite(x).all():
        raise ToolError(
            "invalid_data_type", "the expression matrix contains NaN or inf",
            fix="drop or impute non-finite counts before calling",
        )
    if x.min() < 0:
        raise ToolError(
            "invalid_data_type", "the expression matrix has negative values",
            fix="pass non-negative counts or log-normalised values",
        )
    if gene_names is not None and gene_names.size != x.shape[1]:
        raise ToolError(
            "invalid_data_type",
            f"gene names has {gene_names.size} entries for {x.shape[1]} columns",
            fix="pass one gene name per column, or leave the names out",
        )
    return x, coords, target, gene_names, obs


def _gene_labels(gene_names, n_genes):
    """One label per input column; unnamed genes keep their original index."""
    if gene_names is None:
        return np.array([f"gene_{i}" for i in range(n_genes)], str)
    return np.asarray(gene_names, str)


# ---------------------------------------------------------------- prep
def _prepare(x, n_hvg):
    """``(matrix, gene_index)``: the normalised, variance-capped input.

    The driver's order: normalise the full matrix first, then rank variance on
    that matrix and slice the columns. Ranking on the raw matrix and
    normalising the subset is a different gene set (``stagate._prepare``
    documents the same distinction). The ranking is the kernel's own
    ``select_hvg``, so the entry and ``kernels.stavag`` cannot disagree about
    which genes the tables cover.
    """
    from statools.kernels.stavag import select_hvg

    normalised = _prep.normalise(np.asarray(x, np.float32), TARGET_SUM)
    idx = select_hvg(normalised, int(n_hvg))
    if idx.size < 2:
        raise ToolError(
            "too_few_hvgs", f"only {idx.size} gene(s) were selected",
            fix="raise n_hvg or pass a matrix with more genes",
            retry_with={"n_hvg": 2},
        )
    return np.ascontiguousarray(normalised[:, idx]), idx


# ---------------------------------------------------------------- modules
def _cut_linkage(linkage, n_modules):
    """``(labels, sizes)``: scipy's ``fcluster(maxclust)``, numpy only.

    The linkage is a monotonic complete-linkage tree, so cutting it into ``t``
    clusters is taking its first ``m - t`` merges: each row merges its two
    children into the new node ``m + row``. Ties are scipy's (the first merge
    at that height wins), and the labels are renumbered 0..k-1 by first gene.
    ``t`` is clamped to ``[1, m]``; a cut larger than the gene count gives one
    singleton module per gene, as scipy does.
    """
    z = np.asarray(linkage, np.float64)
    if z.ndim != 2 or z.shape[1] < 2:
        raise ToolError(
            "gene_modules_failed",
            f"the linkage matrix has shape {z.shape}; expected (m-1, 4)",
            fix="re-run with modules=True; the kernel returns its own linkage",
        )
    m = int(z.shape[0]) + 1
    if m < 2:
        return np.zeros(max(m, 0), np.int64), [1] * max(m, 0)
    t = int(min(max(int(n_modules), 1), m))
    parent = list(range(2 * m - 1))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for step in range(m - t):
        new = m + step
        parent[find(int(z[step, 0]))] = new
        parent[find(int(z[step, 1]))] = new
    roots = [find(i) for i in range(m)]
    seen: dict[int, int] = {}
    labels = np.empty(m, np.int64)
    for i, root in enumerate(roots):
        if root not in seen:
            seen[root] = len(seen)
        labels[i] = seen[root]
    sizes = sorted(int(v) for v in np.bincount(labels))
    return labels, sizes


# ---------------------------------------------------------------- record
def _record_outputs(result, module_labels) -> dict:
    """Digests of everything the tables and the module pass produced."""
    out = {}
    for axis, table in result.dvgs.items():
        _table_digests(out, str(axis), table)
    if result.tvgs is not None:
        _table_digests(out, "T", result.tvgs)
    if result.modules is not None:
        out["module_linkage"] = _record.digest(result.modules.linkage)
        out["module_corr"] = _record.digest(result.modules.corr)
        out["module_labels"] = _record.digest(np.asarray(module_labels, np.int64))
    return out


def _table_digests(out, prefix, table):
    """One entry per column: the gene set and its numbers are both outputs."""
    for name, values in table.columns().items():
        out[f"{prefix}_{str(name).lower()}"] = _record.digest(np.asarray(values))


def _model_inferred(result):
    """Every quantity the booster or the model-fed module pass produced."""
    inferred = ["dvgs"]
    if result.tvgs is not None:
        inferred.append("tvgs")
    if result.modules is not None:
        inferred.append("modules")
    return inferred


# ---------------------------------------------------------------- write
def _table_dict(table) -> dict:
    """A kernel ``GeneTable`` as plain arrays under the card's column names."""
    return {str(name): np.asarray(values) for name, values in table.columns().items()}


def _write(adata, result, module_labels, module_sizes, summary, provenance):
    """Write the gene tables and modules into ``uns``; ``X`` is untouched."""
    adata.uns["STAVAG_dvgs"] = {str(axis): _table_dict(table)
                                for axis, table in result.dvgs.items()}
    if result.tvgs is not None:
        adata.uns["STAVAG_tvgs"] = _table_dict(result.tvgs)
    if result.modules is not None:
        adata.uns["STAVAG_modules"] = {
            "gene": np.asarray(result.modules.gene, str),
            "linkage": np.asarray(result.modules.linkage, np.float64),
            "corr": np.asarray(result.modules.corr, np.float64),
            "labels": np.asarray(module_labels, np.int64),
            "sizes": list(module_sizes),
        }
    adata.uns["STAVAG_summary"] = summary
    kept = ["STAVAG_dvgs", "STAVAG_summary"]
    if result.tvgs is not None:
        kept.append("STAVAG_tvgs")
    if result.modules is not None:
        kept.append("STAVAG_modules")
    _state.publish(adata, "stavag", provenance, uns=kept)
