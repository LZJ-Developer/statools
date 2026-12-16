"""``statools.stalocator``: map single cells onto a section's coordinates.

The second public entry point, and the first with a *pair* of inputs: a
single-cell reference and a spatial section. It exists because the port had
the two kernel halves (``JointStep``, ``SiteStep``) but no host layer, so the
product still ran the upstream torch source -- the assembly is what this file
adds.

Upstream is ``Model.train`` (model.py:194-276) plus ``Model.preprocess``
(model.py:95-145), and the order below is theirs::

    preprocess   HVG per object (seurat_v3, ranks from raw counts) -> intersect
                 -> normalise/log1p/scale each block -> concat -> PCA
    integration  5,000 Adam steps on E_A, E_B, G_A, G_B and two discriminators
    localization 5,000 Adam steps on E_s, D_s against z_B and the coordinates
    readout      map_A = E_s(E_A(x_A)) * sf_coord, the keep filter, and (when
                 a landmark is named) each group's distance to it

The split at ``cut_steps`` is upstream's: ``train_epoch=10000`` with
``cut_steps=0.5`` is 5,000 steps of each, not 10,000 of either.

Two weights that are easy to swap, and are not interchangeable:
``lambdalat=10``/``lambdarec=0.1`` are the *localization* phase's. The
integration phase's reconstruction weight is ``lambdaAE=10`` and the tutorial
does not override it. Feeding ``lambdarec`` for ``lambdaAE`` is a 100x error
that reads as a collapsed discriminator (see the survey's item 12).

Like ``stagate``, the input is duck-typed (``obs``/``obsm``) or a dict of
arrays, and no dependency is added beyond what the preprocessing needs: the
model is wgpu, the normalisation is numpy, and only the seurat_v3 gene ranking
and the arpack PCA reach outside the package.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Annotated, Any

import numpy as np

from statools import _graph, _methods, _state
from statools import _runrecord as _record
from statools import prep as _prep
from statools._device import device_name
from statools._registry import tool
from statools._schema import Param
from statools._version import __version__
from statools.errors import ToolError

# The vendored source this reproduces (algorithms/MANIFEST.json): tagaligned at
# this commit, with install/patches/stalocator.patch applied.
UPSTREAM_COMMIT = "cf437b1673dfa1578bc83b5324045c612047f765"

# model.py's class defaults, kept here as constants the way stagate keeps its
# optimiser: they are the model, not a knob. Only the tutorial's two overrides
# differ from those defaults, and they are marked.
N_PCS = 30
N_LATENT = 20
HIDDEN = 512
LR = 1e-3
K = 500                       # sliced-Wasserstein projections
LAMGAN = 1.0
LAMCOS = 2.0                  # tutorial: 2 (class default 20)
LAMAE = 10.0
LAMLA = 10.0
LAMSWD = 5.0                  # tutorial: 5 (class default 5)
LAMDALAT = 10.0               # localization phase only
LAMDAREC = 0.1                # localization phase only
W_SWD = 0.1                   # hardcoded 0.1 inside loss_lat
W_L1 = 0.1                    # hardcoded 0.1 inside loss_rec
WARMUP = 5                    # model.py:213 -- j <= 5 has no +-5 margin
TARGET_SUM = 1e4
SCALE_MAX = 10.0
MIN_SHARED_GENES = 100        # model.py:120's own floor


@dataclass
class StalocatorResult:
    """What the array form returns: ``map_A`` is the answer, the rest is check.

    ``map_A`` is one predicted coordinate per reference cell, in the section's
    own units *after* ``sf_coord`` is undone; ``mapped`` flags the cells whose
    prediction landed within ``rad_cutoff`` of a real spot. ``map_B`` is the
    section mapped onto itself -- a self-consistency number, not a tutorial
    readout.
    """

    map_A: np.ndarray
    map_B: np.ndarray
    mapped: np.ndarray
    groups: dict
    summary: dict
    provenance: dict


WRITES = {
    "obsm": {"STALocator": "the predicted position: map_A on the reference, "
                           "map_B on the section mapped onto itself"},
    "obs": {"x_map": "the predicted x coordinate per reference cell",
            "y_map": "the predicted y coordinate per reference cell",
            "mapped": "whether that position is within rad_cutoff of a spot"},
}
# The reference receives all three obs columns; the section receives only the
# obsm mapping, so the obs keys are conditional on which object is published.
OPTIONAL_WRITES = {
    "obs": {"x_map": "written on the reference only",
            "y_map": "written on the reference only",
            "mapped": "written on the reference only"},
}

Result = StalocatorResult   # the name the API checks import
RESULT = StalocatorResult

METHOD = _methods.MethodSpec(
    verb="align",
    method="stalocator",
    link_inputs={},
    result_roles={
        "mapping": ("obsm", "STALocator", False),
        "x_map": ("obs", "x_map", True),
        "y_map": ("obs", "y_map", True),
        "mapped": ("obs", "mapped", True),
    },
)
_methods.register(METHOD, WRITES, OPTIONAL_WRITES, module=__name__)


@tool
def stalocator(
    ref: Annotated[Any, Param(
        description="Single-cell reference: an AnnData-like object with raw "
                    "counts in X, or a dict with 'x' (n x G counts) and "
                    "optionally 'groups' (one label per cell).")],
    section: Annotated[Any, Param(
        description="Spatial section: an AnnData-like object with raw counts "
                    "in X and coordinates under obsm, or a dict with 'x', "
                    "'coords' (n x 2) and optionally 'landmark' (bool mask).")],
    *,
    spatial_key: Annotated[str, Param(
        description="obsm key holding the section's coordinates, in the "
                    "section's own units.")] = "spatial",
    group_key: Annotated[str | None, Param(
        description="ref.obs column with a cell-type label per cell. With a "
                    "landmark it produces the per-group distance readout; "
                    "without one it is only recorded.")] = None,
    landmark_key: Annotated[str | None, Param(
        description="section.obs column naming a landmark class (a white-"
                    "matter layer, a niche). With landmark_value it turns on "
                    "the distance readout.")] = None,
    landmark_value: Annotated[str | None, Param(
        description="The value of landmark_key whose spots are the "
                    "landmarks.")] = None,
    n_genes: Annotated[int, Param(
        description="HVGs requested per object before the intersection; the "
                    "model sees only the shared ones. Clamped to gene count.",
        ge=500, le=20000)] = 4000,
    n_pcs: Annotated[int, Param(
        description="PCA components of the concatenated blocks; this is the "
                    "model's input width.", ge=2, le=100)] = N_PCS,
    latent_dim: Annotated[int, Param(
        description="Latent width both encoders project into (upstream: "
                    "`n_latent`).",
        ge=2, le=64)] = N_LATENT,
    n_epochs: Annotated[int, Param(
        description="Upstream's train_epoch; cut_steps splits it between the "
                    "two phases, so the step count is this many in total.",
        ge=100, le=100000)] = 10000,
    cut_steps: Annotated[float, Param(
        description="Fraction of n_epochs spent on the integration phase; the "
                    "rest is the localization phase. The tutorial's 0.5 is "
                    "half and half.")] = 0.5,
    batch_size: Annotated[int, Param(
        description="Rows per step, sampled with replacement from each side.",
        ge=16, le=4096)] = 200,
    sf_coord: Annotated[float | None, Param(
        description="Divisor that puts the coordinates on a ~[-1, 1] scale for "
                    "the localization loss. None derives it from the section's "
                    "extent (half the longer span).",
        ge=1.0)] = None,
    rad_cutoff: Annotated[float | None, Param(
        description="A predicted position counts as mapped when it is within "
                    "this distance of a real spot, in coordinate units. None "
                    "uses the section's measured median nearest-neighbour "
                    "spacing.",
        ge=0.0)] = None,
    seed: Annotated[int, Param(
        description="Seeds the weight draw, the batch sampler and the "
                    "sliced-Wasserstein projections.")] = 123,
) -> Any:
    """Map single cells from a reference onto a spatial section's coordinates.

    Use when
        - The user has a dissociated scRNA-seq reference and a spatial section
          from the same tissue and asks where each reference cell would sit.
        - The user asks whether a cell type is closer to one anatomical
          landmark than another (white matter, a niche, a lesion): name the
          landmark and the readout is each group's distance to it.
        - The user wants the section laid onto its own coordinates as a
          self-consistency check before trusting the reference mapping.

    Not for
        - Label transfer or data enhancement (upstream's ``resolution="high"``):
          that path forces ``cut_steps=1`` and scores an optimal-transport plan
          against the section instead of localizing, which this entry point
          does not build. Its ``ot`` plan is not computed here at all.
        - Aligning two spatial sections to each other: use staligner (no
          single-cell side).
        - Domains on one section: use stagate or stacame.
        - Two sections of different tissues: the reference and the section must
          share genes and a coordinate meaning (``coordinate_frame_mismatch``
          is raised when the coordinate extent is not finite).
        - Fewer than 100 shared HVGs: the preprocessing refuses, as upstream
          does.

    Writes
        - ``ref.obs['x_map']``, ``ref.obs['y_map']``: the predicted position
          per reference cell, in the section's units.
        - ``ref.obs['mapped']``: whether that position is within
          ``rad_cutoff`` of a real spot.
        - ``ref.obsm['STALocator']``: the predicted position per reference
          cell (``map_A``).
        - ``section.obsm['STALocator']``: the section mapped onto itself
          (``map_B``).
        The array form returns the same arrays in a :class:`Result`; each
        object's provenance and run record are published in its own
        ``uns['statools']``.

    >>> import numpy as np
    >>> rng = np.random.RandomState(0)
    >>> coords = rng.uniform(0.0, 1000.0, size=(150, 2))
    >>> sec = rng.poisson(3.0, size=(150, 500)).astype(np.float32)
    >>> ref = rng.poisson(3.0, size=(120, 500)).astype(np.float32)
    >>> ref[:, :20] += 2.0
    >>> out = stalocator({"x": ref, "groups": np.repeat(["a", "b"], 60)},
    ...                  {"x": sec, "coords": coords},
    ...                  n_genes=500, n_pcs=8, latent_dim=8, n_epochs=100)
    >>> out.map_A.shape, out.mapped.shape
    ((120, 2), (120,))
    >>> bool(np.isfinite(out.map_A).all())
    True
    >>> out.provenance["tool"], out.provenance["seed"]
    ('stalocator', 123)
    """
    t0 = time.perf_counter()

    ref_x, ref_groups, sec_x, coords, landmark, ref_obj, sec_obj, names = \
        _read_pair(ref, section, spatial_key, group_key, landmark_key,
                   landmark_value)

    emb_a, emb_b, genes = _prepare(ref_x, sec_x, names, int(n_genes),
                                   int(n_pcs))
    sf, rad, p50 = _resolve_geometry(coords, sf_coord, rad_cutoff)

    from statools.kernels.core import Device
    from statools.kernels.stalocator import JointStep, SiteStep

    dev = Device()
    n, L, C = int(batch_size), int(latent_dim), emb_a.shape[1]
    steps = max(1, round(int(n_epochs) * float(cut_steps)))
    rng = np.random.RandomState(int(seed))

    js = JointStep(dev, n, d=C, L=L, seed=int(seed), ot=False, H=HIDDEN, lr=LR,
                   K=K, lamGAN=LAMGAN, lamcos=LAMCOS, lamAE=LAMAE,
                   lamLA=LAMLA, lamSWD=LAMSWD)
    integ = _integration(js, emb_a, emb_b, n, steps, rng)
    ss = SiteStep(dev, n, L=L, n_coord=2, seed=int(seed), lr=LR, K=K,
                  lambdalat=LAMDALAT, lambdarec=LAMDAREC,
                  w_swd=W_SWD, w_l1=W_L1)
    # E_B is frozen and row independent after integration.
    encoded_b = js.encode(emb_b, which="B")
    site = _localization(ss, encoded_b, coords / sf, n, steps, rng)

    map_a = ss.localize(js.encode(emb_a)).astype(np.float64) * sf
    map_b = ss.localize(encoded_b).astype(np.float64) * sf
    mapped = _within(map_a, coords, rad)
    groups = _distance_by_group(map_a, mapped, coords, ref_groups, landmark)

    summary = {
        "n_reference": int(emb_a.shape[0]),
        "n_section": int(emb_b.shape[0]),
        "shared_genes": int(genes.size),
        "mapped": int(mapped.sum()),
        "mapped_fraction": round(float(mapped.mean()), 6),
        "self_map_median": float(np.median(_nearest(map_b, coords))),
        "groups": groups,
        "device": device_name(dev),
    }
    params = {
        "spatial_key": _record.param(
            spatial_key, _record.rule_for(stalocator, "spatial_key",
                                          spatial_key)),
        "group_key": _record.param(
            group_key, _record.rule_for(stalocator, "group_key", group_key)),
        "landmark_key": _record.param(
            landmark_key,
            _record.rule_for(stalocator, "landmark_key", landmark_key)),
        "landmark_value": _record.param(
            landmark_value,
            _record.rule_for(stalocator, "landmark_value", landmark_value)),
        "n_genes": _record.param(
            int(n_genes), _record.rule_for(stalocator, "n_genes", n_genes)),
        "shared_genes": _record.param(int(genes.size), "measured on this call"),
        "n_pcs": _record.param(
            C, _record.rule_for(stalocator, "n_pcs", n_pcs)),
        "latent_dim": _record.param(
            L, _record.rule_for(stalocator, "latent_dim", latent_dim)),
        "n_epochs": _record.param(
            int(n_epochs), _record.rule_for(stalocator, "n_epochs", n_epochs)),
        "cut_steps": _record.param(
            float(cut_steps),
            _record.rule_for(stalocator, "cut_steps", cut_steps)),
        "batch_size": _record.param(
            n, _record.rule_for(stalocator, "batch_size", batch_size)),
        "sf_coord": _record.param(
            float(sf), "caller" if sf_coord is not None else
            "half the section's longer span, measured on this section"),
        "rad_cutoff": _record.param(
            float(rad), "caller" if rad_cutoff is not None else
            "the section's measured median nearest-neighbour spacing"),
        "seed": _record.param(
            int(seed), _record.rule_for(stalocator, "seed", seed)),
    }
    provenance = {
        "tool": "stalocator",
        "version": __version__,
        "seed": int(seed),
        "params": _record.flat(params),
        "model": {"hidden": HIDDEN, "lr": LR, "ot": False,
                  "lamGAN": LAMGAN, "lamcos": LAMCOS, "lamAE": LAMAE,
                  "lamLA": LAMLA, "lamSWD": LAMSWD,
                  "lambdalat": LAMDALAT, "lambdarec": LAMDAREC},
        "geometry": {"sf_coord": float(sf), "rad_cutoff": float(rad),
                     "nn_p50": None if p50 is None else round(float(p50), 6)},
        "losses": {"integration": integ["final"],
                   "localization": site["final"]},
        "steps": {"integration": int(integ["steps"]),
                  "localization": int(site["steps"])},
        "seconds": {"integration": round(integ["seconds"], 2),
                    "localization": round(site["seconds"], 2)},
        "upstream_commit": UPSTREAM_COMMIT,
        "runtime_s": round(time.perf_counter() - t0, 3),
    }
    provenance["record"] = _record.build(
        tool="stalocator",
        params=params,
        inputs={"ref_x": _record.digest(ref_x),
                "sec_x": _record.digest(sec_x),
                "coords": _record.digest(coords)},
        outputs={"map_A": _record.digest(map_a), "map_B": _record.digest(map_b),
                 "mapped": _record.digest(mapped)},
        device=summary["device"],
        model_inferred=("map_A", "map_B", "mapped"),
        determinism={
            "class": "seed_sensitive",
            "note": "a different seed refits both phases; no run-to-run "
                    "envelope has been measured for this tool",
        },
        upstream_commit=UPSTREAM_COMMIT,
    )

    if ref_obj is None:  # the array form
        return Result(map_A=map_a, map_B=map_b, mapped=mapped, groups=groups,
                      summary=summary, provenance=provenance)
    _write(ref_obj, sec_obj, map_a, map_b, mapped, provenance)
    return ref_obj


# ---------------------------------------------------------------- input
def _read_pair(ref, section, spatial_key, group_key, landmark_key,
               landmark_value):
    """``(ref_x, groups, sec_x, coords, landmark, ref_obj, sec_obj, names)``.

    ``names`` is ``(ref_var_names, section_var_names)`` when both sides carry
    them, else ``None``: the gene intersection is by *name* (upstream's two
    files are different panels -- MTG's 17k against DLPFC's 33k), and by
    position only when there are no names to join on.
    """
    ref_obj = ref if hasattr(ref, "obsm") else None
    sec_obj = section if hasattr(section, "obsm") else None
    names = None

    if ref_obj is not None:
        ref_x = _dense(ref_obj.X)
        groups = _column(ref_obj, group_key)
        names_a = _var_names(ref_obj)
    else:
        ref_x = _dense(_get(ref, "x", "counts"))
        groups = _mask_or_labels(ref, "groups", "labels")
        names_a = ref.get("genes")

    if sec_obj is not None:
        sec_x = _dense(sec_obj.X)
        if spatial_key not in sec_obj.obsm:
            raise ToolError(
                "missing_spatial",
                f"the section has no obsm[{spatial_key!r}]; "
                f"it has {sorted(sec_obj.obsm)}",
                fix="pass spatial_key= with the key that holds the coordinates",
            )
        coords = np.asarray(sec_obj.obsm[spatial_key], np.float64)
        landmark = _col_in(sec_obj.obs, landmark_key, landmark_value)
        names_b = _var_names(sec_obj)
    else:
        sec_x = _dense(_get(section, "x", "counts", code="missing_source"))
        coords = np.asarray(_get(section, "coords", spatial_key,
                                  code="missing_spatial"), np.float64)
        landmark = _mask_or_labels(section, "landmark", None)
        if landmark is not None and landmark.dtype != bool:
            landmark = landmark.astype(str) == str(landmark_value)
        names_b = section.get("genes")

    if names_a is not None and names_b is not None:
        names = (np.asarray(names_a), np.asarray(names_b))

    ref_x = np.asarray(ref_x, np.float32)
    sec_x = np.asarray(sec_x, np.float32)
    coords = np.asarray(coords, np.float64)

    if ref_x.ndim != 2 or ref_x.shape[0] < 2:
        raise ToolError(
            "missing_reference",
            f"the reference matrix has shape {ref_x.shape}",
            fix="pass an (n_cells, n_genes) counts matrix",
        )
    if sec_x.ndim != 2 or sec_x.shape[0] < 2:
        raise ToolError(
            "too_few_spots", f"the section matrix has shape {sec_x.shape}",
            fix="pass an (n_spots, n_genes) counts matrix",
        )
    if coords.ndim != 2 or coords.shape[0] != sec_x.shape[0] \
            or coords.shape[1] < 2:
        raise ToolError(
            "coordinate_frame_mismatch",
            f"coordinates have shape {coords.shape} for {sec_x.shape[0]} spots",
            fix="pass one x/y row per spot",
        )
    if coords.shape[1] > 2:
        # Upstream slices [:, :2] and says nothing; here a third column is
        # either a stacked-section id or a depth, and both mean the caller
        # believes this tool localizes in that space. It does not.
        raise ToolError(
            "coordinate_frame_mismatch",
            f"the coordinates are {coords.shape[1]}-D; this tool localizes in "
            "2-D only",
            fix="pass the two axes you want the reference mapped onto "
                "(obsm['spatial'][:, :2]), or use a 3-D-aware tool",
        )
    if not np.isfinite(coords[:, :2]).all():
        raise ToolError(
            "coordinate_frame_mismatch",
            "the coordinates contain NaN or inf",
            fix="drop or impute the missing coordinates before calling",
        )
    for name, x in (("reference", ref_x), ("section", sec_x)):
        if not np.isfinite(x).all():
            raise ToolError(
                "invalid_data_type",
                f"the {name} matrix contains NaN or inf",
                fix="pass raw counts with no missing values",
            )
        if x.min() < 0:
            raise ToolError(
                "invalid_data_type",
                f"the {name} matrix has negative values",
                fix="pass raw counts; the tool normalises to 1e4 itself",
            )
    if coords.shape[0] < 100:
        raise ToolError(
            "too_few_spots",
            f"the section has {coords.shape[0]} spots; the floor is 100",
            fix="pass the whole section rather than a subsample",
        )
    if landmark is not None and landmark.sum() == 0:
        raise ToolError(
            "missing_prior",
            f"no spot matched landmark {landmark_key}={landmark_value!r}",
            fix="check the label spelling, or leave landmark_key out",
        )
    return (ref_x, groups, sec_x, coords[:, :2], landmark, ref_obj, sec_obj,
            names)


def _var_names(obj):
    """``obj.var_names`` as an array, or None when the object does not carry it."""
    var = getattr(obj, "var_names", None)
    if var is None:
        return None
    return [str(v) for v in var]


def _get(container, *keys, code="missing_reference"):
    """First present key, or the caller's code -- the section is not a reference."""
    for key in keys:
        if key and key in container:
            return container[key]
    raise ToolError(
        code,
        f"no {keys[0]!r} array; the dict form has {sorted(container)}",
        fix=f"pass '{keys[0]}' (an (n, G) counts matrix)",
    )


def _mask_or_labels(container, key, alt):
    for k in (key, alt):
        if k and k in container:
            return np.asarray(container[k])
    return None


def _dense(x):
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x)


def _column(obj, key):
    if key is None:
        return None
    if key not in obj.obs:
        raise ToolError(
            "missing_labels_key",
            f"ref.obs has no {key!r}; it has {sorted(obj.obs)}",
            fix="pass group_key= with the cell-type column's name",
        )
    return _prep.as_labels(obj.obs[key])


def _col_in(obs, key, value):
    if key is None:
        return None
    if key not in obs:
        raise ToolError(
            "missing_labels_key",
            f"section.obs has no {key!r}; it has {sorted(obs)}",
            fix="pass landmark_key= with the column that names the landmark",
        )
    if value is None:
        raise ToolError(
            "missing_labels_key",
            f"landmark_key={key!r} was given without landmark_value",
            fix=f"pass landmark_value=, one of "
                f"{sorted(set(_prep.as_labels(obs[key]).tolist()))}",
        )
    return _prep.as_labels(obs[key]) == str(value)


# ---------------------------------------------------------------- prep
def _prepare(ref_x, sec_x, names, n_genes, n_pcs):
    """``(emb_A, emb_B, genes)`` -- upstream's preprocess, in its own order.

    HVG ranks come from the raw counts (model.py:111-121), each object on its
    own and cut at ``n_genes`` *before* the join: a gene the section ranks but
    the reference does not is dropped, which is what
    ``hvg_A.intersection(hvg_B)`` on the two full panels does upstream. The cut
    has to happen per object, not on the joined panel -- the ranking is
    per-gene (a LOESS mean-variance fit), but the *cut* is a percentile of each
    object's own panel.

    With ``var_names`` on both sides the join is by name (upstream's two files
    are different panels). Without names the columns are taken as already
    aligned and the join is by position, which needs equal widths.

    The blocks are then normalised, log1p'd and standardised *separately*:
    standardising after the concat would put the section's mean into the
    reference's, which is the whole point of a per-block scale.
    """
    if names is not None:
        names_a, names_b = names
        if names_a.size != ref_x.shape[1] or names_b.size != sec_x.shape[1]:
            raise ToolError(
                "incompatible_experiment",
                f"var_names has {names_a.size}/{names_b.size} entries for "
                f"{ref_x.shape[1]}/{sec_x.shape[1]} columns",
                fix="pass an object whose var_names matches its X width",
            )
    elif ref_x.shape[1] != sec_x.shape[1]:
        raise ToolError(
            "incompatible_experiment",
            f"the reference has {ref_x.shape[1]} genes and the section "
            f"{sec_x.shape[1]}, and the dict form carries no gene names "
            "to join on",
            fix="pass 'genes' on both sides, or align the matrices to a "
                "shared gene list first",
        )
    # Rank and cut each object on its own raw counts, then normalise the
    # selected columns: upstream's per-object order (subset, then normalise).
    mat_a, idx_a = _prep.hvg_matrix(ref_x, int(n_genes), "seurat_v3",
                                    TARGET_SUM, whole=False)
    mat_b, idx_b = _prep.hvg_matrix(sec_x, int(n_genes), "seurat_v3",
                                    TARGET_SUM, whole=False)
    if names is not None:
        ha, hb = names_a[idx_a], names_b[idx_b]
        shared = np.intersect1d(ha, hb)          # sorted, as pandas returns
        pa = _positions(ha, shared)
        pb = _positions(hb, shared)
    else:
        shared = np.intersect1d(idx_a, idx_b)
        pa = _positions(idx_a, shared)
        pb = _positions(idx_b, shared)
    if shared.size < MIN_SHARED_GENES:
        raise ToolError(
            "too_few_shared_genes",
            f"only {shared.size} genes are highly variable in both the "
            f"reference and the section; upstream's floor is "
            f"{MIN_SHARED_GENES}",
            fix="raise n_genes, or check that both files are the same tissue "
                "and assay",
            retry_with={"n_genes": int(min(20000, int(n_genes) * 2))},
        )
    a = _standardise(np.ascontiguousarray(mat_a[:, pa]))
    b = _standardise(np.ascontiguousarray(mat_b[:, pb]))
    both = np.concatenate([a, b], axis=0)
    emb = _pca(both, int(n_pcs))
    n_a = a.shape[0]
    return (np.ascontiguousarray(emb[:n_a], np.float32),
            np.ascontiguousarray(emb[n_a:], np.float32), shared)


def _positions(names, wanted):
    """Column index of each name in ``wanted``, in ``wanted``'s order."""
    where = {n: i for i, n in enumerate(names)}
    missing = [n for n in wanted if n not in where]
    if missing:
        raise ToolError(
            "incompatible_experiment",
            f"{len(missing)} shared gene name(s) are not in the panel, "
            f"e.g. {missing[:3]}",
            fix="pass an object whose var_names match its X columns",
        )
    return np.array([where[n] for n in wanted], np.int64)


def _normalise(x):
    """Library-size normalise to 1e4, then log1p -- scanpy's two calls."""
    x = np.asarray(x, np.float32)
    total = x.sum(axis=1, keepdims=True)
    total[total == 0] = 1.0  # an empty row stays zero instead of NaN
    return np.log1p(x / total * TARGET_SUM)


def _standardise(x):
    """``sc.pp.scale(max_value=10)``: zero mean, unit *unbiased* variance.

    scanpy's ``_get_mean_var`` multiplies the biased variance by n/(n-1); a
    plain ``np.std`` would leave every gene off by sqrt(n/(n-1)) -- a factor
    of 1.00005 at 10,000 cells and 1.005 at 200, so it hides in a small test
    and not in a section.
    """
    x = np.asarray(x, np.float64)
    n = x.shape[0]
    mean = x.mean(axis=0)
    var = (x * x).mean(axis=0) - mean ** 2
    if n > 1:
        var *= n / (n - 1)
    std = np.sqrt(np.maximum(var, 0.0))
    std[std == 0] = 1.0  # a constant gene scales to zero, as scanpy leaves it
    out = (x - mean) / std
    np.clip(out, -SCALE_MAX, SCALE_MAX, out=out)
    out[:, var == 0] = 0.0
    return np.ascontiguousarray(out, np.float32)


def _pca(x, n_components):
    """arpack PCA with ``random_state=0``, as model.py:138 asks for."""
    try:
        from sklearn.decomposition import PCA
    except ImportError as exc:
        raise ToolError(
            "hvg_failed",
            "the preprocessing projects the concatenated blocks with "
            "sklearn's arpack PCA, which is not installed",
            fix="pip install statools[prep] (scikit-learn)",
        ) from exc
    k = int(min(n_components, min(x.shape) - 1))
    if k < 2:
        raise ToolError(
            "too_few_features",
            f"PCA needs at least 2 components and the blocks allow {k}",
            fix="pass more spots or genes",
        )
    return PCA(n_components=k, svd_solver="arpack",
               random_state=0).fit_transform(x)


# ---------------------------------------------------------------- geometry
def _resolve_geometry(coords, sf_coord, rad_cutoff):
    """``(sf, rad, nn_p50)``: the two unit-carrying numbers, measured if unset."""
    p50 = _graph.nn_spacing(coords)
    span = float(np.max(np.ptp(coords, axis=0)))
    if not np.isfinite(span) or span <= 0:
        raise ToolError(
            "coordinate_frame_mismatch",
            f"the section's coordinate extent is {span!r}",
            fix="pass coordinates in a spatial unit (µm), not indices",
        )
    sf = float(sf_coord) if sf_coord is not None else span / 2.0
    if rad_cutoff is not None:
        rad = float(rad_cutoff)
    elif p50 and np.isfinite(p50) and p50 > 0:
        rad = float(p50)
    else:
        rad = span / 50.0
    return sf, rad, p50


# ---------------------------------------------------------------- training
def _integration(js, emb_a, emb_b, n, steps, rng):
    t0 = time.perf_counter()
    losses = None
    for j in range(steps):
        ia = rng.choice(emb_a.shape[0], n)
        ib = rng.choice(emb_b.shape[0], n)
        js.set_inputs(emb_a[ia], emb_b[ib])
        losses = js.step(reg="wu" if j <= WARMUP else "mg", report=j == steps - 1)
    return {"steps": steps, "seconds": time.perf_counter() - t0,
            "final": {k: round(float(v), 6) for k, v in losses.items()}}


def _localization(ss, encoded_b, coord_n, n, steps, rng):
    t0 = time.perf_counter()
    losses = None
    for j in range(steps):
        ib = rng.choice(encoded_b.shape[0], n)
        # z_B, not z_A: the site network is trained against the section's own
        # encoding (see JointStep.encode's which=).
        ss.set_inputs(encoded_b[ib], coord_n[ib])
        losses = ss.step(report=j == steps - 1)
    return {"steps": steps, "seconds": time.perf_counter() - t0,
            "final": {k: round(float(v), 6) for k, v in losses.items()}}


# ---------------------------------------------------------------- readout
def _nearest(points, targets, block=2000):
    """Distance from each point to its nearest target, walked in blocks.

    The full matrix is n_points x n_targets; at 10,000 x 3,639 it is 290 MB,
    which is the reason for the block rather than a memory knob.
    """
    out = np.empty(points.shape[0], np.float64)
    for lo in range(0, points.shape[0], block):
        hi = min(lo + block, points.shape[0])
        d = np.sqrt(((points[lo:hi, None, :] - targets[None, :, :]) ** 2)
                    .sum(-1))
        out[lo:hi] = d.min(axis=1)
    return out


def _within(points, targets, radius):
    out = np.empty(points.shape[0], bool)
    for lo in range(0, points.shape[0], 2000):
        hi = min(lo + 2000, points.shape[0])
        out[lo:hi] = _nearest(points[lo:hi], targets) <= radius
    return out


def _distance_by_group(map_a, mapped, coords, groups, landmark):
    """Each group's distance to the landmark, over the mapped cells only.

    The keep filter comes first: a cell whose predicted position is not on
    tissue has no distance to report, and counting it would mix "far from the
    landmark" with "not on the section at all".
    """
    if landmark is None or groups is None:
        return {}
    keep = np.asarray(mapped, bool)
    if keep.sum() == 0:
        return {}
    out = {}
    for name in sorted(set(groups[keep])):
        sel = keep & (groups == name)
        if not sel.any():
            continue
        d = _nearest(map_a[sel], coords[landmark])
        out[str(name)] = {"n": int(sel.sum()), "median": float(np.median(d)),
                          "p25": float(np.percentile(d, 25)),
                          "p75": float(np.percentile(d, 75))}
    return out


def _write(ref_obj, sec_obj, map_a, map_b, mapped, provenance):
    ref_obj.obs["x_map"] = map_a[:, 0].astype(np.float32)
    ref_obj.obs["y_map"] = map_a[:, 1].astype(np.float32)
    ref_obj.obs["mapped"] = np.asarray(mapped, bool)
    ref_obj.obsm["STALocator"] = map_a.astype(np.float32)
    if sec_obj is not None:
        sec_obj.obsm["STALocator"] = map_b.astype(np.float32)
    _state.publish(ref_obj, "stalocator", provenance,
                   writes=WRITES, optional=OPTIONAL_WRITES)
    if sec_obj is not None:
        _state.publish(sec_obj, "stalocator", provenance,
                       writes=WRITES, optional=OPTIONAL_WRITES)
