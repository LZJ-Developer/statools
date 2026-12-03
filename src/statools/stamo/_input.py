"""Host-side helpers for :mod:`statools.stamo` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools import prep as _prep
from statools.errors import ToolError


def _check_scalars(n_domains, latent_dim, batch_size, n_epochs,
                   align_burnin):
    """The values the schema ranges declare, checked where a crash would lie.

    ``latent_dim=0`` and a negative batch size fail inside a shader dispatch,
    where the cause is invisible; a refusal before any device work says what is
    wrong. The schema carries the same bounds, so an agent sees them too.
    """
    checks = (("latent_dim", latent_dim, 2), ("batch_size",
                                             batch_size, 2),
              ("n_epochs", n_epochs, 1), ("align_burnin", align_burnin, 0),
              ("n_domains", n_domains, 2))
    for name, value, low in checks:
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
            raise ToolError(
                "invalid_data_type", f"{name}={value!r} is not an integer",
                fix=f"pass an integer {name} >= {low}")
        if int(value) < low:
            raise ToolError(
                "invalid_data_type", f"{name}={int(value)} is below {low}",
                fix=f"pass {name} >= {low}", retry_with={name: low})


# ---------------------------------------------------------------- input
def _read_input(data, spatial_key, rep_key, coords):
    """One dict per modality: counts, coordinates, representation, names, target.

    Duck typing rather than an anndata import, as in the other entries: the
    contract is ``obs``/``obsm``/``layers``. Counts are ``layers['counts']``
    when present (the workbench's convention) and ``.X`` otherwise; a dict
    modality reads ``'x'`` (or ``'counts'``). Every modality must have the same
    spot count, and a spot is row ``i`` in all of them; upstream's partial
    pairing is not exposed here.

    The checks happen before any graph or model work: a section with fewer than
    100 spots, a non-finite count or a coordinate array that does not line up
    is a refusal with a repair, not a crash in a dispatch.
    """
    if not isinstance(data, dict):
        raise ToolError(
            "invalid_data_type",
            f"expected a mapping of modality name -> object/dict, got "
            f"{type(data).__name__}",
            fix="pass {'RNA': <AnnData-like or dict>, 'CT': ...}; a single "
                "modality is stagate's or seareg's call, not this one",
        )
    if len(data) < 2:
        raise ToolError(
            "invalid_data_type",
            f"{len(data)} modalit{'y' if len(data) == 1 else 'ies'}; STAMO "
            "needs at least two",
            fix="pass two modalities on the same spots, e.g. 'RNA' and 'CT'",
        )
    names = [str(k) for k in data]
    if len(set(names)) != len(names):
        raise ToolError(
            "invalid_data_type",
            "two modality keys collapse to the same name after str()",
            fix="use distinct string keys",
        )

    shared = None
    if coords is not None:
        shared = np.asarray(coords, np.float64)
        if shared.ndim != 2 or shared.shape[1] < 2:
            raise ToolError(
                "missing_spatial",
                f"coords has shape {shared.shape}; expected (n_spots, 2)",
                fix="pass one x/y row per spot",
            )
        shared = shared[:, :2]
        if not np.isfinite(shared).all():
            raise ToolError(
                "missing_spatial", "the shared coords contain NaN or inf",
                fix="drop or impute the missing coordinates before calling",
            )

    mods, n_ref = [], None
    for entry, name in zip(data.values(), names):
        obj = all(hasattr(entry, a) for a in ("obs", "obsm", "layers"))
        if obj:
            if "counts" in entry.layers:
                x = _prep.dense(entry.layers["counts"])
                counts_source = "layers['counts']"
            else:
                x = _prep.dense(entry.X)
                counts_source = "X"
            c = _coords_for_object(entry, spatial_key, shared, name)
            rep = None
            rep_source = None
            if rep_key is not None and rep_key in entry.obsm:
                rep = np.asarray(entry.obsm[rep_key], np.float32)
                rep_source = f"obsm[{rep_key!r}]"
            var_names = getattr(entry, "var_names", None)
            genes = None if var_names is None else np.asarray(var_names, str)
            target = entry
        elif isinstance(entry, dict):
            x = entry.get("x", entry.get("counts"))
            if x is None:
                raise ToolError(
                    "invalid_data_type",
                    f"modality {name!r} has no counts under 'x' (or 'counts')",
                    fix="pass the spot x feature count matrix under 'x'",
                )
            x = _prep.dense(x)
            counts_source = "dict['x']"
            c = entry.get("coords")
            if c is None:
                c = entry.get(spatial_key)
            if c is None:
                c = shared
            rep = entry.get("rep", entry.get("representation"))
            rep_source = "dict['rep']" if rep is not None else None
            if rep is None and rep_key is not None:
                rep = entry.get(rep_key)
                rep_source = f"dict[{rep_key!r}]" if rep is not None else None
            rep = None if rep is None else np.asarray(rep, np.float32)
            genes = entry.get("genes", entry.get("names"))
            genes = None if genes is None else np.asarray(genes, str)
            target = None
        else:
            raise ToolError(
                "invalid_data_type",
                f"modality {name!r} is {type(entry).__name__}; expected an "
                "AnnData-like object or a dict",
                fix="pass an object with obs/obsm/layers, or "
                    "{'x': counts, 'coords': coordinates}",
            )

        if c is None:
            raise ToolError(
                "missing_spatial",
                f"modality {name!r} has no coordinates",
                fix="store them in obsm[spatial_key], pass 'coords' in the "
                    "dict, or pass shared coords= for all modalities",
            )
        coords_arr = np.asarray(c, np.float64)
        if coords_arr.ndim != 2 or coords_arr.shape[1] < 2:
            raise ToolError(
                "missing_spatial",
                f"modality {name!r} coordinates have shape {coords_arr.shape}; "
                "expected (n_spots, 2)",
                fix="pass one x/y row per spot",
            )
        coords_arr = coords_arr[:, :2]
        if not np.isfinite(coords_arr).all():
            raise ToolError(
                "missing_spatial",
                f"modality {name!r} coordinates contain NaN or inf",
                fix="drop or impute the missing coordinates before calling",
            )

        x = np.asarray(x, np.float32)
        if x.ndim != 2:
            raise ToolError(
                "invalid_data_type",
                f"modality {name!r} counts have shape {x.shape}; expected "
                "(n_spots, n_features)",
                fix="pass a two-dimensional spot x feature matrix",
            )
        n = int(x.shape[0])
        if n < 2:
            raise ToolError(
                "too_few_spots", f"modality {name!r} has {n} spot(s)",
                fix="pass an (n_spots, n_features) matrix with at least 100 "
                    "spots")
        if coords_arr.shape[0] != n:
            raise ToolError(
                "missing_spatial",
                f"modality {name!r}: {coords_arr.shape[0]} coordinates for "
                f"{n} spots",
                fix="pass one coordinate row per spot",
            )
        if shared is not None and shared.shape[0] != n:
            raise ToolError(
                "missing_spatial",
                f"shared coords have {shared.shape[0]} rows for modality "
                f"{name!r}'s {n} spots",
                fix="pass shared coords with one row per spot",
            )
        if n_ref is None:
            n_ref = n
        elif n != n_ref:
            raise ToolError(
                "invalid_data_type",
                f"modality {name!r} has {n} spots; another modality has {n_ref}; "
                "this entry pairs row i with row i",
                fix="pass modalities measured on the same spots in the same "
                    "row order (the tutorial's case), or align them first",
            )
        if x.shape[1] < 1:
            raise ToolError(
                "too_few_hvgs", f"modality {name!r} has no features",
                fix="pass a matrix with at least two features")
        if not np.isfinite(x).all():
            raise ToolError(
                "invalid_data_type",
                f"modality {name!r} counts contain NaN or inf",
                fix="drop or impute non-finite counts before calling")
        if float(x.min()) < 0.0:
            raise ToolError(
                "invalid_data_type",
                f"modality {name!r} counts have negative values",
                fix="pass raw or log-normalised non-negative counts")
        if genes is None:
            genes = np.asarray([f"{name}:{i}" for i in range(x.shape[1])], str)
        elif genes.size != x.shape[1]:
            raise ToolError(
                "invalid_data_type",
                f"modality {name!r} has {genes.size} feature names for "
                f"{x.shape[1]} columns",
                fix="pass one feature name per column, or leave the names out")
        if rep is not None:
            if rep.ndim != 2 or rep.shape[0] != n or rep.shape[1] < 1:
                raise ToolError(
                    "invalid_data_type",
                    f"modality {name!r} representation has shape {rep.shape} "
                    f"for {n} spots; expected (n_spots, >=1)",
                    fix="pass one row per spot, or leave the representation out")
            if not np.isfinite(rep).all():
                raise ToolError(
                    "invalid_data_type",
                    f"modality {name!r} representation contains NaN or inf",
                    fix="drop or impute the missing representation values")

        mods.append({"name": name, "x": x, "coords": coords_arr,
                     "rep": rep, "rep_source": rep_source, "genes": genes,
                     "counts_source": counts_source, "target": target})
    forms = {m["target"] is not None for m in mods}
    if len(forms) > 1:
        raise ToolError(
            "invalid_data_type",
            "the mapping mixes AnnData-like objects and plain dicts; one "
            "return form cannot carry both",
            fix="pass all modalities as objects (written in place) or all as "
                "dicts (a StamoResult)",
        )
    if n_ref is not None and n_ref < 100:
        raise ToolError(
            "too_few_spots",
            f"{n_ref} spots; the tool's precondition is 100",
            fix="pass a section with at least 100 spots (a pilot budget is "
                "n_epochs=10, not fewer spots)",
        )
    return mods


def _coords_for_object(entry, spatial_key, shared, name):
    """The object's own coords, the shared array, or a refusal naming a key."""
    if spatial_key in entry.obsm:
        return entry.obsm[spatial_key]
    if shared is not None:
        return shared
    available = sorted(k for k in entry.obsm
                       if np.asarray(entry.obsm[k]).ndim == 2)
    raise ToolError(
        "missing_spatial",
        f"modality {name!r}: obsm has no {spatial_key!r} entry; found "
        f"{available or 'none'}",
        fix="store the coordinates in obsm['spatial'], pass shared coords=, "
            "or pass spatial_key with the key that holds them",
        retry_with={"spatial_key": available[0]} if available else None,
    )


# ---------------------------------------------------------------- prep
def _n_features_for(spec, name, n_genes):
    """How many of this modality's features the model keeps; None = all."""
    if spec is None:
        return None
    if isinstance(spec, dict):
        value = spec.get(name, spec.get(str(name)))
        if value is None:
            return None
    elif isinstance(spec, (int, np.integer)) and not isinstance(spec, bool):
        value = int(spec)
    else:
        raise ToolError(
            "invalid_data_type",
            f"n_features={spec!r} is neither None, an int, nor a dict keyed by "
            "modality name",
            fix="pass None, an int, or {'RNA': 5000, 'CT': 100000}",
        )
    value = int(value)
    if value < 2:
        raise ToolError(
            "too_few_hvgs",
            f"n_features={value} for modality {name!r} selects fewer than two "
            "features",
            fix="raise n_features; a graph attention layer needs at least two "
                "input columns",
            retry_with={"n_features": 2},
        )
    return min(value, int(n_genes))


def _prepare(mods, n_features, flavor):
    """Fill each modality's model columns and representation, in one order.

    With a supplied representation, the counts keep their own width and no
    selection happens: the representation and the feature count would then
    describe two different column sets, which is refused rather than guessed.
    Without one, ``n_features`` selects the top-variance features through
    ``statools.prep`` and the representation is the library-size normalised,
    ``log1p``'d copy of those columns -- upstream's ``X_feat`` for RNA. The
    order is the shared one: for ``seurat`` the variance is ranked on the
    normalised full matrix, for ``seurat_v3`` on the raw counts.
    """
    if isinstance(n_features, dict):
        unknown = set(map(str, n_features)) - {m["name"] for m in mods}
        if unknown:
            raise ToolError(
                "invalid_data_type",
                f"n_features names {sorted(unknown)}, which are not modalities",
                fix=f"use the mapping's keys: {[m['name'] for m in mods]}",
            )
    for m in mods:
        x = m["x"]
        k = _n_features_for(n_features, m["name"], x.shape[1])
        if m["rep"] is not None:
            if k is not None and k != x.shape[1]:
                raise ToolError(
                    "invalid_data_type",
                    f"modality {m['name']!r} supplies a representation of "
                    f"{m['rep'].shape[1]} columns and n_features={k} for "
                    f"{x.shape[1]} count columns; the two cannot both decide "
                    "the model's column set",
                    fix="drop n_features when a representation is supplied, or "
                        "make n_features equal the count width",
                )
            m["model_counts"] = x
            m["rep_used"] = m["rep"]
            m["features"] = m["genes"]
            m["selection"] = "caller representation; all features kept"
            continue
        if x.shape[1] < 2:
            raise ToolError(
                "too_few_hvgs",
                f"modality {m['name']!r} has {x.shape[1]} feature(s)",
                fix="pass a matrix with at least two features",
            )
        if k is None:
            idx = np.arange(x.shape[1])
            m["selection"] = "all features (no selection)"
            rep = np.ascontiguousarray(_prep.normalise(x))
        else:
            # upstream normalises the selected subset (dataset.py), so
            # ``whole=False``; select_hvg raises when fewer than two columns
            # survive, and the subset is the representation both flavours use.
            rep, idx = _prep.hvg_matrix(x, k, flavor, whole=False)
            m["selection"] = f"top {idx.size} by {flavor}"
        model = np.ascontiguousarray(x[:, idx])
        m["model_counts"] = model
        m["rep_used"] = rep
        m["features"] = np.asarray(m["genes"])[idx]
        m["rep_source"] = (m["rep_source"] or
                           f"derived by library-size normalisation + log1p "
                           f"({m['selection']})")


