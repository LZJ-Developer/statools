"""One Scene, resolved into the arguments the multi-input entry points take.

The fourteen entry points predate ``Scene``: each has a signature that was
written for a dict or an AnnData-like object. This module is the adapter layer
between the container and those signatures -- it does not change a kernel, an
entry point or the container.

Three shapes cover the six tools that take more than one table:

* ``modalities`` -- ``stamo`` takes a mapping of modality name to object on one
  set of spots: every table must have the same row count and the same instance
  order. The mapping is passed through; the shared coordinates come from the
  Scene (an element, or the tables themselves) and are expressed in the common
  frame.
* ``sections`` -- ``stacame`` takes a mapping of section name to object, and the
  sections are *not* on one spot set: a 70-spot mouse section and a 60-spot
  human section are the tool's own doctest. Each section keeps its own
  coordinates, injected into the dict form or checked against ``obsm``.
* ``pair`` -- ``stalocator`` and ``stamapper`` take one reference and one
  section, but name them differently (``ref`` vs ``data``+keyword
  ``reference``). The resolver returns a mapping keyed ``reference`` and
  ``section`` so neither call has to guess an order.
* ``single`` -- ``staligner`` and ``stax`` take one object. A Scene with several
  tables is refused with a sentence that says which of the two ways to merge it
  applies, never silently concatenated. A table bound to an element gets that
  element's coordinates for its dict form.

The row-order decision is the one worth stating: every current tool reads row
``i`` as one spot, so two tables whose instance ids are the same *set* in
different orders are refused by name. The STAMO tutorial pairs RNA and H3K27ac
measured on the *same* 9,370 spots of one section -- row alignment is the
method's premise, not an adapter concern, and the tutorial never poses a
join-by-id problem. A join exists (``Scene.aggregate``) but no entry point
consumes one; pretending otherwise is the silent misalignment the container
exists to prevent. An id-sorted reorder is deliberately not attempted here:
copying a dict's ``x``/``coords``/``rep`` would be safe, but an AnnData-like
object has no importable clone in this package, and a half-supported reorder
would make the capability token and the resolver disagree.

Refusals use existing ``ToolError`` codes; this module adds no vocabulary.
"""
from __future__ import annotations

import numpy as np

from statools._scene import Scene
from statools.errors import ToolError


def _require_scene(scene):
    if not isinstance(scene, Scene):
        raise ToolError(
            "invalid_data_type",
            f"expected a Scene, got {type(scene).__name__}",
            fix="wrap the object with Scene.wrap(obj, key='spots') or build a Scene",
        )
    return scene


def _own_coords(table, spatial_key):
    """A table's own coordinates, before any frame transform, or None."""
    data = table.data
    if isinstance(data, dict):
        coords = data.get("coords", data.get(spatial_key))
    else:
        obsm = getattr(data, "obsm", None)
        coords = obsm.get(spatial_key) if obsm is not None else None
    return None if coords is None else np.asarray(coords, np.float64)


def _in_common_frame(scene, key, spatial_key):
    own = _own_coords(scene.tables[key], spatial_key)
    return None if own is None else scene.xform(scene.tables[key].frame).apply(own)


def _element_rows(scene, key):
    """The bound element's points, reordered to the table's row order."""
    table = scene.tables[key]
    if table.region is None:
        return None
    points = scene.points(table.region)
    element_ids = np.asarray(scene.elements[table.region].ids).tolist()
    where = {value: index for index, value in enumerate(element_ids)}
    return points[[where[value] for value in np.asarray(table.instance).tolist()]]


def _agree(one, two, where):
    if one.shape != two.shape or not np.allclose(one, two, equal_nan=False):
        raise ToolError(
            "coordinate_frame_mismatch",
            f"{where} disagrees with the Scene's coordinates",
            fix="store one coordinate array for the section, or declare the "
                "transform that relates the two frames",
        )


def _row_coords(scene, key, spatial_key):
    """One table's coordinates for its own rows, in the common frame."""
    bound = _element_rows(scene, key)
    own = _in_common_frame(scene, key, spatial_key)
    if bound is not None and own is not None:
        _agree(bound, own, f"table {key!r}'s obsm[{spatial_key!r}]")
    return bound if bound is not None else own


def _shared_coords(scene, anchor, element, spatial_key):
    if element is not None:
        if element not in scene.elements:
            raise ToolError(
                "missing_spatial",
                f"{element!r} is not an element; have {sorted(scene.elements)}",
                fix="pass the element key that holds the shared points",
            )
        table = scene.tables[anchor]
        if table.region == element:
            return _element_rows(scene, anchor)
        return scene.points(element)
    if len(scene.elements) == 1:
        return _shared_coords(scene, anchor, next(iter(scene.elements)), spatial_key)
    return _row_coords(scene, anchor, spatial_key)


def modalities(scene, *, spatial_key="spatial", element=None):
    """``(mapping, coords)`` for ``stamo`` from a Scene.

    ``mapping`` keeps the table keys and the original values, so a run writes
    its results back where the object already lives. ``coords`` is the shared
    ``(n, 2)`` array in the common frame, in the anchor table's row order;
    ``None`` when the Scene carries no coordinate array at all (the tool may
    still find each modality's own).

    This is the *paired modalities* shape: every table is on the same spots, so
    a different row count or a different instance order is refused. ``stacame``
    takes independent sections and belongs in ``sections`` instead.
    """
    scene = _require_scene(scene)
    if len(scene.tables) < 2:
        raise ToolError(
            "invalid_data_type",
            f"a modality mapping needs at least two tables; this Scene has "
            f"{len(scene.tables)}",
            fix="add the second modality as another table on the same instances",
        )
    anchor = next(iter(scene.tables))
    coords = _shared_coords(scene, anchor, element, spatial_key)
    anchor_ids = (None if scene.tables[anchor].instance is None
                  else list(np.asarray(scene.tables[anchor].instance)))
    anchor_region = scene.tables[anchor].region

    for key, table in scene.tables.items():
        if table.region != anchor_region:
            raise ToolError(
                "invalid_data_type",
                f"table {key!r} is bound to {table.region!r} and {anchor!r} to "
                f"{anchor_region!r}; paired modalities need one instance set",
                fix="bind every modality to the same element, or use "
                    "sections() for independent sections",
            )
        rows = scene.rows(key)
        if rows != scene.rows(anchor):
            raise ToolError(
                "invalid_data_type",
                f"table {key!r} has {rows} rows and {anchor!r} has "
                f"{scene.rows(anchor)}; row i would not be the same spot",
                fix="put every modality on one row per spot",
            )
        if coords is not None and rows != len(coords):
            raise ToolError(
                "invalid_data_type",
                f"table {key!r} has {rows} rows but the shared coordinates "
                f"have {len(coords)}",
                fix="bind the table to the element whose coordinates it uses",
            )
        ids = (None if table.instance is None
               else list(np.asarray(table.instance)))
        if (ids is None) != (anchor_ids is None):
            raise ToolError(
                "invalid_data_type",
                f"table {key!r} {'binds' if ids is not None else 'does not bind'} "
                f"instance ids while {anchor!r} "
                f"{'does' if anchor_ids is not None else 'does not'}; row "
                "alignment cannot be proven",
                fix="bind every modality's rows to the same instance ids",
            )
        if ids is not None and ids != anchor_ids:
            raise ToolError(
                "invalid_data_type",
                f"tables {anchor!r} and {key!r} list the same instances in "
                "different orders",
                fix="reorder the tables to one instance order; the entry "
                    "points read row i as one spot, and no write-through "
                    "row-order adapter exists yet",
            )

    mapping = {key: table.data for key, table in scene.tables.items()}
    return mapping, coords


def sections(scene, *, spatial_key="spatial"):
    """``{section: data}`` for ``stacame``, each with its own coordinates.

    ``stacame`` aligns sections from different species by MNN; they do not share
    a spot set, and the tool's own doctest pairs 70 spots with 60. So there is
    no shared array here: each table contributes its coordinates -- the bound
    element's points in that table's row order, or its own array -- and no row
    count is required to match another section.

    Plain-dict sections are copied with ``coords`` added; an AnnData-like
    section keeps its own ``obsm`` and the two are compared after the frame
    transform. The caller's objects are never mutated.
    """
    scene = _require_scene(scene)
    if len(scene.tables) < 2:
        raise ToolError(
            "invalid_data_type",
            f"stacame needs at least two sections; this Scene has "
            f"{len(scene.tables)}",
            fix="add the second section as another table",
        )
    out = {}
    for key, table in scene.tables.items():
        coords = _row_coords(scene, key, spatial_key)
        if coords is None:
            raise ToolError(
                "missing_spatial",
                f"section table {key!r} carries no coordinates",
                fix="bind it to an element, or store obsm['spatial'] / dict 'coords'",
            )
        if len(coords) != scene.rows(key):
            raise ToolError(
                "invalid_data_type",
                f"section {key!r} has {scene.rows(key)} rows but its "
                f"coordinates have {len(coords)}",
                fix="one coordinate row per spot in that section",
            )
        data = table.data
        if isinstance(data, dict):
            out[key] = {**data, "coords": coords}
            continue
        obsm = getattr(data, "obsm", None)
        if obsm is None or spatial_key not in obsm:
            raise ToolError(
                "missing_spatial",
                f"section {key!r} is AnnData-like but has no "
                f"obsm[{spatial_key!r}]; the Scene's coordinates cannot be "
                "injected without mutating it",
                fix=f"add obsm[{spatial_key!r}] or pass the dict form",
            )
        own = scene.xform(table.frame).apply(
            np.asarray(obsm[spatial_key], np.float64))
        _agree(coords, own, f"section {key!r}'s obsm[{spatial_key!r}]")
        out[key] = data
    return out


def pair(scene, *, reference, section, spatial_key="spatial"):
    """``{"reference": data, "section": data}`` for ``stalocator`` / ``stamapper``.

    The two tools name their sides differently -- ``stalocator(ref, section)``
    and ``stamapper(data, *, reference=...)`` -- so a positional tuple would be
    wrong for one of them. The mapping is keyed by role; call
    ``stalocator(pair["reference"], pair["section"])`` or
    ``stamapper(pair["section"], reference=pair["reference"])``.

    The section is the side that needs coordinates. A dict section is copied
    with the Scene's coordinates under ``coords``; an AnnData-like section keeps
    its own ``obsm`` and the two are compared after the frame transform. The
    reference is passed through: those tools read its matrix, not a position.
    """
    scene = _require_scene(scene)
    if reference == section:
        raise ToolError(
            "invalid_data_type",
            f"reference and section are both {reference!r}",
            fix="name two tables: the dissociated reference and the spatial section",
        )
    missing = [key for key in (reference, section) if key not in scene.tables]
    if missing:
        if reference in missing:
            raise ToolError(
                "missing_reference",
                f"the Scene has no table {reference!r}; it has {sorted(scene.tables)}",
                fix="name the reference table's key, not the object attribute",
            )
        raise ToolError(
            "invalid_data_type",
            f"the Scene has no table {missing[0]!r}; it has {sorted(scene.tables)}",
            fix="name the section table's key, not the object attribute",
        )

    coords = _row_coords(scene, section, spatial_key)
    if coords is None:
        raise ToolError(
            "missing_spatial",
            f"section table {section!r} carries no coordinates",
            fix="bind it to an element, or store obsm['spatial'] / dict 'coords'",
        )
    if len(coords) != scene.rows(section):
        raise ToolError(
            "invalid_data_type",
            f"section {section!r} has {scene.rows(section)} rows but its "
            f"coordinates have {len(coords)}",
            fix="one coordinate row per spot",
        )

    data = scene.tables[section].data
    if isinstance(data, dict):
        data = {**data, "coords": coords}
    else:
        obsm = getattr(data, "obsm", None)
        if obsm is None or spatial_key not in obsm:
            raise ToolError(
                "missing_spatial",
                f"section {section!r} is AnnData-like but has no "
                f"obsm[{spatial_key!r}]; the Scene's coordinates cannot be "
                "injected without mutating it",
                fix=f"add obsm[{spatial_key!r}] or pass the dict form",
            )
        own = scene.xform(scene.tables[section].frame).apply(
            np.asarray(obsm[spatial_key], np.float64))
        _agree(coords, own, f"section {section!r}'s obsm[{spatial_key!r}]")
    return {"reference": scene.tables[reference].data, "section": data}


def single(scene, *, tool, spatial_key="spatial"):
    """The one table's data, for ``staligner`` / ``stax``.

    A multi-table Scene is refused, not concatenated: merging sections is a
    decision about genes, ids and a section column, and doing it silently would
    put the wrong cells in a domain.

    A table bound to an element contributes that element's coordinates to its
    dict form; an AnnData-like table keeps its own ``obsm`` (injection would
    mutate the caller). ``staligner`` still needs a section column and
    ``stax`` one section per call -- those are the tools' own contracts, named
    in the refusal's fix rather than guessed here.
    """
    scene = _require_scene(scene)
    if len(scene.tables) != 1:
        raise ToolError(
            "invalid_data_type",
            f"{tool} takes one table; this Scene has {len(scene.tables)} "
            f"({sorted(scene.tables)})",
            fix="merge the sections into one object with a section column "
                "(staligner), or call once per section (stax)",
        )
    table = scene.table
    data = table.data
    if not isinstance(data, dict):
        return data
    coords = _row_coords(scene, table.key, spatial_key)
    if coords is None:
        return data
    if len(coords) != scene.rows(table.key):
        raise ToolError(
            "invalid_data_type",
            f"table {table.key!r} has {scene.rows(table.key)} rows but its "
            f"coordinates have {len(coords)}",
            fix="one coordinate row per spot",
        )
    return {**data, "coords": coords}
