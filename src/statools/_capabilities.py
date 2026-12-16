"""What a scene can answer for, and which tools the data already satisfies.

The gap this closes is context, not reasoning: an agent handed a matrix and a
coordinate column can call any of the fourteen entry points, and the failure it
cannot see coming is a call that runs and answers the wrong question (a
partition on a section with no coordinates) or refuses after spending a fit
(too few spots). Both facts are in the object; neither was readable from it.

Two halves:

* ``table_capabilities`` reads what one table *has*. It looks at content -- a
  non-negative matrix, a coordinate array -- not at declarations, because a
  declaration that can disagree with the data is a second source of truth.
* ``answerable`` intersects that with what each tool *declares* it needs
  (``Card.capabilities``), per table: a tool is handed one object, so "the
  scene has counts and coords" is only meaningful when one table carries both.

The vocabulary is closed on purpose: an unknown token is a typo caught at
import, not a capability nobody checks. It is also deliberately small -- see
``GAPS`` for what it cannot say yet.
"""
from __future__ import annotations

import numpy as np

from statools._scene import table_array
from statools.prep import dense

#: The tokens a tool may declare. Each is an existence test on one table.
CAPABILITIES = frozenset({
    "counts",              # a table of non-negative expression values
    "coords",              # coordinates for those rows, in some frame
    "peaks",               # the feature axis is peaks, not genes
    "image",               # a raster the segmenter can read
    "labels",              # a categorical on the rows (measured or derived)
    "paired_modalities",   # two tables on one instance set
    "velocity_layers",     # spliced and unspliced counts side by side
    "homologs",            # a gene map between species
    "same_frame",          # two elements provably in one coordinate frame
})

#: Tokens no reader can produce yet: an element or an axis marker would have to
#: exist first. ``answerable`` marks them on a row so a caller can tell "the
#: data lacks this" from "this cannot be seen from here".
UNDERIVABLE = CAPABILITIES - {"counts", "coords", "velocity_layers",
                              "paired_modalities"}

#: What the vocabulary cannot express yet, and what that costs. Written down
#: because a clean ``answerable`` result over these would be a false comfort.
GAPS = (
    ("shared_vars: whether two tables' feature axes intersect by name. Without "
     "it two tables with disjoint genes are reported as answerable and refuse "
     "at call time (too_few_shared_genes)."),
    "multi_section: whether one call takes several sections or tables.",
    ("prior_labels: whether a categorical is measured or was written by a "
     "model; 'labels' accepts either."),
    ("ranges: 'counts' means non-negative, not raw -- a log-normalised matrix "
     "passes, because that is what the entry points themselves accept; 'coords' "
     "does not say 2-D or 3-D."),
    ("feature count: a table with one gene is reported as counts, though "
     "preprocessing refuses it (too_few_hvgs)."),
    ("tokens without a derivation: labels, peaks, image, homologs, same_frame "
     "-- a tool declaring one reports missing until the element or axis marker "
     "that carries it exists; answerable marks those rows 'unverifiable' so a "
     "caller can tell the two kinds of missing apart."),
)


def table_capabilities(scene, key) -> frozenset[str]:
    """The capabilities one table actually carries.

    Only what can be decided by looking. A capability this function cannot see
    is left out, not guessed: the tool then reports ``missing`` and the caller
    learns why instead of finding out at the first refusal.
    """
    table = scene.tables[key]
    have: set[str] = set()
    try:
        # ``dense`` materialises a sparse matrix properly and refuses a
        # non-numeric one; doing the numeric test outside that guard made an
        # unreadable table abort the whole report instead of skipping it.
        matrix = dense(table_array(table))
    except (TypeError, ValueError):
        matrix = None
    if matrix is not None and matrix.ndim == 2 and matrix.size \
            and np.isfinite(matrix).all() and float(matrix.min()) >= 0.0:
        have.add("counts")
    rows = scene.rows(key)
    if _has_coords(table, rows):
        have.add("coords")
    if _has_velocity(table, rows):
        have.add("velocity_layers")
    if _paired(scene, key):
        have.add("paired_modalities")
    return frozenset(have)


def scene_capabilities(scene) -> frozenset[str]:
    """The capabilities the scene as a whole carries, across its tables.

    Element coordinates do not count: no entry point reads them, so a Scene
    holding a ``Points`` element whose tables have no coordinates would
    otherwise report a capability no tool can use.
    """
    have: set[str] = set()
    for key in scene.tables:
        have |= table_capabilities(scene, key)
    return frozenset(have)


def _has_velocity(table, rows) -> bool:
    """Spliced and unspliced layers, on the same rows as the matrix."""
    layers = getattr(table.data, "layers", None)
    if not isinstance(layers, dict):
        return False
    for name in ("spliced", "unspliced"):
        layer = layers.get(name)
        if layer is None:
            return False
        shape = np.shape(layer)
        if len(shape) != 2 or shape[0] != rows:
            return False
    return True


def _paired(scene, key) -> bool:
    """Another table on the same instances, in the same row order.

    Same row *count* is not pairing: two unrelated sections of equal length
    would qualify, and a tool that needs paired modalities would then be
    reported as answerable and refuse later. Same *set* in a different order is
    not enough either: every entry point reads row ``i`` as one spot, so a
    different order is the silent misalignment this token is here to catch.
    ``Scene.aggregate`` can join by id, but no entry point consumes a join.
    """
    table = scene.tables[key]
    if table.region is None or table.instance is None:
        return False
    mine = list(np.asarray(table.instance))
    for other_key, other in scene.tables.items():
        if other_key == key or other.region != table.region:
            continue
        if other.instance is None:
            continue
        if list(np.asarray(other.instance)) == mine:
            return True
    return False


def _has_coords(table, rows) -> bool:
    """Coordinates on this table's rows, whichever input form carries them."""
    data = table.data
    if isinstance(data, dict):
        # The entry points read ``coords``, falling back to the spatial key.
        spatial = data.get("coords", data.get("spatial"))
    else:
        obsm = getattr(data, "obsm", None)
        spatial = obsm.get("spatial") if obsm is not None else None
    if spatial is None:
        return False
    try:
        spatial = np.asarray(spatial, np.float64)
    except (TypeError, ValueError):
        return False
    return (spatial.ndim == 2 and spatial.shape[0] == rows
            and spatial.shape[1] >= 2 and np.isfinite(spatial).all())


def answerable(scene) -> dict:
    """Can this scene answer each tool that declares what it needs?

    One row per (tool, table). ``state`` is ``ok`` when every declared
    capability is on that table and its row count clears the tool's own
    precondition, ``missing`` when a capability is absent (``missing`` names
    them), ``too_small`` when the data is of the right kind and below the
    threshold. Tools that have declared nothing are not reported as answerable
    -- they are listed under ``undeclared`` so the silence is visible. A scene
    with no tables gets one row per declared tool with ``table=None``: an empty
    scene answers nothing, and saying so beats an empty list that could be read
    as "nothing to check".
    """
    from statools._registry import TOOLS  # deferred: the registry imports cards

    tables = sorted(scene.tables)
    rows = []
    undeclared = []
    for tool_id in sorted(TOOLS):
        card = TOOLS[tool_id]["card"]
        declared = tuple(card.get("capabilities") or ())
        if not declared:
            undeclared.append(tool_id)
            continue
        minimum = card.get("min_instances")
        for key in tables or [None]:
            if key is None:
                have, n = frozenset(), 0
            else:
                have, n = table_capabilities(scene, key), scene.rows(key)
            missing = [token for token in declared if token not in have]
            if missing:
                state = "missing"
            elif minimum is not None and n < minimum:
                state = "too_small"
            else:
                state = "ok"
            rows.append({"tool": tool_id, "table": key, "state": state,
                         "missing": missing, "rows": n, "min_instances": minimum,
                         "unverifiable": [t for t in missing if t in UNDERIVABLE]})
    return {"tools": rows, "undeclared": undeclared}
