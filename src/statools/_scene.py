"""The container the entry points read: tables placed in named frames.

An AnnData-shaped object holds a matrix and a coordinate column, and every
current entry point is happy with exactly that. What it cannot say is *where*
those coordinates are: two objects from two modalities carry no way to state
whether their rows are in one coordinate system or two. That fact is the
reason this module exists; ``_xform`` holds the arithmetic that relates the
frames.

Four judgement calls, each of which could have gone the other way:

* **A table wraps the object rather than replacing it.** ``Table.data`` is the
  AnnData-like object or the ``{"x": ...}`` dict the tool already understands;
  ``Scene`` forwards *reads* of undefined attributes to it, so a tool written
  against ``.X`` / ``.layers`` / ``.obsm`` / ``.obs`` / ``.uns`` keeps working
  untouched. Writes are not forwarded: a run writes into the table's own
  containers, through ``.uns`` or a tool's ``publish``, which is where the
  result already landed before this container existed.
* **Identity lives on the instances, not on a table's rows.** An assay that
  measures two omics on one section ("RNA + ATAC on the same spots") is one
  set of instances and two tables, possibly listing the spots in different
  orders. Binding rows to ``Points.ids`` makes that join a lookup rather than
  an assumption about row order.
* **A binding is by id or not at all.** A table that names a region must carry
  one id per row; there is no positional fallback, because a fallback is
  exactly how a second modality silently reads the wrong spot's label.
* **Element keys are one namespace.** Two tables cannot share a name, and no
  key may contain ``/`` -- a name that means two things, or that cannot be
  written in an address, is not an address.
"""
from dataclasses import dataclass, field

import numpy as np

from statools._xform import Affine, Frame


def table_array(table):
    """A table's matrix, whichever form its data takes, unconverted.

    Sparse input stays sparse: ``np.asarray`` on a CSR matrix yields a 0-d
    object array, which would read as "no counts" for every sparse section.
    Callers that need numbers convert with ``prep.dense``.
    """
    data = table.data
    return data["x"] if isinstance(data, dict) else data.X


def _unique_ids(ids, where):
    """``ids`` if they are 1-D and distinct, else a ValueError naming ``where``.

    Uniqueness is decided without sorting when the dtype is object: numpy's
    sort raises a bare TypeError on mixed types, and "int and str cannot be
    compared" does not tell the caller which binding they got wrong.
    """
    ids = np.asarray(ids)
    if ids.ndim != 1:
        raise ValueError(f"{where}: ids must be 1-D, got shape {ids.shape}")
    if ids.dtype == object:
        seen = set()
        for value in ids.tolist():
            if value in seen:
                raise ValueError(f"{where}: ids are not unique")
            seen.add(value)
    elif np.unique(ids).size != ids.size:
        raise ValueError(f"{where}: ids are not unique")
    if np.issubdtype(ids.dtype, np.floating) and not np.isfinite(ids).all():
        raise ValueError(f"{where}: ids contain NaN or inf")
    return ids


@dataclass
class Table:
    """One matrix on shared rows, placed in one frame.

    ``data`` is not copied or adapted: it stays the object it was, so a caller
    can go on using it before and after the tool sees it. ``region`` and
    ``instance`` bind the rows to a geometry element: ``instance`` holds the
    stable id of the instance each row describes, and ``region`` names the
    element those ids belong to. Two tables may list the same ids in different
    orders -- that is the point of binding by id rather than by row number, and
    it is what lets a second modality join the first without reordering
    anything.
    """

    data: object
    key: str
    frame: str = "global"
    region: str | None = None
    instance: np.ndarray | None = None

    def __post_init__(self):
        if self.instance is not None:
            self.instance = np.asarray(self.instance)


@dataclass
class Points:
    """A set of named points in one frame: the instance identity tables bind to.

    ``ids`` are the stable names -- a spot barcode, a cell id, a capture index.
    They are what a partition is *about*: a domain number is a value on
    instances, not on a particular table's rows.
    """

    xy: np.ndarray
    key: str
    ids: np.ndarray | None = None
    frame: str = "global"

    def __post_init__(self):
        xy = np.asarray(self.xy, np.float64)
        if xy.ndim != 2 or xy.shape[1] != 2:
            raise ValueError(f"Points {self.key!r}: xy must be (n, 2), got {xy.shape}")
        if not np.isfinite(xy).all():
            raise ValueError(f"Points {self.key!r}: xy has non-finite coordinates")
        if self.ids is None:
            ids = np.arange(xy.shape[0])
        else:
            ids = _unique_ids(self.ids, f"Points {self.key!r}")
            if ids.shape[0] != xy.shape[0]:
                raise ValueError(
                    f"Points {self.key!r}: ids must be one per point "
                    f"({ids.shape[0]} ids for {xy.shape[0]} points)")
        self.xy = xy
        self.ids = ids


@dataclass
class Aggregate:
    """The result of grouping instances by a categorical and reducing.

    ``values`` is one row per category in sorted ``categories`` order; ``coords``
    is the category's centroid, in the common frame, so a figure can draw it
    without re-deriving anything.
    """

    categories: np.ndarray
    values: np.ndarray
    counts: np.ndarray
    coords: np.ndarray | None = None


@dataclass
class Scene:
    """Tables plus the geometry and frames they live in.

    A Scene built by ``wrap`` has one table in one frame, which is all the
    current fourteen tools need. The fuller shape is the one a same-section
    multi-omics assay arrives in: one instance set (``elements``) and a table
    per measured modality, each bound to those instances by id. Adding a
    modality then adds a table and nothing else -- no new class, no tool
    change, no reordering of anything already present.

    Construction validates every reference once; there are no setter methods,
    so a built Scene's structure does not change. What a run produces is
    written into ``Table.data``, which is where it already landed.
    """

    tables: dict[str, Table] = field(default_factory=dict)
    frames: dict[str, Frame] = field(default_factory=dict)
    common: str = "global"
    elements: dict[str, Points] = field(default_factory=dict)

    def __post_init__(self):
        if self.common not in self.frames:
            raise ValueError(f"common frame {self.common!r} is not declared")
        for name, frame in self.frames.items():
            if frame.name != name:
                raise ValueError(f"frame key {name!r} does not match Frame.name {frame.name!r}")
            if frame.parent is None and name != self.common:
                raise ValueError(f"frame {name!r} has no parent; only the common frame may")
        self._check_chains()
        for key, element in self.elements.items():
            if element.key != key:
                raise ValueError(f"element key {key!r} does not match its name {element.key!r}")
            if "/" in key:
                raise ValueError(f"element key {key!r} contains '/', which addresses use")
            if element.frame not in self.frames:
                raise ValueError(f"element {key!r} sits in undeclared frame {element.frame!r}")
        for key, table in self.tables.items():
            if table.key != key:
                raise ValueError(f"table key {key!r} does not match Table.key {table.key!r}")
            if "/" in key:
                raise ValueError(f"table key {key!r} contains '/', which addresses use")
            if key in self.elements:
                raise ValueError(f"{key!r} names both an element and a table")
            if table.frame not in self.frames:
                raise ValueError(f"table {key!r} sits in undeclared frame {table.frame!r}")
            if table.region is None:
                if table.instance is not None:
                    raise ValueError(
                        f"table {key!r} carries instance ids but names no region")
                continue
            if table.region not in self.elements:
                raise ValueError(
                    f"table {key!r} binds to undeclared region {table.region!r}")
            if table.instance is None:
                raise ValueError(
                    f"table {key!r} names region {table.region!r} but carries no "
                    "instance ids; a binding is by id, never by row position")
            ids = _unique_ids(table.instance, f"table {key!r}")
            rows = np.shape(table_array(table))[0]
            if ids.shape[0] != rows:
                raise ValueError(
                    f"table {key!r} has {rows} rows but binds {ids.shape[0]} "
                    "instance ids")
            known = set(np.asarray(self.elements[table.region].ids).tolist())
            unknown = [i for i in ids.tolist() if i not in known]
            if unknown:
                raise ValueError(
                    f"table {key!r} binds ids not in {table.region!r}: "
                    f"{sorted(unknown, key=str)[:5]}")

    def _check_chains(self):
        """Every frame's parent chain must terminate at the common frame.

        A cycle would make "map into the common frame" loop forever, and a
        frame whose chain stops somewhere else has no path to the coordinates
        the rest of the scene is read in. Both are structural, so both are
        refused at construction rather than discovered by a drawing.
        """
        if self.frames[self.common].parent is not None:
            raise ValueError(f"the common frame {self.common!r} must be the root")
        for name in self.frames:
            seen = {name}
            cur = name
            while cur != self.common:
                frame = self.frames[cur]
                if frame.parent is None:
                    raise ValueError(
                        f"frame {name!r} does not descend from {self.common!r}: "
                        f"{cur!r} is a root")
                cur = frame.parent
                if cur in seen:
                    raise ValueError(f"frame chain from {name!r} loops at {cur!r}")
                if cur not in self.frames:
                    raise ValueError(
                        f"frame {name!r} reaches undeclared frame {cur!r}")
                seen.add(cur)

    @classmethod
    def wrap(cls, data, *, key=None, frame="global", common="global"):
        """The single-table, single-frame Scene around ``data``.

        ``key`` is required: it is the name the table's coordinates and
        results are addressed by (``f"{key}/domain"``), so a default would
        decide an address for the caller -- exactly the silent assumption this
        model exists to remove.

        Idempotent: wrapping a Scene returns it, so an entry point can call
        ``wrap`` on whatever it was handed without first asking what it is.
        """
        if isinstance(data, cls):
            return data
        if key is None:
            raise TypeError(
                "Scene.wrap needs a name for the table: pass key=... (it is "
                "the address its coordinates and results are found by)")
        return cls(tables={key: Table(data, key=key, frame=frame)},
                   frames={common: Frame(common)},
                   common=common)

    @property
    def table(self) -> Table:
        """The only table. Raises when a Scene has zero or several."""
        if len(self.tables) != 1:
            raise ValueError(
                f"this Scene has {len(self.tables)} tables; name one explicitly: "
                f"{sorted(self.tables)}")
        return next(iter(self.tables.values()))

    @property
    def n_instances(self):
        """How many instances the scene has, if it can say.

        The instance set is the scene's identity, so it is counted there when
        one exists; without one, the widest table is the best available
        answer. This is the *scene's* size: a tool is handed one table, and
        whether that table is large enough is a question about the table.
        """
        if self.elements:
            return max(len(np.asarray(e.ids)) for e in self.elements.values())
        if self.tables:
            return max(int(np.shape(table_array(t))[0]) for t in self.tables.values())
        return 0

    def rows(self, key):
        """How many rows one table has, without materialising it."""
        try:
            matrix = table_array(self.tables[key])
        except (AttributeError, KeyError, TypeError):
            raise ValueError(
                f"table {key!r} carries no matrix: expected .X or a dict with 'x'"
            ) from None
        return int(np.shape(matrix)[0])

    def xform(self, frame):
        """The map from ``frame`` into the common frame."""
        if frame not in self.frames:
            raise ValueError(f"{frame!r} is not a frame of this scene; "
                             f"have {sorted(self.frames)}")
        out = Affine.identity()
        cur = frame
        while cur != self.common:
            node = self.frames[cur]
            out = out.compose(node.xform)
            cur = node.parent
        return out

    def points(self, element, *, frame=None):
        """An element's coordinates in ``frame`` (default: the common frame)."""
        if element not in self.elements:
            raise ValueError(f"{element!r} is not an element of this scene; "
                             f"have {sorted(self.elements)}")
        node = self.elements[element]
        out = self.xform(node.frame)
        if frame is not None and frame != self.common:
            out = out.compose(self.xform(frame).inverse())
        return out.apply(node.xy)

    def _instance_ids(self, key):
        """``(n_rows, ids)`` for a table.

        A bound table's ids are the binding itself, so a table that names a
        region always has them (``__post_init__`` refuses the alternative);
        an unbound table's rows are their own instances, numbered in order.
        """
        table = self.tables[key]
        if table.instance is not None:
            ids = np.asarray(table.instance)
            return len(ids), ids
        n = self.rows(key)
        return n, np.arange(n)

    def aggregate(self, values, by, *, on=None, agg=np.mean):
        """Reduce ``values`` per category of ``by``, joining tables by instance.

        ``values`` is one row per instance of table ``on`` (default: the table
        ``by`` names). ``by`` is an address ``"<table>/<obs column>"``; the bare
        column name is accepted when exactly one table carries it. When ``on``
        differs from the table owning ``by``, rows are matched by instance id,
        so two tables measured on the same spots may list them in any order --
        which is the whole reason the binding exists.

        ``agg`` is a callable reducing along axis 0; the default is the mean.
        """
        owner, column = self._address(by)
        obs = getattr(self.tables[owner].data, "obs", None)
        if obs is None or column not in obs:
            raise ValueError(f"{owner!r} has no obs column {column!r}")
        labels = np.asarray(obs[column])
        if labels.ndim != 1:
            raise ValueError(
                f"{by!r} is {labels.ndim}-D; a grouping needs one label per row")
        owner_n, owner_ids = self._instance_ids(owner)
        if labels.shape[0] != owner_n:
            raise ValueError(
                f"{by!r} has {labels.shape[0]} entries but {owner!r} has {owner_n} rows")

        values = np.asarray(values, np.float64)
        source = owner if on is None else on
        if source not in self.tables:
            raise ValueError(f"{source!r} names no table; have {sorted(self.tables)}")
        source_n, source_ids = self._instance_ids(source)
        if values.ndim == 0 or values.shape[0] != source_n:
            raise ValueError(
                f"values has {values.shape[0] if values.ndim else 1} rows "
                f"but {source!r} has {source_n}")
        if source_n == 0:
            raise ValueError(f"aggregate got no rows from {source!r}")
        if source == owner:
            rows = np.arange(source_n)
        else:
            where = {i: k for k, i in enumerate(owner_ids.tolist())}
            missing = [i for i in source_ids.tolist() if i not in where]
            if missing:
                raise ValueError(
                    f"{source!r} carries instances {owner!r} does not: "
                    f"{sorted(missing, key=str)[:5]}")
            rows = np.array([where[i] for i in source_ids.tolist()], dtype=np.intp)

        joined = labels[rows]
        categories, inverse = np.unique(joined, return_inverse=True)
        reduced = np.stack([agg(values[inverse == g], axis=0)
                            for g in range(categories.size)])
        return Aggregate(
            categories=categories,
            values=reduced,
            counts=np.bincount(inverse, minlength=categories.size),
            coords=self._centroids(source, inverse, categories.size),
        )

    def _address(self, by):
        """``(table key, obs column)`` from ``"table/column"`` or a bare column."""
        if not isinstance(by, str):
            raise TypeError(f"aggregate needs a string address, got {type(by).__name__}")
        if "/" in by:
            owner, column = by.split("/", 1)
            if owner not in self.tables:
                raise ValueError(f"{by!r} names no table; have {sorted(self.tables)}")
            return owner, column
        owners = [key for key, table in self.tables.items()
                  if by in getattr(getattr(table.data, "obs", None), "keys", list)()]
        if len(owners) != 1:
            state = "absent from every table" if not owners else "carried by several"
            raise ValueError(f"{by!r} is {state}; write '<table>/{by}'; "
                             f"tables: {sorted(self.tables)}")
        return owners[0], by

    def _centroids(self, source, inverse, n_groups):
        """Mean position of each group, in the common frame.

        The element's own frame is not the one a figure should draw on: two
        elements measured in pixels and in microns share a common frame, so
        every coordinate this module hands out is expressed there.
        """
        table = self.tables[source]
        if table.region is None:
            return None
        element = self.elements[table.region]
        xy = self.points(table.region)
        where = {i: k for k, i in enumerate(np.asarray(element.ids).tolist())}
        _, source_ids = self._instance_ids(source)
        xy = xy[[where[i] for i in source_ids.tolist()]]
        return np.stack([xy[inverse == g].mean(axis=0) for g in range(n_groups)])

    def __getattr__(self, name):
        # Reached only for names Scene does not define. Forward reads to the
        # single table's data so the pre-Scene duck type (.X, .layers, .obs,
        # .uns) still resolves; with several tables the attribute is
        # ambiguous. Dunders are never forwarded: a copy, a pickle or a repr
        # asking the container for a protocol method must not receive the
        # wrapped object's.
        if name.startswith("__"):
            raise AttributeError(name)
        tables = self.__dict__.get("tables")
        if not tables:
            raise AttributeError(name)
        if len(tables) != 1:
            raise AttributeError(
                f"{name!r} is ambiguous: the Scene has tables {sorted(tables)}")
        return getattr(next(iter(tables.values())).data, name)

    def __repr__(self):
        return (f"Scene(tables={sorted(self.tables)}, elements={sorted(self.elements)}, "
                f"frames={sorted(self.frames)}, common={self.common!r})")
