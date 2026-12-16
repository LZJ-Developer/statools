"""The container: a table placed in a named frame, and nothing else yet.

S1 of ADR 0006 adds structure, not capability, so the thing worth asserting is
that the structure is transparent: a tool handed a ``Scene`` must see exactly
what it saw before. The tests below therefore compare *through* the container
rather than describing it -- the same matrix reaches ``prepare``, and
``publish`` lands in the same ``uns`` -- and only then pin the rules a
container of one table would never exercise: duplicate element keys, a table in
an undeclared frame, a second root frame, and the ambiguity that a second
table creates.

Frames carry their transform into the parent, so the arithmetic has its own
tests here (``_xform`` is the module that holds it): a chain composes edge by
edge, a query can name the frame it wants, and a graph that cannot reach the
common frame is refused at construction.
"""
import numpy as np

from statools import Affine, Frame, Points, Scene, Table
from statools._state import publish
from statools.prep import prepare

COUNTS = np.array([[0.0, 1.0, 3.0, 2.0],
                   [0.0, 2.0, 6.0, 1.0],
                   [1.0, 0.0, 15.0, 4.0],
                   [2.0, 1.0, 0.0, 8.0]], np.float32)
COORDS = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])


class _AnnData:
    """The duck type every entry point already accepts: no anndata import."""

    def __init__(self):
        self.X = COUNTS.copy()
        self.layers = {"counts": COUNTS.copy()}
        self.obs = {}
        self.obsm = {"spatial": COORDS.copy()}
        self.var_names = np.array(["g0", "g1", "g2", "g3"])
        self.uns = {}


def test_wrap_is_one_table_in_the_common_frame():
    obj = _AnnData()
    scene = Scene.wrap(obj, key="spots")
    assert repr(scene) == ("Scene(tables=['spots'], elements=[], "
                          "frames=['global'], common='global')")
    assert scene.common == "global"
    assert scene.table.key == "spots" and scene.table.frame == "global"
    assert scene.table.data is obj
    # Idempotent, so an entry point can wrap whatever it was handed.
    assert Scene.wrap(scene, key="ignored") is scene


def test_scene_forwards_reads_and_writes_to_the_table():
    obj = _AnnData()
    scene = Scene.wrap(obj, key="spots")
    assert scene.X is obj.X
    assert scene.layers is obj.layers
    scene.uns["marker"] = 1
    assert obj.uns == {"marker": 1}, "a write through the Scene must land in the table"
    # A name the container does not define and the table does not have.
    assert not hasattr(scene, "no_such_field")
    # Every entry point probes optional fields as ``getattr(data, "n_vars", 0)``
    # and relies on the default; the forwarding must keep that true.
    assert getattr(Scene.wrap({"x": COUNTS}, key="spots"), "n_vars", 0) == 0
    assert getattr(scene, "var_names", None) is obj.var_names


def test_prepare_sees_the_same_matrix_through_a_scene():
    obj = _AnnData()
    direct = prepare(obj, n_hvg=2)
    through = prepare(Scene.wrap(obj, key="spots"), n_hvg=2)
    assert np.array_equal(through.x, direct.x)
    assert np.array_equal(through.counts, direct.counts)
    assert np.array_equal(through.coords, direct.coords)
    assert through.genes.tolist() == direct.genes.tolist()
    assert through.state == direct.state
    # The dict input form reaches the same branch through the container.
    arrays = {"x": COUNTS, "coords": COORDS}
    from_dict = prepare(Scene.wrap(arrays, key="spots"), n_hvg=2)
    from_plain = prepare(arrays, n_hvg=2)
    assert np.array_equal(from_dict.x, from_plain.x)
    assert np.array_equal(from_dict.coords, from_plain.coords)


def test_publish_on_a_scene_writes_the_table_provenance():
    obj = _AnnData()
    scene = Scene.wrap(obj, key="spots")
    publish(scene, "stagate", {"tool": "stagate", "status": "ok"})
    assert obj.uns["statools"]["tool"] == "stagate"
    assert "statools" not in scene.__dict__, "the Scene must not shadow the table"


def test_structural_rules_a_single_frame_scene_never_hits():
    # One element namespace. A dict gives uniqueness for free; the rule that
    # still needs enforcing is that the key and the table agree, so a lookup
    # by key cannot return a differently-named table.
    try:
        Scene(tables={"spots_2": Table(COUNTS, key="spots")},
              frames={"global": Frame("global")})
    except ValueError as exc:
        assert "spots" in str(exc)
    else:
        raise AssertionError("a table whose key disagrees with its name must be refused")
    # A table must sit in a frame that was declared.
    try:
        Scene(tables={"spots": Table(COUNTS, key="spots", frame="tissue")},
              frames={"global": Frame("global")})
    except ValueError as exc:
        assert "tissue" in str(exc)
    else:
        raise AssertionError("an undeclared frame must be refused")
    # Exactly one frame may be a root; the rest name their parent.
    try:
        Scene(frames={"global": Frame("global"), "tissue": Frame("tissue")})
    except ValueError as exc:
        assert "parent" in str(exc)
    else:
        raise AssertionError("a second root frame must be refused")
    # A parent must exist; a frame with a parent must also declare its map.
    try:
        Scene(frames={"global": Frame("global"),
                      "tissue": Frame("tissue", parent="section",
                                      xform=Affine.identity())})
    except ValueError as exc:
        assert "section" in str(exc)
    else:
        raise AssertionError("an undeclared parent must be refused")
    try:
        Frame("tissue", parent="global")
    except ValueError as exc:
        assert "xform" in str(exc)
    else:
        raise AssertionError("a frame with a parent must declare how to reach it")


def test_several_tables_make_the_single_table_shorthand_ambiguous():
    scene = Scene(tables={"a": Table(COUNTS, key="a"),
                          "b": Table(COUNTS, key="b")},
                  frames={"global": Frame("global")})
    assert sorted(scene.tables) == ["a", "b"]
    for call in (lambda: scene.table, lambda: scene.X):
        try:
            call()
        except ValueError as exc:
            assert "2 tables" in str(exc)
        except AttributeError as exc:
            assert "ambiguous" in str(exc)
        else:
            raise AssertionError("a two-table Scene must not answer for 'the' table")


# ------------------------------------------------------------ one section, two omics
# Same four spots, two modalities, and deliberately different row orders: ATAC
# lists the spots as s12, s13, s10, s11. The RNA table carries the domains.
SPOT_IDS = np.array([10, 11, 12, 13])
SPOT_XY = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])


def _modality(x, domain=None, instance=None):
    obj = _AnnData()
    obj.X = np.asarray(x, np.float64)
    obj.layers = {}
    obj.obsm = {}
    obj.var_names = np.arange(obj.X.shape[1])
    if domain is not None:
        obj.obs = {"domain": np.asarray(domain)}
    obj.instance = instance
    return obj


def _two_omics_scene():
    rna = _modality([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]],
                    domain=[0, 0, 1, 1], instance=SPOT_IDS)
    # ATAC rows are the spots in a different order: 12, 13, 10, 11.
    atac = _modality([[300.0], [400.0], [100.0], [200.0]],
                     instance=SPOT_IDS[[2, 3, 0, 1]])
    return Scene(
        tables={"rna": Table(rna, key="rna", region="spots", instance=rna.instance),
                "atac": Table(atac, key="atac", region="spots", instance=atac.instance)},
        elements={"spots": Points(SPOT_XY, ids=SPOT_IDS, key="spots")},
        frames={"global": Frame("global")},
    )


def test_adding_a_second_omics_table_needs_no_new_class_or_tool():
    scene = _two_omics_scene()
    assert sorted(scene.tables) == ["atac", "rna"]
    assert sorted(scene.elements) == ["spots"]
    # The partition lives on rna's rows; ATAC is aggregated by it through ids.
    out = scene.aggregate(scene.tables["atac"].data.X[:, 0], by="rna/domain", on="atac")
    assert out.categories.tolist() == [0, 1]
    assert out.counts.tolist() == [2, 2]
    # Domain 0 = spots 10, 11 = ATAC values 100, 200; domain 1 = 300, 400.
    assert out.values.tolist() == [150.0, 350.0]
    assert np.allclose(out.coords, [[0.0, 0.5], [1.0, 0.5]])


def test_aggregate_on_the_owning_table_is_a_groupby():
    scene = _two_omics_scene()
    out = scene.aggregate(scene.tables["rna"].data.X, by="domain", on="rna")
    # The bare column resolves because only rna carries it; two columns reduce
    # together, one row per category.
    assert out.categories.tolist() == [0, 1]
    assert np.allclose(out.values, [[1.5, 15.0], [3.5, 35.0]])
    assert out.counts.tolist() == [2, 2]
    # No callable: the default reducer is the mean.
    assert np.allclose(scene.aggregate([1.0, 3.0, 5.0, 7.0], by="domain",
                                       on="rna").values, [2.0, 6.0])


def test_a_binding_must_name_a_declared_region_and_known_instances():
    rna = _modality([[1.0], [2.0]], domain=[0, 1], instance=np.array([10, 11]))
    frames = {"global": Frame("global")}
    try:
        Scene(tables={"rna": Table(rna, key="rna", region="spots",
                                   instance=rna.instance)},
              frames=frames)
    except ValueError as exc:
        assert "spots" in str(exc)
    else:
        raise AssertionError("a table bound to an undeclared region must be refused")
    try:
        Scene(tables={"rna": Table(rna, key="rna", instance=rna.instance)},
              frames=frames)
    except ValueError as exc:
        assert "region" in str(exc)
    else:
        raise AssertionError("instance ids without a region must be refused")
    try:
        Scene(tables={"rna": Table(rna, key="rna", region="spots",
                                   instance=np.array([10, 99]))},
              elements={"spots": Points(SPOT_XY, ids=SPOT_IDS, key="spots")},
              frames=frames)
    except ValueError as exc:
        assert "99" in str(exc)
    else:
        raise AssertionError("an id outside the element must be refused")


def test_aggregate_refuses_rows_that_cannot_be_joined():
    scene = _two_omics_scene()
    try:
        scene.aggregate(np.zeros(3), by="rna/domain", on="atac")
    except ValueError as exc:
        assert "3" in str(exc) and "4" in str(exc)
    else:
        raise AssertionError("a row count that disagrees with the table must be refused")
    try:
        scene.aggregate(np.zeros(4), by="nope", on="atac")
    except ValueError as exc:
        assert "nope" in str(exc)
    else:
        raise AssertionError("an address naming no column must be refused")


# ------------------------------------------------------------ frames and transforms
# A section measured in pixels and one in microns are the same section when the
# scale says so. 2 px per micron, so half is the map from pixels into microns.
PIXELS = np.array([[2.0, 4.0], [6.0, 8.0]])
MICRONS = np.array([[1.0, 2.0], [3.0, 4.0]])


def _two_frame_scene():
    return Scene(
        elements={"px": Points(PIXELS, ids=np.array([0, 1]), key="px", frame="px"),
                  "um": Points(MICRONS, ids=np.array([0, 1]), key="um")},
        frames={"global": Frame("global"),
                "px": Frame("px", parent="global", xform=Affine.scale(0.5))},
    )


def test_two_frames_meet_in_the_common_one():
    scene = _two_frame_scene()
    assert np.allclose(scene.points("px"), MICRONS)
    assert np.allclose(scene.points("um"), MICRONS)
    # And a query can name the frame it wants the answer in.
    assert np.allclose(scene.points("um", frame="px"), PIXELS)
    assert np.allclose(scene.xform("px").apply(PIXELS), MICRONS)


def test_a_chain_composes_edge_by_edge():
    # px -> tile (half size) -> global (shifted right by 10 µm).
    scene = Scene(frames={"global": Frame("global"),
                          "tile": Frame("tile", parent="global",
                                        xform=Affine.translate(10.0, 0.0)),
                          "px": Frame("px", parent="tile", xform=Affine.scale(0.5))})
    # (2, 4) px -> (1, 2) tile -> (11, 2) µm.
    assert np.allclose(scene.xform("px").apply(np.array([[2.0, 4.0]])), [[11.0, 2.0]])
    assert np.allclose(scene.xform("global").apply(np.array([[1.0, 2.0]])), [[1.0, 2.0]])


def test_a_broken_frame_graph_is_refused_before_anything_is_drawn():
    frames = {"global": Frame("global")}
    # Two frames pointing at each other leave no root to read the scene in.
    try:
        Scene(frames={"global": Frame("global", parent="tile",
                                      xform=Affine.identity()),
                      "tile": Frame("tile", parent="global",
                                    xform=Affine.identity())},
              common="tile")
    except ValueError as exc:
        assert "root" in str(exc)
    else:
        raise AssertionError("a common frame with a parent must be refused")
    try:
        Scene(frames={**frames,
                      "a": Frame("a", parent="b", xform=Affine.identity()),
                      "b": Frame("b", parent="a", xform=Affine.identity())})
    except ValueError as exc:
        assert "loops" in str(exc)
    else:
        raise AssertionError("a frame cycle must be refused")


def test_aggregate_coordinates_are_in_the_common_frame():
    rna = _modality([[1.0], [2.0]], domain=[0, 1], instance=np.array([0, 1]))
    scene = Scene(
        tables={"rna": Table(rna, key="rna", region="px", instance=rna.instance)},
        elements={"px": Points(PIXELS, ids=np.array([0, 1]), key="px", frame="px")},
        frames={"global": Frame("global"),
                "px": Frame("px", parent="global", xform=Affine.scale(0.5))},
    )
    out = scene.aggregate(rna.X[:, 0], by="rna/domain", on="rna")
    # One instance per group, so the centroid is that spot's position in µm.
    assert np.allclose(out.coords, MICRONS)


def test_a_binding_is_by_id_or_not_at_all():
    frames = {"global": Frame("global")}
    element = {"spots": Points(SPOT_XY, ids=SPOT_IDS, key="spots")}
    # A table that names a region but carries no ids would have to fall back to
    # row position -- which is how a second modality reads the wrong label.
    try:
        Scene(tables={"t": Table(_modality([[1.0]] * 4), key="t", region="spots")},
              elements=element, frames=frames)
    except ValueError as exc:
        assert "ids" in str(exc)
    else:
        raise AssertionError("a region without instance ids must be refused")
    # One id per row, always: a short binding cannot be aligned to the matrix.
    try:
        Scene(tables={"t": Table(_modality([[1.0]] * 4), key="t", region="spots",
                                 instance=np.array([10, 11]))},
              elements=element, frames=frames)
    except ValueError as exc:
        assert "4 rows" in str(exc) and "2" in str(exc)
    else:
        raise AssertionError("a binding whose length disagrees with the rows must be refused")
    # NaN never equals itself, so a NaN id can never bind, and must be refused
    # where it is introduced rather than reported later as an unknown id.
    try:
        Points(SPOT_XY, ids=np.array([10.0, np.nan, 12.0, 13.0]), key="spots")
    except ValueError as exc:
        assert "NaN" in str(exc)
    else:
        raise AssertionError("a NaN id must be refused")
    # Mixed-type ids cannot be sorted; a duplicate among them must still be
    # reported as a ValueError naming the binding, not numpy's bare TypeError.
    try:
        Points(SPOT_XY, ids=np.array([10, "b", 10, 13], dtype=object), key="spots")
    except ValueError as exc:
        assert "ids" in str(exc)
    else:
        raise AssertionError("a duplicate id must be refused whatever its dtype")


def test_addresses_and_their_components_are_well_formed():
    # A key with '/' in it can never be written in '<table>/<column>'.
    try:
        Scene(tables={"a/b": Table(_modality([[1.0]]), key="a/b")},
              frames={"global": Frame("global")})
    except ValueError as exc:
        assert "/" in str(exc)
    else:
        raise AssertionError("a key containing '/' must be refused")
    # A grouping column is one label per row.
    scene = _two_omics_scene()
    scene.tables["rna"].data.obs["domain"] = np.array([[0], [0], [1], [1]])
    try:
        scene.aggregate(np.zeros(4), by="rna/domain", on="rna")
    except ValueError as exc:
        assert "2-D" in str(exc)
    else:
        raise AssertionError("a 2-D grouping column must be refused")


def test_a_transform_must_be_an_affine_and_must_be_invertible():
    try:
        Frame("px", parent="global", xform=np.eye(3))
    except ValueError as exc:
        assert "Affine" in str(exc)
    else:
        raise AssertionError("a non-Affine xform must be refused")
    try:
        Affine.scale(0.0).inverse()
    except ValueError as exc:
        assert "singular" in str(exc)
    else:
        raise AssertionError("a singular transform has no inverse")


def test_copying_a_scene_copies_the_container_not_the_table():
    import copy
    scene = Scene.wrap(_AnnData(), key="spots")
    twin = copy.deepcopy(scene)
    assert isinstance(twin, Scene) and twin.table.data is not scene.table.data
