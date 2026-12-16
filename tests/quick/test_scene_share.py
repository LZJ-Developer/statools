"""Can the six multi-input tools share one Scene without changing a kernel?

SpatialData's motivation is not "replace AnnData's matrix"; it is that one
table and one coordinate column cannot say *which* table a coordinate belongs
to. The container (``Scene``) can say it; this test asks whether the entry
points can read it. The answer is per shape, not per tool:

* a modality mapping (stamo, stacame) -- pass the tables through, resolve the
  shared coordinates, refuse a different row order by name;
* a reference/section pair (stalocator, stamapper) -- inject the Scene's
  coordinates into the dict form, check them against the AnnData-like form;
* one table (staligner, stax) -- pass it through, refuse a multi-table Scene
  with the merge decision spelled out.

The refusals are the deliverable as much as the successes: a resolver that
silently reordered rows would write each spot's label onto another spot.
"""
import numpy as np

from statools import Frame, Points, Scene, Table
from statools._capabilities import table_capabilities
from statools._scene_inputs import modalities, pair, sections, single
from statools.errors import ToolError


class _Data:
    """The duck type every entry point accepts: no anndata import."""

    def __init__(self, n=4, coords=None):
        self.X = np.ones((n, 3), np.float32)
        self.layers = {}
        self.obs = {}
        self.obsm = {} if coords is None else {"spatial": np.asarray(coords, float)}
        self.uns = {}


IDS = np.array(["c0", "c1", "c2", "c3"])
POINTS = np.array([[0, 0], [1, 0], [2, 0], [3, 0]], float)
ROWS = np.array(["c2", "c0", "c1", "c3"])


def _scene(order=ROWS, atac_order=None):
    rna = {"x": np.ones((4, 3), np.float32)}
    atac = {"x": np.ones((4, 2), np.float32)}
    atac_ids = atac_order if atac_order is not None else order
    return Scene(
        tables={
            "rna": Table(rna, key="rna", region="spots", instance=np.asarray(order)),
            "atac": Table(atac, key="atac", region="spots",
                          instance=np.asarray(atac_ids)),
        },
        elements={"spots": Points(POINTS, key="spots", ids=IDS)},
        frames={"global": Frame("global")},
    )


def test_modalities_passes_tables_through_in_the_anchor_row_order():
    scene = _scene()
    mapping, coords = modalities(scene)
    assert list(mapping) == ["rna", "atac"]
    assert mapping["rna"] is scene.tables["rna"].data
    # The element's ids are c0..c3; the tables list c2,c0,c1,c3. The shared
    # coordinates must arrive in the tables' order, or row i is another spot.
    np.testing.assert_allclose(coords, [[2, 0], [0, 0], [1, 0], [3, 0]])


def test_two_tables_in_different_orders_are_refused_by_name():
    scene = _scene(atac_order=ROWS[::-1])
    try:
        modalities(scene)
    except ToolError as exc:
        assert exc.code == "invalid_data_type"
        assert "rna" in exc.message and "atac" in exc.message
        assert "different orders" in exc.message
        assert "row i" in exc.fix
    else:
        raise AssertionError("a different row order must not pass silently")
    # The capability token agrees: no entry point consumes a join by id, so
    # the pairing it reports must be the row-aligned one.
    assert "paired_modalities" not in table_capabilities(scene, "rna")


def test_sections_keep_each_sections_own_coordinates():
    # stacame's own doctest pairs a 70-spot mouse section with a 60-spot human
    # one; they are not one spot set. Each section's coordinates must survive,
    # or its radius graph is built on the other species' positions.
    mouse = np.column_stack([np.arange(70), np.zeros(70)])
    human = np.column_stack([np.arange(60), np.ones(60)])
    scene = Scene(
        tables={
            "mouse": Table({"x": np.ones((70, 3), np.float32), "coords": mouse},
                           key="mouse"),
            "human": Table({"x": np.ones((60, 3), np.float32), "coords": human},
                           key="human"),
        },
        frames={"global": Frame("global")},
    )
    out = sections(scene)
    assert out["mouse"] is not scene.tables["mouse"].data
    np.testing.assert_allclose(scene.tables["mouse"].data["coords"], mouse)
    np.testing.assert_allclose(out["mouse"]["coords"], mouse)
    np.testing.assert_allclose(out["human"]["coords"], human)
    assert not np.allclose(out["mouse"]["coords"][:60], out["human"]["coords"])
    # The returned dict is a copy: editing it cannot reach the caller's array.
    out["mouse"]["coords"][0, 0] = 999
    assert scene.tables["mouse"].data["coords"][0, 0] == 0

    # A section with no coordinates is refused by name, not silently given the
    # other section's.
    scene.tables["human"].data = {"x": np.ones((60, 3), np.float32)}
    try:
        sections(scene)
    except ToolError as exc:
        assert exc.code == "missing_spatial"
        assert "human" in exc.message
    else:
        raise AssertionError("a section without coordinates must be refused")


def test_pair_is_keyed_by_role_not_position():
    import inspect

    from statools.stalocator import stalocator
    from statools.stamapper import stamapper

    args = pair(_scene(), reference="rna", section="atac")
    assert set(args) == {"reference", "section"}
    # stamapper(data, *, reference=...); stalocator(ref, section).
    assert inspect.signature(stamapper).bind(
        args["section"], reference=args["reference"]
    ).arguments["reference"] is args["reference"]
    assert inspect.signature(stalocator).bind(
        args["reference"], args["section"]
    ).arguments["ref"] is args["reference"]


def test_pair_injects_the_section_coordinates_and_leaves_the_reference_alone():
    scene = _scene()
    ref = scene.tables["rna"].data
    section = pair(scene, reference="rna", section="atac")["section"]
    assert section is not scene.tables["atac"].data
    assert "coords" not in scene.tables["atac"].data
    np.testing.assert_allclose(section["coords"], [[2, 0], [0, 0], [1, 0], [3, 0]])
    assert scene.tables["rna"].data is ref


def test_pair_checks_an_anndata_section_against_the_scene_coordinates():
    scene = _scene()
    anndata = _Data(coords=np.array([[2, 0], [0, 0], [1, 0], [3, 0]]))
    scene.tables["atac"].data = anndata
    data = pair(scene, reference="rna", section="atac")["section"]
    assert data is anndata
    assert isinstance(data, _Data)

    scene.tables["atac"].data = _Data(coords=np.zeros((4, 2)))
    try:
        pair(scene, reference="rna", section="atac")
    except ToolError as exc:
        assert exc.code == "coordinate_frame_mismatch"
        assert "atac" in exc.message
    else:
        raise AssertionError("disagreeing coordinates must be refused")


def test_single_injects_the_elements_coordinates_into_a_dict():
    data = {"x": np.ones((4, 3), np.float32)}
    scene = Scene(
        tables={"spots": Table(data, key="spots", region="points", instance=IDS)},
        elements={"points": Points(POINTS, key="points", ids=IDS)},
        frames={"global": Frame("global")},
    )
    out = single(scene, tool="stax")
    assert out is not data
    assert "coords" not in data, "the caller's dict is not mutated"
    np.testing.assert_allclose(out["coords"], POINTS)


def test_single_refuses_to_concat_two_sections():
    obj = _Data()
    assert single(Scene.wrap(obj, key="spots"), tool="stax") is obj

    scene = _scene()
    try:
        single(scene, tool="staligner")
    except ToolError as exc:
        assert exc.code == "invalid_data_type"
        assert "rna" in exc.message and "atac" in exc.message
        assert "section column" in exc.fix
    else:
        raise AssertionError("a two-table Scene is not one staligner input")

def test_modalities_refuses_two_regions_even_when_the_ids_match():
    # Same ids, same row count, different points: positional agreement is not
    # an instance set. stamo would otherwise join two unrelated geometries.
    shifted = POINTS + 10
    scene = Scene(
        tables={
            "rna": Table({"x": np.ones((4, 3), np.float32)}, key="rna",
                         region="rna_spots", instance=IDS),
            "atac": Table({"x": np.ones((4, 2), np.float32)}, key="atac",
                          region="atac_spots", instance=IDS),
        },
        elements={
            "rna_spots": Points(POINTS, key="rna_spots", ids=IDS),
            "atac_spots": Points(shifted, key="atac_spots", ids=IDS),
        },
        frames={"global": Frame("global")},
    )
    try:
        modalities(scene)
    except ToolError as exc:
        assert exc.code == "invalid_data_type"
        assert "one instance set" in exc.message
        assert "sections()" in exc.fix
    else:
        raise AssertionError("two geometries must not be treated as one spot set")
