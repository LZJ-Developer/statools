"""The capability vocabulary: what one table has, and which tool that satisfies.

S4's question is the agent's question -- "what can this object answer?" -- so
the tests are written as that question, not as coverage of a helper. Three
properties carry most of the value:

* the answer is **per table**, because a tool is handed one object: a scene
  with counts on one table and coordinates on another answers nothing;
* the answer is **content-derived**, so a negative matrix is not counts, a
  sparse matrix still is, and coordinates that belong to an element no entry
  point reads do not count as coordinates;
* the silence is **visible**: tools that have declared nothing appear under
  ``undeclared`` rather than being quietly omitted.
"""
import numpy as np

from statools import Frame, Points, Scene, Table, answerable
from statools._capabilities import CAPABILITIES, scene_capabilities, table_capabilities
from statools._cards import CARDS, Card


class _Data:
    def __init__(self, n=150, spatial=True, negative=False, dtype=np.float32):
        self.X = np.ones((n, 3), dtype)
        self.X[0, 0] = -1 if negative else 1
        self.obs = {}
        self.obsm = {"spatial": np.zeros((n, 2))} if spatial else {}
        self.uns = {}


def _scene(n=150, spatial=True, negative=False):
    return Scene.wrap(_Data(n, spatial, negative), key="spots")


def _two_table_scene():
    """Two modalities over one instance set, ids bound and equal."""
    ids = np.arange(150)
    rna, atac = _Data(n=150), _Data(n=150)
    return Scene(
        tables={"rna": Table(rna, key="rna", region="spots", instance=ids),
                "atac": Table(atac, key="atac", region="spots", instance=ids)},
        elements={"spots": Points(np.zeros((150, 2)), key="spots", ids=ids)},
        frames={"global": Frame("global")},
    )


def test_one_call_lists_what_the_section_can_answer():
    result = answerable(_scene())
    by_tool = {row["tool"]: row for row in result["tools"]}
    assert result["undeclared"] == []          # every tool has declared
    assert len(by_tool) == 14
    # A 150-spot section with coordinates and counts answers seven of them.
    assert by_tool["stagate"]["state"] == "ok"
    assert by_tool["stagate"]["rows"] == 150 and by_tool["stagate"]["min_instances"] == 100
    assert sorted(t for t, r in by_tool.items() if r["state"] == "ok") == [
        "stadiffuser", "stagate", "stage", "stalocator", "stamarker", "stavag", "stax"]
    # The other seven say exactly what is absent, and which absences this
    # reader cannot see through at all.
    assert by_tool["seareg"]["missing"] == ["peaks"]
    assert by_tool["seareg"]["unverifiable"] == ["peaks"]
    assert by_tool["stamo"]["missing"] == ["paired_modalities"]
    assert by_tool["stamo"]["unverifiable"] == []


def test_missing_beats_too_small_and_names_what_is_absent():
    # No coordinates, and only 50 rows: the actionable answer is the missing
    # capability, so that is what the row says.
    def stagate_row(scene):
        return next(r for r in answerable(scene)["tools"] if r["tool"] == "stagate")

    row = stagate_row(_scene(n=50, spatial=False))
    assert row["state"] == "missing" and row["missing"] == ["coords"]
    # With coordinates, size is the only remaining objection.
    assert stagate_row(_scene(n=50))["state"] == "too_small"


def test_capabilities_are_per_table_not_a_union():
    # Counts on one table, coordinates on another: neither can answer stagate.
    # The coordinate-only table must carry nothing countable, so its matrix is
    # made unreadable rather than merely negative.
    float_nan = _Data(spatial=True)
    float_nan.X[0, 0] = np.nan
    scene = Scene(tables={
        "rna": Table(_Data(spatial=False), key="rna"),
        "spots": Table(float_nan, key="spots"),
    }, frames={"global": Frame("global")})
    rows = {(r["tool"], r["table"]): r for r in answerable(scene)["tools"]}
    assert rows[("stagate", "rna")]["state"] == "missing"
    assert rows[("stagate", "rna")]["missing"] == ["coords"]
    assert rows[("stagate", "spots")]["state"] == "missing"
    assert rows[("stagate", "spots")]["missing"] == ["counts"]


def test_every_row_size_is_measured_on_that_table():
    big = _Data(n=5000)
    small = _Data(n=50)
    scene = Scene(tables={"big": Table(big, key="big"),
                          "small": Table(small, key="small")},
                  frames={"global": Frame("global")})
    rows = {r["table"]: r for r in answerable(scene)["tools"]}
    assert rows["big"]["state"] == "ok" and rows["big"]["rows"] == 5000
    assert rows["small"]["state"] == "too_small" and rows["small"]["rows"] == 50


def test_content_decides_not_declarations():
    assert table_capabilities(_scene(), "spots") == frozenset({"counts", "coords"})
    # A negative value is not a count; a section claiming counts would refuse
    # at call time, which is exactly what answerable exists to avoid.
    assert table_capabilities(_scene(negative=True), "spots") == frozenset({"coords"})
    # Neither is a matrix that cannot be read at all -- and one bad table must
    # not abort the report for the others.
    junk = Scene.wrap({"x": np.array([["a", "b"], ["c", "d"]], dtype=object)},
                      key="junk")
    assert table_capabilities(junk, "junk") == frozenset()
    assert answerable(junk)["tools"][0]["state"] == "missing"


def test_sparse_counts_are_detected():
    from tests.quick._runner import require

    require("scipy")
    # Sparse counts are counts: np.asarray(csr) is a 0-d object array, so the
    # reader must go through prep.dense rather than materialising it itself.
    from scipy import sparse
    sparse_scene = Scene(tables={"t": Table(
        {"x": sparse.csr_matrix(np.ones((120, 3)))}, key="t")},
        frames={"global": Frame("global")})
    assert "counts" in table_capabilities(sparse_scene, "t")


def test_element_coordinates_are_not_table_coordinates():
    # stagate reads obsm, not the element; a scene whose coordinates live only
    # on a Points element must not claim coords.
    scene = Scene(
        tables={"t": Table(_Data(spatial=False), key="t")},
        elements={"spots": Points(np.zeros((150, 2)), key="spots",
                                  ids=np.arange(150))},
        frames={"global": Frame("global")},
    )
    assert table_capabilities(scene, "t") == frozenset({"counts"})
    assert scene_capabilities(scene) == frozenset({"counts"})


def test_spliced_and_unspliced_layers_are_velocity_data():
    layers = {"spliced": np.ones((150, 3)), "unspliced": np.ones((150, 3))}
    scene = _scene()
    scene.table.data.layers = layers
    assert "velocity_layers" in table_capabilities(scene, "spots")
    # One layer alone is not; nor is a layer on a different row count.
    scene.table.data.layers = {"spliced": np.ones((150, 3))}
    assert "velocity_layers" not in table_capabilities(scene, "spots")
    scene.table.data.layers = {"spliced": np.ones((150, 3)),
                               "unspliced": np.ones((149, 3))}
    assert "velocity_layers" not in table_capabilities(scene, "spots")


def test_two_tables_on_one_instance_set_are_paired():
    scene = _two_table_scene()
    assert "paired_modalities" in table_capabilities(scene, "rna")
    assert "paired_modalities" in table_capabilities(scene, "atac")
    # Same row count, different instances: not pairing. This is the false ok
    # that would let a two-modality tool run on two unrelated sections.
    loose = Scene(tables={
        "rna": Table(_Data(n=150), key="rna"),
        "atac": Table(_Data(n=150), key="atac"),
    }, frames={"global": Frame("global")})
    assert "paired_modalities" not in table_capabilities(loose, "rna")

    # Same set, different order: still not paired. Every entry point reads
    # row i as one spot, so a join by id is not the pairing they need.
    ids = np.arange(150)
    shuffled = Scene(tables={
        "rna": Table(_Data(n=150), key="rna", region="spots", instance=ids),
        "atac": Table(_Data(n=150), key="atac", region="spots",
                      instance=ids[::-1]),
    }, elements={"spots": Points(np.zeros((150, 2)), key="spots", ids=ids)},
        frames={"global": Frame("global")})
    assert "paired_modalities" not in table_capabilities(shuffled, "rna")


def test_an_empty_scene_answers_nothing_rather_than_nothing_to_check():
    empty = Scene(frames={"global": Frame("global")})
    rows = answerable(empty)["tools"]
    assert len(rows) == 14 and all(r["table"] is None for r in rows)
    stagate = next(r for r in rows if r["tool"] == "stagate")
    assert stagate["state"] == "missing"
    assert stagate["missing"] == ["counts", "coords"]


def test_the_vocabulary_is_closed_and_stagate_is_the_first_declared_tool():
    try:
        Card(question="q", why="w", fails_as=(), cost="c",
             fidelity=CARDS["stagate"].fidelity, capabilities=("nope",))
    except ValueError as exc:
        assert "nope" in str(exc)
    else:
        raise AssertionError("an unknown capability token must be refused")
    declared = {tool: card.capabilities for tool, card in CARDS.items()}
    assert len(declared) == 14, "every entry point declares what its input must carry"
    assert declared["stagate"] == ("counts", "coords")
    assert declared["stascan"] == ("coords", "labels", "image")
    assert declared["stavelo"] == ("coords", "velocity_layers")
    for caps in declared.values():
        assert set(caps) <= CAPABILITIES
    # A tool with no spot floor declares None, not zero: zero is refused.
    assert CARDS["stacame"].min_instances is None
