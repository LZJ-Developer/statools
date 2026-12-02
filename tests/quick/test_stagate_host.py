"""The stagate entry point's host helpers: radius derivation and radius graph.

``src/statools/stagate.py`` is the template the other twelve entry points copy,
and the part before training is plain numpy: measure the slice's spacing,
derive a radius from it, build the directed radius graph, and refuse a graph
whose median degree is outside [2, 30] with a radius that was actually measured
to land inside. The device is imported inside ``_train`` so importing the
module costs nothing here.

The points are synthetic and the answers are hand-computed; ``_graph``'s
acceptance is checked by rebuilding the edges it accepted, not by trusting its
own report.
"""
import numpy as np

from statools._graph import nn_spacing as _nn_spacing
from statools._graph import radius_edges as _radius_edges
from statools._graph import require_radius as _resolve_radius
from statools.errors import ToolError
from statools.stagate import _radius_graph as _graph

# The 3x3 unit grid, row-major: (0,0), (0,1), ... (2,2).
GRID = np.array([[i, j] for i in range(3) for j in range(3)], np.float64)


def test_nn_spacing_is_the_median_nearest_neighbour_distance():
    # Points at 0, 3, 10, 11 on a line: nearest-neighbour distances are
    # 3, 3, 1, 1, whose median is (1 + 3) / 2 = 2.
    assert _nn_spacing(np.array([[0.0, 0.0], [0.0, 3.0],
                                 [0.0, 10.0], [0.0, 11.0]])) == 2.0
    # An odd count takes the middle value: 1, 1, 2.
    assert _nn_spacing(np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 3.0]])) == 1.0


def test_resolve_radius_is_twice_the_spacing_and_keeps_the_measurement():
    coords = np.array([[0.0, 0.0], [0.0, 3.0], [0.0, 10.0], [0.0, 11.0]])
    radius, p50 = _resolve_radius(coords, None)
    assert (radius, p50) == (4, 2.0)          # round(2 * 2.0)
    # The derived radius is clamped to the card's [1, 1000]; 2*2000 = 4000.
    assert _resolve_radius(np.array([[0.0], [2000.0]]), None)[0] == 1000
    # An explicit radius is truncated to int, floored at 1, and reports no p50.
    assert _resolve_radius(coords, 5.7) == (5, None)
    assert _resolve_radius(coords, 0) == (1, None)


def test_radius_edges_are_directed_pairs_inside_the_radius():
    line = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]])
    src, dst, total = _radius_edges(line, 1.0)
    # Row-major over the distance matrix: (0,1), (1,0), (1,2), (2,1). The
    # 0--2 pair is two units apart and excluded; self-pairs are excluded.
    assert src.tolist() == [0, 1, 1, 2]
    assert dst.tolist() == [1, 0, 2, 1]
    assert total == 4
    # A symmetric metric puts every edge in both directions and nowhere
    # outside the radius.
    edges = {(int(i), int(j)) for i, j in zip(src, dst)}
    for i, j in edges:
        assert i != j
        assert np.linalg.norm(line[i] - line[j]) <= 1.0
        assert (j, i) in edges
    empty_src, empty_dst, none = _radius_edges(line, 0.5)
    assert empty_src.size == empty_dst.size == none == 0


def test_graph_adds_self_loops_and_reports_the_median_degree():
    src, dst, degree, median_degree = _graph(GRID, 1.0)
    # On the unit grid every point has its 2-4 axis neighbours: degrees
    # [2,3,2,3,4,3,2,3,2], median 3. 12 undirected edges -> 24 directed.
    assert degree.tolist() == [2, 3, 2, 3, 4, 3, 2, 3, 2]
    assert median_degree == 3.0
    # The returned graph is G + I: the directed edges plus one loop per spot.
    assert src.size == 24 + 9
    assert src[-9:].tolist() == list(range(9))
    assert dst[-9:].tolist() == list(range(9))
    assert np.array_equal(degree, np.bincount(src[:-9], minlength=9))


def test_graph_refuses_a_sparse_radius_with_a_measured_retry():
    try:
        _graph(GRID, 0.4)
    except ToolError as exc:
        assert exc.code == "empty_graph"
        assert "admissible window is [2, 30]" in exc.message
        assert "radius" in exc.fix
        retry = exc.retry_with["radius"]
    else:
        raise AssertionError("a radius with no edges should be refused")
    # Scaling 0.4 by sqrt(6 / max(median_degree, 0.25)) aims at six
    # neighbours: 0.4 * sqrt(24) = 1.96 -> 2, and radius 2 does land inside
    # the window on this slice.
    assert retry == 2
    src, _, _ = _radius_edges(GRID, retry)
    assert 2 <= float(np.median(np.bincount(src, minlength=9))) <= 30


def test_clustering_is_a_named_engine_and_a_callable_needs_a_name():
    # The engine is part of the result, so a free callable cannot go in
    # unnamed: the record would have nothing to put next to the domains.
    from statools._clustering import DEFAULT_ENGINE, ENGINES, resolve

    assert ENGINES == ("mclust_eee",) and DEFAULT_ENGINE in ENGINES
    assert resolve(DEFAULT_ENGINE) == (DEFAULT_ENGINE, DEFAULT_ENGINE)

    labels = np.zeros(5, int)
    fn = lambda z, k: labels  # the callable being resolved
    assert resolve(fn, name="test_blob") == (fn, "test_blob")

    for bad in (lambda: resolve(fn),
                lambda: resolve("kmeans"),
                lambda: resolve(DEFAULT_ENGINE, name="test_blob")):
        try:
            bad()
        except ToolError as exc:
            assert exc.code == "invalid_clustering_method", exc.code
        else:
            raise AssertionError("an unnamed or unknown engine was accepted")


def test_a_callable_cannot_have_its_domain_count_chosen_for_it():
    # `n_domains=None` asks the built-in engine to choose, and a callable has no
    # model selection to offer. Accepting it would put a count nobody picked
    # into the record, which is the failure the sweep exists to prevent.
    from statools._clustering import cluster

    z = np.zeros((6, 3))
    labels = np.zeros(6, int)
    fn = lambda emb, k: labels
    got, summary = cluster(z, 3, fn, name="test_zeros")
    assert got.shape == (6,) and summary["n_domains"] == 1
    assert summary["n_domains_requested"] == 3

    try:
        cluster(z, None, fn, name="test_zeros")
    except ToolError as exc:
        assert exc.code == "invalid_clustering_method", exc.code
        assert "n_domains" in exc.fix, exc.fix
    else:
        raise AssertionError("a callable with n_domains=None was accepted")


def test_seurat_hvg_is_cut_from_the_normalised_full_matrix():
    # The tutorial normalises the spot's whole library, ranks genes on that
    # matrix, and the model sees a slice of it. Normalising the subset instead
    # divides by a smaller total, which is a different matrix with a plausible
    # shape -- measured on DLPFC 151676 it moved ARI from 0.6163 to 0.4533, and
    # nothing failed.
    from statools.prep import normalise
    from statools.stagate import _prepare

    rng = np.random.RandomState(0)
    x = rng.poisson(1.5, size=(40, 60)).astype(np.float32)
    matrix, idx = _prepare(x, 20, "seurat")
    assert idx.size == 20
    assert np.allclose(matrix, normalise(x)[:, idx])
    assert not np.allclose(matrix, normalise(x[:, idx])), (
        "the two orders are the same matrix here, so this test cannot tell "
        "them apart -- pick an input with uneven library sizes")
