"""The shared data contract: normalise, select genes, reduce.

Every tool in the package reads its matrix through ``statools.prep``. What that
buys, and why it is a test rather than a convention:

* **row order.** The stacame reproduction failed for three rounds on a
  misalignment between two concatenations of the same three matrices (the
  metric read the wrong species' rows), and the fix was to give every joint
  tensor a single order. ``prepare`` therefore never reorders spots, and the
  first test below pins that down.
* **column order.** The HVG *set* varies with the flavour; the order must not.
  Ascending indices mean a downstream "column i is gene i" assumption stays
  true, which is what makes ``Prep.genes`` meaningful.
* **provenance.** ``Prep.state`` carries the knobs that changed the matrix, so
  a tool can copy them into its result instead of re-deriving them.

The answers here are hand-checkable: a 4 x 3 non-negative matrix with a known
row sum, and a variance ordering nobody has to run a model to compute.
"""
from typing import ClassVar

import numpy as np

from statools.errors import ToolError
from statools.prep import normalise, prepare, select_hvg

# Rows sum to 4, 8, 12, 16; gene 1 has the widest range after normalisation.
COUNTS = np.array([[0.0, 1.0, 3.0],
                   [0.0, 2.0, 6.0],
                   [0.0, 3.0, 9.0],
                   [1.0, 0.0, 15.0]], np.float32)


def test_normalise_is_library_size_then_log1p():
    out = normalise(COUNTS, 4.0)          # divide by the row total, times 4
    assert np.allclose(out[0], np.log1p([0.0, 1.0, 3.0]))
    assert np.allclose(out[3], np.log1p([0.25, 0.0, 3.75]))
    # an all-zero spot stays all-zero instead of turning into NaN
    empty = normalise(np.array([[0.0, 0.0], [1.0, 3.0]], np.float32), 4.0)
    assert np.isfinite(empty).all() and empty[0].sum() == 0.0


def test_seurat_reuses_full_library_normalisation():
    from unittest.mock import patch

    from statools import prep

    expected = normalise(COUNTS, 37.0)
    with patch.object(prep, "normalise", wraps=normalise) as call:
        matrix, idx = prep.hvg_matrix(COUNTS, 2, "seurat", 37.0)
    assert call.call_count == 1
    np.testing.assert_array_equal(matrix, expected[:, idx])


def test_select_hvg_returns_ascending_indices():
    idx = select_hvg(COUNTS, 2, "seurat")
    assert idx.size == 2
    assert list(idx) == sorted(idx), "column order must follow the input"
    # log1p compresses the saturated third gene: after normalisation its four
    # values are 0.56/0.56/0.56/0.66 (variance 0.006), while gene 1 is
    # 0.69/0.69/0.69/0.00 (0.09) and gene 0 is the only other one that moves
    assert set(idx.tolist()) == {0, 1}


def test_prepare_keeps_row_order_and_reports_its_state():
    coords = np.arange(8, dtype=np.float64).reshape(4, 2)
    prep = prepare({"x": COUNTS, "coords": coords}, n_hvg=2, target_sum=4.0)
    assert prep.n_spots == 4 and prep.n_genes == 2
    # row 3 is the one with zero counts in the second selected gene and a lone
    # count in the first: if anything had been sorted or regrouped, this row
    # would move. The normalisation is over the **full** row (total 16), not
    # over the two selected columns.
    assert np.allclose(prep.x[3], np.log1p([1.0 / 16 * 4.0, 0.0]))
    assert np.allclose(prep.coords[3], coords[3])
    assert prep.state["row_order"] == "input"
    assert prep.state["n_genes_in"] == 3 and prep.state["n_genes_used"] == 2


def test_prepare_rejects_non_finite_and_negative_input():
    bad = COUNTS.copy()
    bad[0, 0] = np.nan
    try:
        prepare({"x": bad}, n_hvg=2)
    except ToolError as exc:
        assert exc.code == "invalid_data_type"
    else:
        raise AssertionError("a NaN matrix was accepted")

    neg = COUNTS.copy()
    neg[0, 0] = -1.0
    try:
        prepare({"x": neg}, n_hvg=2)
    except ToolError as exc:
        assert exc.code == "invalid_data_type"
    else:
        raise AssertionError("a negative matrix was accepted")


def test_unknown_hvg_flavour_names_the_alternative():
    try:
        select_hvg(COUNTS, 2, "seurat_v4")
    except ToolError as exc:
        assert exc.code == "hvg_failed"
        assert exc.retry_with["hvg_flavor"] == "seurat"
    else:
        raise AssertionError("an unknown flavour was accepted")


def test_prepare_carries_counts_for_the_selected_columns():
    prep = prepare({"x": COUNTS}, n_hvg=2)
    # counts are the same columns before normalisation -- a decoder's target
    assert prep.counts.shape == prep.x.shape
    assert np.allclose(prep.counts, COUNTS[:, select_hvg(COUNTS, 2, "seurat")])
    # and x is the full-row normalisation, not a renormalisation of the subset
    full = normalise(COUNTS, 1e4)
    assert np.allclose(prep.x, full[:, select_hvg(COUNTS, 2, "seurat")])


def test_lsi_drops_the_first_component_and_is_deterministic():
    from tests.quick._runner import require

    # LSI's sparse TF-IDF and randomized SVD are scipy's and scikit-learn's,
    # i.e. ``statools[knn]``. Without them the comparison does not run; say so
    # through the runner instead of failing the tier that claims numpy+wgpu.
    require("scipy.sparse", "sklearn")
    import scipy.sparse as sp

    from statools.prep import reduce_lsi

    rng = np.random.RandomState(3)
    x = sp.random(60, 40, density=0.3, random_state=rng, format="csr")
    x.data = rng.poisson(3.0, size=x.nnz).astype(np.float64)
    x.eliminate_zeros()
    got = reduce_lsi(x, 12, random_state=1)
    assert got.shape == (60, 11)          # n_components - 1
    assert np.isfinite(got).all()
    # the same counts as a dense array give the same embedding
    assert np.allclose(got, reduce_lsi(x.toarray(), 12, random_state=1))
    # a gene in no spot and a spot with no counts are the two edge cases the
    # TF-IDF divides by
    dead = x.tolil()
    dead[:, 0] = 0
    dead[0, :] = 0
    out = reduce_lsi(dead.tocsr(), 12, random_state=1)
    assert np.isfinite(out).all()


def test_spatial_coords_never_narrows_a_3d_section():
    # Two columns and three are both valid; slicing to :2 is how a volume
    # silently becomes a flat section, so the helper keeps the width and says
    # what it is.
    from statools.prep import spatial_coords

    xy = np.array([[0.0, 0.0], [1.0, 1.0]])
    xyz = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 5.0]])
    _, d2 = spatial_coords(xy, 2, "t")
    got3, d3 = spatial_coords(xyz, 2, "t")
    assert d2 == 2 and d3 == 3
    assert got3.shape == (2, 3)
    assert np.array_equal(got3, xyz)

    # The radius graph reads every column, so a z separation is a distance.
    from statools import _graph

    src, _, _ = _graph.radius_edges(xyz, 1.5)
    assert src.size == 0          # 1 apart in x/y, 5 apart in z
    src, _, _ = _graph.radius_edges(xy, 1.5)
    assert src.size == 2

    for bad, code in ((np.zeros((2, 1)), "missing_spatial"),
                      (np.zeros((2, 4)), "missing_spatial"),
                      (np.full((2, 2), np.nan), "missing_spatial")):
        try:
            spatial_coords(bad, 2, "t")
        except ToolError as exc:
            assert exc.code == code, exc
        else:
            raise AssertionError("bad coordinates were accepted")


def test_filter_genes_counts_cells_and_counts_never_spots():
    from statools.errors import ToolError
    from statools.prep import filter_genes

    x = np.zeros((4, 3), np.float32)
    x[0, 0] = 5.0                      # gene 0: 1 cell, 5 counts
    x[:, 1] = 1.0                      # gene 1: 4 cells, 4 counts
    x[:2, 2] = 2.0                     # gene 2: 2 cells, 4 counts

    kept, names, kept_idx, report = filter_genes(
        x, np.array(["a", "b", "c"]), min_cells=2)
    assert kept.shape == (4, 2)        # rows never change
    assert names.tolist() == ["b", "c"] and kept_idx.tolist() == [1, 2]
    assert report == {"in": 3, "kept": 2, "min_cells": 2, "min_counts": 0.0}

    kept, names, _, _ = filter_genes(x, min_counts=4.5)
    assert names is None and kept.shape == (4, 1)   # only gene 0 reaches 5

    try:
        filter_genes(x, min_cells=9)
    except ToolError as exc:
        assert exc.code == "too_few_hvgs"
    else:
        raise AssertionError("a filter that keeps nothing should be refused")


def test_the_object_input_form_keeps_three_coordinate_columns():
    # The object and dict forms must agree about width: _unpack used to slice
    # to :2, so a 3D section passed as an AnnData-like object silently became a
    # flat one. A test here keeps the two forms in step.
    from statools.prep import _unpack

    class Fake:
        X = np.ones((2, 3), dtype=np.float32)
        layers: ClassVar[dict] = {}
        obsm: ClassVar[dict] = {
            "spatial": np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 5.0]])}
        var_names: ClassVar[list[str]] = ["a", "b", "c"]

    _, coords, _ = _unpack(Fake(), "spatial")
    assert coords.shape == (2, 3), coords.shape
    assert coords[1, 2] == 5.0
