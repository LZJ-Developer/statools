"""STAligner's mutual-nearest-neighbour construction, on the host.

``kernels/mnn.py`` is numpy only, so this file needs no device. The oracle is a
brute-force Python implementation written here, not the module's own helpers.
:func:`kneighbors` delegates the search to sklearn (upstream's own estimator),
so the test asserts what the port owns -- which rows, in distance order -- and
leaves the order *within* a tie to the library; the two orders in
:func:`create_dictionary` are asserted literally from the source.
"""
import numpy as np

from statools.kernels import mnn
from tests.quick._runner import require


def _sq(a, b):
    """Squared Euclidean distance, written out: nothing numpy can get wrong."""
    return sum((x - y) ** 2 for x, y in zip(a, b))


def _brute_knn(src, dst, k):
    """Ascending distance, ties by ascending dst row. Only used on inputs whose
    distances are distinct, where any correct order agrees with sklearn's."""
    return [[j for _, j in sorted((_sq(s, d), j) for j, d in enumerate(dst))[:k]]
            for s in src]


# ---------------------------------------------------------------- kneighbors
def test_kneighbors_matches_a_brute_force_answer():
    require('sklearn')  # the search delegates to upstream's estimator
    src = [[0.0, 0.0], [1.0, 2.0], [-3.0, 1.0], [5.0, 5.0], [0.5, -1.0]]
    dst = [[0.0, 1.0], [2.0, 2.0], [-1.0, 0.0], [4.0, 4.0], [1.0, -1.0],
           [0.0, 0.5]]
    got = mnn.kneighbors(np.asarray(src), np.asarray(dst), 2)
    assert got.shape == (5, 2)
    assert got.tolist() == _brute_knn(src, dst, 2)
    # Distances are distinct in this case, so a stable sort and any correct
    # sort agree; the tie rule is the next test.
    assert np.issubdtype(got.dtype, np.integer)


def test_kneighbors_orders_by_distance_and_leaves_ties_to_sklearn():
    require('sklearn')  # the search delegates to upstream's estimator
    # dst = [3, 1, 2, 1] from src 0: squared distances 9, 1, 4, 1. The two
    # distance-1 rows are 1 and 3 and their order is sklearn's, not the port's
    # -- and it is not stable across versions either (1.9.1 puts 1 first,
    # 1.7.2 puts 3 first), which is why the search is delegated rather than
    # owned. What the port owns is the set and the distance order: the tied
    # pair first, then the distance-4 row 2, then the distance-9 row 0.
    got = mnn.kneighbors([[0.0, 0.0]],
                         [[3.0, 0.0], [1.0, 0.0], [2.0, 0.0], [1.0, 0.0]], 4)
    assert set(got[0, :2].tolist()) == {1, 3}
    assert got[0, 2:].tolist() == [2, 0]


def test_kneighbors_rejects_the_same_inputs_sklearn_does():
    require('sklearn')  # the search delegates to upstream's estimator
    for k_or_args in ((0,), (5,)):
        try:
            mnn.kneighbors([[0.0]], [[1.0], [2.0]], k_or_args[0])
        except ValueError:
            pass
        else:
            raise AssertionError(f"k={k_or_args[0]} should be rejected")
    try:
        mnn.kneighbors(np.zeros((2, 2)), np.zeros((2, 3)), 1)
    except ValueError as exc:
        assert "same width" in str(exc)
    else:
        raise AssertionError("mismatched widths should be rejected")


# ------------------------------------------------------------------- mutual
def test_mutual_requires_both_directions():
    require('sklearn')  # the product path builds a k-NN graph
    # src 5's nearest is the only dst, but dst 1's nearest is src 0, so the
    # pair is half-mutual and dropped.
    src = np.array([[0.0], [5.0]])
    dst = np.array([[1.0]])
    assert mnn.mutual(src, dst, 1) == {(0, 0)}
    # Every point is the other's nearest: both pairs survive.
    assert mnn.mutual(np.array([[0.0], [2.0]]), np.array([[0.1], [3.0]]), 1) \
        == {(0, 0), (1, 1)}
    # At k=2 over two points both directions return both rows.
    assert mnn.mutual(np.array([[0.0], [1.0]]), np.array([[0.5], [2.0]]), 2) \
        == {(0, 0), (0, 1), (1, 0), (1, 1)}


# -------------------------------------------------------- create_dictionary
def _dict(*args, **kws):
    return mnn.create_dictionary(*args, **kws)


def test_create_dictionary_key_order_is_itertools_combinations():
    require('sklearn')  # the product path builds a k-NN graph
    # One spot per batch, so every pair is trivially mutual and the only thing
    # under test is the key order: batches in first-appearance order, pairs in
    # itertools.combinations(range(n), 2) order.
    d = _dict(np.array([[0.0], [10.0], [20.0]]), ["a0", "b0", "c0"],
              ["A", "B", "C"], 1)
    assert list(d) == ["A_B", "A_C", "B_C"]
    assert d["A_B"] == {"b0": ["a0"], "a0": ["b0"]}
    assert d["A_C"] == {"c0": ["a0"], "a0": ["c0"]}
    assert d["B_C"] == {"c0": ["b0"], "b0": ["c0"]}


def test_create_dictionary_anchors_are_the_second_batch_seen():
    require('sklearn')  # the product path builds a k-NN graph
    # The batches appear B then A, so the key is "B_A" -- but upstream queries
    # the *second* batch (A) against the first (B), so A's spots are the
    # anchors and B's are the partners.
    names = ["b0", "a0", "b1", "a1"]
    batches = ["B", "A", "B", "A"]
    embs = np.array([[0.0], [1.0], [100.0], [101.0]])
    d = _dict(embs, names, batches, 1)
    assert list(d) == ["B_A"]
    assert set(d["B_A"]) == {"a0", "a1", "b0", "b1"}
    assert d["B_A"] == {"a0": ["b0"], "b0": ["a0"],
                        "a1": ["b1"], "b1": ["a1"]}


def test_create_dictionary_partner_order_follows_node_order():
    require('sklearn')  # the product path builds a k-NN graph
    # A: a0 at 0, a1 at 0.1, a2 at 10. B: b0 at 0.05, b1 at 100. k=2.
    # kneighbors passes, hand-derived:
    #   b0's two nearest in A: a0, a1 (tie at 0.05, row order)
    #   b1's two nearest in A: a2, a0
    #   a0's two nearest in B: b0, b1;  a1: b0, b1;  a2: b1, b0
    # The transposed intersection keeps (b0,a0), (b0,a1), (b1,a2) and, because
    # a1 also chose b1, (b1,a1); (b1,a0) is dropped (a0 did not choose b1).
    embs = np.array([[0.0], [0.1], [10.0], [0.05], [100.0]])
    names = ["a0", "a1", "a2", "b0", "b1"]
    d = _dict(embs, names, ["A", "A", "A", "B", "B"], 2)
    assert list(d) == ["A_B"]
    d = d["A_B"]
    edges = {tuple(sorted((u, v))) for u in d for v in d[u]}
    assert edges == {("a0", "b0"), ("a1", "b0"), ("a2", "b1"), ("a1", "b1")}
    # Every node of the edge set is a key: upstream's networkx Graph adds both
    # endpoints and the dict is built over that node order.
    assert set(d) == {"a0", "a1", "a2", "b0", "b1"}
    # The partner list is sorted by the partner's node position, and node
    # order is the key order here -- so every value list must be ascending in
    # the positions of the dict's own keys. That is checkable without knowing
    # the (hash-dependent) node order itself.
    position = {node: i for i, node in enumerate(d)}
    for anchor, partners in d.items():
        assert partners == sorted(partners, key=position.__getitem__), (
            f"{anchor}: {partners} is not in node order {list(d)}")
    assert sorted(d["b0"]) == ["a0", "a1"]
    assert sorted(d["a1"]) == ["b0", "b1"]


def test_create_dictionary_is_empty_for_one_batch_and_rejects_mismatch():
    assert _dict(np.zeros((3, 1)), ["a", "b", "c"], ["A", "A", "A"], 1) == {}
    try:
        _dict(np.zeros((3, 1)), ["a", "b"], ["A", "A", "A"], 1)
    except ValueError as exc:
        assert "same length" in str(exc)
    else:
        raise AssertionError("a length mismatch should be rejected")


# -------------------------------------------------------- aligner_triplets
class _Draws:
    """A stand-in for ``np.random``: fixed draws, and the calls it saw."""

    def __init__(self, values):
        self.values = list(values)
        self.calls = []

    def randint(self, high):
        self.calls.append(high)
        return self.values.pop(0)


def test_aligner_triplets_takes_the_first_partner_and_own_batch_negative():
    require('sklearn')  # the product path builds a k-NN graph
    # a0 at 0, a1 at 1 (batch 0); b0 at 0.1, b1 at 5 (batch 1), k=1.
    # Mutual pairs: b0-a0 (b0's nearest is a0, a0's nearest is b0); b1's
    # nearest is a1 but a1's nearest is b0, so b1 has no mutual partner.
    # The single node order is [b0, a0], so the visits are b0 then a0.
    # Draws: 1 for b0 (own batch names [b0, b1] -> b1, index 3), 0 for a0
    # (own batch [a0, a1] -> a0, index 0).
    embs = np.array([[0.0], [1.0], [0.1], [5.0]])
    names = ["a0", "a1", "b0", "b1"]
    draws = _Draws([1, 0])
    anchors, positives, negatives = mnn.aligner_triplets(
        embs, names, [0, 0, 1, 1], 1, rng=draws)
    assert anchors.tolist() == [2, 0]          # b0, a0
    assert positives.tolist() == [0, 2]        # a0, b0
    assert negatives.tolist() == [3, 0]        # b1 (batch 1), a0 (batch 0)
    assert draws.calls == [2, 2], (
        "the negative is drawn from the anchor's own batch: two spots there")
    batches = np.asarray([0, 0, 1, 1])
    for a, neg in zip(anchors, negatives):
        assert batches[a] == batches[neg]


def test_aligner_triplets_honours_iter_comb():
    require('sklearn')  # the product path builds a k-NN graph
    # Three batches, one spot each; iter_comb names only the A/C pair, so the
    # key is "A_C". Both endpoints of a one-edge dict are anchors, visited in
    # node order: c0 then a0. Each batch has one spot, so every draw is 0.
    embs = np.array([[0.0], [10.0], [20.0]])
    names = ["a0", "b0", "c0"]
    batches = ["A", "B", "C"]
    draws = _Draws([0, 0])
    anchors, positives, negatives = mnn.aligner_triplets(
        embs, names, batches, 1, iter_comb=[(0, 2)], rng=draws)
    assert anchors.tolist() == [2, 0]          # c0, a0
    assert positives.tolist() == [0, 2]        # a0, c0
    assert negatives.tolist() == [2, 0]
    assert draws.calls == [1, 1]
    # Every pair by default: A_B, A_C, B_C, each visited as (queried, ref).
    full = mnn.aligner_triplets(embs, names, batches, 1,
                                rng=_Draws([0] * 6))
    assert full[0].tolist() == [1, 0, 2, 0, 2, 1]   # b0, a0, c0, a0, c0, b0
    assert full[1].tolist() == [0, 1, 0, 2, 1, 2]   # each one's partner


def test_aligner_triplets_is_empty_for_one_batch():
    anchors, positives, negatives = mnn.aligner_triplets(
        np.zeros((3, 1)), ["a", "b", "c"], ["A", "A", "A"], 1,
        rng=_Draws([]))
    for arr in (anchors, positives, negatives):
        assert arr.shape == (0,)
        assert np.issubdtype(arr.dtype, np.integer)
