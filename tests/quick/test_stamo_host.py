"""STAMO's host half: the guidance graph, the schedule, the two datasets.

``kernels/stamo/`` constructs a ``Device`` only in ``Step`` and ``Trainer``;
everything this file imports -- ``Guidance``, ``normalize_edges``,
``edge_triplets``, ``AnnDataset``, ``GraphDataset``, ``anneal_at``,
``resolve_hyperparams`` -- is numpy. The assertions are derived from the code
and from upstream's semantics (the docstrings quote the upstream lines), not
from the module's output: where a value is a transcription of a formula, at
least one case is computed by hand and written as a literal.
"""
import math

import numpy as np

from statools.kernels import stamo as S


# ------------------------------------------------------------------ schedule
def test_anneal_at_decays_linearly_and_stops_at_zero():
    # align_burnin=4: 1 at epoch 1, then -1/4 per epoch, clamped at 0.
    assert S.anneal_at(1, 4) == 1.0
    assert S.anneal_at(2, 4) == 0.75
    assert S.anneal_at(3, 4) == 0.5
    assert S.anneal_at(5, 4) == 0.0
    # align_burnin=2 reaches 0 at epoch 3 -- the case the docstring spells out.
    assert S.anneal_at(3, 2) == 0.0
    assert S.anneal_at(2, 8) == 0.875


def test_anneal_at_falsy_and_infinite_burnin():
    # None/0 are falsy: no adversarial noise at all, which is the state
    # get_losses runs in.
    assert S.anneal_at(1, None) == 0.0
    assert S.anneal_at(7, 0) == 0.0
    # inf is the pretrain stage: (epoch-1)/inf == 0 for finite epochs, so the
    # factor is 1 everywhere.
    assert S.anneal_at(1, float("inf")) == 1.0
    assert S.anneal_at(10 ** 6, float("inf")) == 1.0


def test_resolve_hyperparams_uses_the_auto_formula():
    # data_size 1000, batch 100, val_split 0.1 -> 9 batches per epoch.
    # auto(prg) = max(ceil(prg / lr / 9), ceil(prg)); with lr=0.01 the first
    # term dominates: 8/0.01/9 = 88.9 -> 89, 48/0.09 = 533.3 -> 534,
    # 4/0.09 = 44.4 -> 45, 2/0.09 = 22.2 -> 23.
    got = S.resolve_hyperparams(1000, 100, 0.01)
    assert got == {"align_burnin": 89, "max_epochs": 534, "patience": 45,
                   "reduce_lr_patience": 23}
    # graph_batch_size splits the sampled-edge count into GRAPH_BATCHES=32.
    assert S.GRAPH_BATCHES == 32
    assert S.resolve_hyperparams(1000, 100, 0.01, graph_size=320)["graph_batch_size"] == 10
    assert S.resolve_hyperparams(1000, 100, 0.01, graph_size=100)["graph_batch_size"] == 4


def test_resolve_hyperparams_falls_back_to_the_raw_counts():
    # lr=1.0 makes the progress term smaller than the raw count everywhere,
    # so every number is its own ceil(prg) -- the max() keeps the larger.
    got = S.resolve_hyperparams(100, 10, 1.0)
    assert got == {"align_burnin": 8, "max_epochs": 48, "patience": 4,
                   "reduce_lr_patience": 2}
    assert "graph_batch_size" not in got


# -------------------------------------------------------------- vertex_degrees
def test_vertex_degrees_in_out_and_both():
    # Edges 0->1, 1->2, 2->0 with weights 1, 2, 3.
    eidx = np.array([[0, 1, 2], [1, 2, 0]])
    ewt = np.array([1.0, 2.0, 3.0])
    assert S.vertex_degrees(eidx, ewt, direction="in").tolist() == [3.0, 1.0, 2.0]
    assert S.vertex_degrees(eidx, ewt, direction="out").tolist() == [1.0, 2.0, 3.0]
    # "both" is out + in, with a self-loop counted once: out [2,0]+in [1,1]
    # is [3,1], minus the loop's [1,0].
    loop = np.array([[0, 0], [0, 1]])
    assert S.vertex_degrees(loop, np.array([1.0, 1.0]), direction="both").tolist() \
        == [2.0, 1.0]
    assert S.vertex_degrees(loop, np.array([1.0, 1.0]), vnum=4,
                            direction="both").tolist() == [2.0, 1.0, 0.0, 0.0]
    # The degree keeps the weights' dtype, which upstream's sampler inherits.
    f32 = S.vertex_degrees(eidx, ewt.astype(np.float32), direction="in")
    assert f32.dtype == np.float32
    try:
        S.vertex_degrees(eidx, ewt, direction="sideways")
    except ValueError as exc:
        assert "direction" in str(exc)
    else:
        raise AssertionError("an unknown direction should be rejected")


def test_normalize_edges_all_four_methods():
    # Edges 0->1 (2), 0->2 (1), 1->2 (3). In-degrees [0,2,4], out [3,3,0].
    eidx = np.array([[0, 0, 1], [1, 2, 2]])
    ewt = np.array([2.0, 1.0, 3.0])
    assert np.allclose(S.normalize_edges(eidx, ewt, method="in"),
                       [2 / 2, 1 / 4, 3 / 4])
    assert np.allclose(S.normalize_edges(eidx, ewt, method="out"),
                       [2 / 3, 1 / 3, 3 / 3])
    assert np.allclose(S.normalize_edges(eidx, ewt, method="sym"),
                       [2 / math.sqrt(3 * 2), 1 / math.sqrt(3 * 4),
                        3 / math.sqrt(3 * 4)])
    # keepvar divides by sqrt(in-degree of the target), the trainer's default.
    assert np.allclose(S.normalize_edges(eidx, ewt, method="keepvar"),
                       [2 / math.sqrt(2), 1 / 2, 3 / 2])


def test_normalize_edges_zero_degree_is_zero_not_infinite():
    # A zero-weight edge leaves its target with in-degree 0; 0**-0.5 is inf,
    # and the isfinite branch must turn that into a 0 edge, not NaN.
    got = S.normalize_edges(np.array([[0], [1]]), np.array([0.0]))
    assert got.tolist() == [0.0]
    try:
        S.normalize_edges(np.array([[0], [1]]), np.array([1.0]), method="max")
    except ValueError as exc:
        assert "method" in str(exc)
    else:
        raise AssertionError("an unknown method should be rejected")


# -------------------------------------------------------------- edge_triplets
def test_edge_triplets_keeps_graph_order_and_casts_to_float32():
    g = S.Guidance.from_edges(
        ["g0", "g1", "g2"],
        [("g0", "g1", 0.5, 1, "fwd"),
         ("g1", "g0", 0.5, -1, "rev"),
         ("g2", "g2", 1.0, 1, "loop")])
    # vertices reorder the indices: g2 -> 0, g0 -> 1, g1 -> 2.
    eidx, ewt, esgn = S.edge_triplets(g, ["g2", "g0", "g1"])
    assert eidx.tolist() == [[1, 2, 0], [2, 1, 0]]
    assert ewt.tolist() == [0.5, 0.5, 1.0]
    assert esgn.tolist() == [1.0, -1.0, 1.0]
    assert ewt.dtype == np.float32 and esgn.dtype == np.float32
    assert eidx.dtype == np.int64
    try:
        S.edge_triplets(g, ["g0"])
    except ValueError as exc:
        assert "Missing vertices" in str(exc)
    else:
        raise AssertionError("an edge to an unlisted vertex should be rejected")


# ------------------------------------------------------------------ Guidance
def test_guidance_edge_names_group_by_source_in_node_order():
    g = S.Guidance.from_edges(
        ["c", "a", "b"],
        [("a", "b", 1.0, 1, "x"), ("c", "a", 2.0, -1, "y"),
         ("a", "b", 3.0, 1, "z")])
    # networkx iterates by source node in insertion order: c first, then a,
    # whose two parallel edges keep their insertion order; b has none.
    assert list(g.edge_names()) == [("c", "a", 2.0, -1, "y"),
                                    ("a", "b", 1.0, 1, "x"),
                                    ("a", "b", 3.0, 1, "z")]
    assert g.names == ["c", "a", "b"]
    # add_edge inserts endpoints as networkx's add_edges_from does.
    h = S.Guidance()
    h.add_edge("x", "y", 1.0, 1, "fwd")
    h.add_edge("y", "x", 2.0, -1, "fwd")
    assert h.names == ["x", "y"]
    assert list(h.edge_names()) == [("x", "y", 1.0, 1, "fwd"),
                                    ("y", "x", 2.0, -1, "fwd")]


def test_guidance_subgraph_keeps_both_endpoints():
    g = S.Guidance.from_edges(
        ["a", "b", "c"],
        [("a", "b", 1.0, 1, "fwd"), ("b", "c", 2.0, -1, "fwd")])
    sub = g.subgraph({"a", "b"})
    assert sub.names == ["a", "b"]
    assert list(sub.edge_names()) == [("a", "b", 1.0, 1, "fwd")]
    # Keeping only c drops the b->c edge (b is gone) and yields one node.
    assert g.subgraph({"c"}).names == ["c"]
    assert list(g.subgraph({"c"}).edge_names()) == []


def test_guidance_reverse_relabels_and_regroups():
    g = S.Guidance.from_edges(
        ["a", "b"], [("a", "b", 1.0, 1, "fwd")])
    rev = g.reverse(kind="rev")
    assert rev.names == ["b", "a"]           # b is the first endpoint seen
    assert list(rev.edge_names()) == [("b", "a", 1.0, 1, "rev")]
    # kind=None keeps each edge's kind.
    assert list(g.reverse().edge_names()) == [("b", "a", 1.0, 1, "fwd")]


def test_guidance_compose_is_this_graph_then_the_other():
    g = S.Guidance.from_edges(["a", "b"], [("a", "b", 1.0, 1, "fwd")])
    h = S.Guidance.from_edges(["b", "c"], [("b", "c", 0.5, -1, "fwd")])
    merged = g.compose(h)
    assert merged.names == ["a", "b", "c"]
    assert list(merged.edge_names()) == [("a", "b", 1.0, 1, "fwd"),
                                         ("b", "c", 0.5, -1, "fwd")]
    # Parallel edges from the two graphs are both kept (a multigraph).
    assert len(list(g.compose(g).edge_names())) == 2


def test_guidance_reachable_follows_outgoing_edges_only():
    g = S.Guidance.from_edges(
        ["a", "b", "c", "d"],
        [("a", "b", 1.0, 1, "fwd"), ("b", "c", 1.0, 1, "fwd"),
         ("c", "a", 1.0, 1, "fwd"), ("b", "d", 1.0, 1, "fwd")])
    assert g.reachable(["a"]) == {"a", "b", "c", "d"}   # the cycle terminates
    assert g.reachable(["d"]) == {"d"}                  # nothing leaves d
    assert g.reachable(["nope"]) == set()               # unknown names are skipped


# --------------------------------------------------------------- AnnDataset
def _ann(xuids, adjs=None, rows=3):
    arrays = {k: [np.arange(2 * rows, dtype=np.float64).reshape(rows, 2) + 100 * ii
                  for ii in range(len(xuids))]
              for k in ("x", "xrep", "xbch", "xlbl", "xdwt")}
    if adjs is None:
        adjs = [np.zeros((rows, rows)) for _ in xuids]
    return S.AnnDataset(xuids, arrays, adjs)


def test_anchor_counts_only_keeps_neighbours_for_the_encoder():
    ds = _ann([["a", "b", "c"]] * 2, [np.ones((3, 3))] * 2)
    ds.getitem_size = 2
    full = ds[0]
    ds.anchor_counts_only = True
    compact = ds[0]
    assert full[0].shape[0] == 3
    for k in range(2):
        np.testing.assert_array_equal(compact[k], full[k][:2])
    for actual, expected in zip(compact[2:], full[2:], strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_ann_dataset_shared_view_and_paired_mask():
    ds = _ann([["a", "b", "c"], ["b", "c", "d"]])
    # The shared view is the concatenation with duplicates dropped.
    assert ds.view_idx == ["a", "b", "c", "d"]
    assert ds.size == 4
    # pmsk[i, m]: view row i really occurs in modality m.
    assert ds.shuffle_pmsk.tolist() == [[True, False], [True, True],
                                        [True, True], [False, True]]
    # shuffle_idx[i, m] is a row *of modality m* for view row i. An absent row
    # borrows a real one cyclically: modality 0's first present row is 0, and
    # modality 1's first present row (for view row "a") is 0 as well.
    assert ds.shuffle_idx.tolist() == [[0, 0], [1, 0], [2, 1], [0, 2]]
    # data_idx maps the other way: 2-D rows of each modality's own indexer.
    assert [a.tolist() for a in ds.data_idx] == [[0, 1, 2, -1], [-1, 0, 1, 2]]


def test_ann_dataset_len_floors_in_train_and_ceils_in_eval():
    train = _ann([["a", "b", "c", "d", "e"]], rows=5)
    assert len(train) == 5
    train.getitem_size = 2
    assert len(train) == 2          # floor(5 / 2)
    ev = _ann([["a", "b", "c", "d", "e"]], rows=5)
    ev.mode = "eval"
    ev.getitem_size = 2
    assert len(ev) == 3             # ceil(5 / 2)
    try:
        S.AnnDataset([["a"]], {}, [], mode="test")
    except ValueError as exc:
        assert "mode" in str(exc)
    else:
        raise AssertionError("an unknown mode should be rejected")


def test_ann_dataset_k_hop_is_one_hop_of_predecessors():
    # The adjacency's (row, col) entries are edges row -> col and the
    # expansion follows them backwards: neighbours of idx are the rows whose
    # edge points *at* idx, sorted and unique.
    adj = np.zeros((4, 4))
    adj[0, 1] = 1.0
    adj[2, 1] = 1.0
    adj[3, 2] = 1.0
    khop = S.AnnDataset._k_hop_subgraph
    assert khop(np.array([1]), adj).tolist() == [0, 1, 2]
    assert khop(np.array([3]), adj).tolist() == [3]         # nothing precedes 3
    assert khop(np.array([1, 2]), adj).tolist() == [0, 1, 2, 3]
    assert khop(np.array([], dtype=np.int64), adj).shape == (0,)
    # One hop, not transitive: 0 -> 1 -> 2 reaches 1 from 2, never 0 from 2.
    chain = np.zeros((3, 3))
    chain[0, 1] = chain[1, 2] = 1.0
    assert khop(np.array([2]), chain).tolist() == [1, 2]


def test_ann_dataset_getitem_layout():
    # modality 0: view row "b" is its own row 1, preceded by row 0 (0 -> 1).
    # modality 1: view row "b" is its row 0, and its adjacency is empty.
    adj0 = np.zeros((3, 3))
    adj0[0, 1] = 1.0
    ds = _ann([["a", "b", "c"], ["b", "c", "d"]],
              adjs=[adj0, np.zeros((3, 3))])
    items = ds[1]
    # 5 blocks x 2 modalities, 2 spatial submatrices, 2 identities, 1 mask.
    assert len(items) == 15
    # The collate puts the anchors first and appends the one-hop neighbours
    # in set order: view row "b" is row 1 of modality 0, and row 0 precedes
    # it, so the fetched rows are [1, 0]. Modality 1 has no adjacency, so its
    # fetch is its own row 0.
    assert np.asarray(items[0]).tolist() == ds.arrays["x"][0][[1, 0]].tolist()
    assert np.asarray(items[1]).tolist() == ds.arrays["x"][1][[0]].tolist()
    assert np.asarray(items[10]).tolist() == adj0[np.ix_([1, 0], [1, 0])].tolist()
    assert np.asarray(items[11]).tolist() == [[0.0]]
    assert np.asarray(items[12]).tolist() == [[1.0]]     # eye(fetched rows)
    assert np.asarray(items[14]).tolist() == [[True, True]]


def test_ann_dataset_shuffle_moves_the_seed_and_keeps_the_mask():
    ds = _ann([["a", "b", "c"], ["b", "c", "d"]])
    ds.prepare_shuffle(4)
    ds.shuffle()
    assert ds.shuffle_seed == 5
    # propose_shuffle permutes the shared view and recomputes the mask from
    # the permuted names -- so the mask must still say, per view row, which
    # modalities contain that name.
    order = np.random.RandomState(4).permutation(4)
    names = [["a", "b", "c", "d"][i] for i in order]
    want = [[n in ["a", "b", "c"] for n in names],
            [n in ["b", "c", "d"] for n in names]]
    assert ds.shuffle_pmsk.T.tolist() == want


# ------------------------------------------------------------- GraphDataset
def _graph_dataset(neg_samples=1, weighted=True):
    # 0 -> 1 (1.0), 1 -> 2 (0.5), 2 -> 3 (0.5): total weight 2.0.
    eidx = np.array([[0, 1, 2], [1, 2, 3]], np.int64)
    return S.GraphDataset(eidx, np.array([1.0, 0.5, 0.5]),
                          np.array([1, 1, 1]), neg_samples=neg_samples,
                          weighted_sampling=weighted)


def test_graph_dataset_probabilities_and_length():
    gd = _graph_dataset()
    # effective_enum = round(1.0 + 0.5 + 0.5) = 2; one negative per drawn edge.
    assert gd.effective_enum == 2
    assert gd.size == 2 * (1 + 1)
    assert gd.eprob.tolist() == [0.5, 0.25, 0.25]
    # Degree counts both directions; vertex 1 has 1.0 out and 0.5 in, so
    # [1.0, 1.5, 1.0, 0.5] over a total of 4.0.
    assert gd.vprob.tolist() == [0.25, 0.375, 0.25, 0.125]
    assert len(gd) == 4
    gd.getitem_size = 3
    assert len(gd) == 2             # ceil(4 / 3)
    neg2 = _graph_dataset(neg_samples=2)
    assert neg2.size == 2 * 3
    assert len(neg2) == 6
    unweighted = _graph_dataset(weighted=False)
    assert unweighted.vprob.tolist() == [0.25] * 4


def test_graph_dataset_round_half_even_sets_the_edge_count():
    # round(2.5) is 2 in Python (round-half-to-even), so this graph samples
    # two edges per epoch, not three.
    gd = S.GraphDataset(np.array([[0, 1], [1, 2]]),
                        np.array([1.5, 1.0]), np.array([1, 1]))
    assert gd.effective_enum == 2
    assert gd.size == 4
    assert gd.eprob.tolist() == [0.6, 0.4]


def test_graph_dataset_draws_unit_weights_and_eset_absent_negatives():
    gd = _graph_dataset(neg_samples=2)
    idx, w, s = gd.propose_shuffle(0)
    assert idx.shape == (2, 6) and w.shape == (6,) and s.shape == (6,)
    # A drawn edge weighs 1, a negative 0, and the counts are the epoch size.
    assert int((w == 1.0).sum()) == gd.effective_enum
    assert int((w == 0.0).sum()) == gd.effective_enum * gd.neg_samples
    positives = idx[:, w == 1.0]
    negatives = idx[:, w == 0.0]
    # Positives are real edges; negatives are rejected against the edge set
    # with the drawn edge's own sign (upstream's rejection loop).
    for (i, j), sign in zip(positives.T, s[w == 1.0]):
        assert (int(i), int(j), int(sign)) in gd.eset
    for (i, j), sign in zip(negatives.T, s[w == 0.0]):
        assert (int(i), int(j), int(sign)) not in gd.eset, (
            "a drawn negative is an existing edge")
    # Each negative hangs off a drawn anchor, neg_samples times, and carries
    # that edge's sign.
    assert np.array_equal(np.sort(negatives[0]), np.repeat(positives[0],
                                                           gd.neg_samples))
    assert np.array_equal(np.sort(s[w == 0.0]),
                          np.sort(np.tile(s[w == 1.0], gd.neg_samples)))
    # Same seed, same sample: the draw is the dataset's, not an ambient RNG.
    assert np.array_equal(gd.propose_shuffle(0)[0], idx)


def test_graph_dataset_len_ceils_for_a_partial_batch():
    gd = _graph_dataset()
    gd.getitem_size = 4
    assert len(gd) == 1             # ceil(4 / 4)
    gd.size = 5
    assert len(gd) == 2             # ceil(5 / 4), unlike AnnDataset's floor


def _spatial_edges_one_at_a_time(adj, seed):
    """Independent rejection sampler for sparse graphs."""
    m = adj.shape[0]
    i, j = np.nonzero(adj > 0)
    keep = i <= j
    pos = np.stack([i[keep], j[keep]], 1).astype(np.int64)
    known = set(zip(i, j))
    known |= {(b, a) for a, b in known}
    rng = np.random.RandomState(seed)
    neg = []
    while len(neg) < pos.shape[0]:
        a, b = rng.randint(0, m, 2)
        if a == b or (int(a), int(b)) in known:
            continue
        neg.append((a, b))
    return pos, np.asarray(neg, np.int64).reshape(-1, 2)


def test_the_spatial_negatives_match_the_one_at_a_time_loop():
    rng = np.random.RandomState(5)
    for m, deg, seed in ((20, 2, 3), (60, 8, 9), (200, 4, 7), (300, 30, 5)):
        adj = np.zeros((m, m), np.float32)
        adj[rng.randint(0, m, m * deg), rng.randint(0, m, m * deg)] = 1.0
        p_ref, n_ref = _spatial_edges_one_at_a_time(adj, seed)
        p, n = S._spatial_edges(adj, seed)
        assert np.array_equal(p, p_ref)
        assert np.array_equal(n, n_ref), (m, deg, n.shape, n_ref.shape)
        # no self-loop, no positive pair, in that order
        assert not np.any(n[:, 0] == n[:, 1])
        assert n.shape == (p.shape[0], 2)


def test_spatial_negatives_cannot_contradict_the_symmetric_decoder():
    adj = np.eye(3)
    adj[0, 1] = adj[1, 0] = 1
    pos, neg = S._spatial_edges(adj, 1)
    assert (0, 1) in map(tuple, pos)
    assert len(pos) == len(neg) == 4
    assert all(a != b and not adj[a, b] and not adj[b, a] for a, b in neg)


def test_dense_spatial_negatives_terminate_and_use_only_valid_pairs():
    for m in (1, 3, 20):
        pos, neg = S._spatial_edges(np.ones((m, m)), 1)
        assert len(pos) == m * (m + 1) // 2 and neg.shape == (0, 2)
    adj = np.ones((20, 20))
    adj[0, 1] = adj[1, 0] = 0
    pos, neg = S._spatial_edges(adj, 2)
    assert len(neg) == len(pos)
    assert all({a, b} == {0, 1} for a, b in neg)
    np.testing.assert_array_equal(neg, S._spatial_edges(adj, 2)[1])


def test_the_spatial_negatives_draw_down_from_the_same_seed():
    adj = np.zeros((40, 40), np.float32)
    adj[np.arange(40), (np.arange(40) + 1) % 40] = 1.0
    _, a = S._spatial_edges(adj, 11)
    _, b = S._spatial_edges(adj, 12)
    assert not np.array_equal(a, b)
    _, again = S._spatial_edges(adj, 11)
    assert np.array_equal(a, again)
