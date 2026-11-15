"""STAligner's mutual-nearest-neighbour pairing, on the host.

There are no gradients here, so there is no WGSL: this module turns an
embedding into the three index arrays ``kernels/staligner.Triplets`` consumes.
Upstream's ``mnn_utils.create_dictionary_mnn`` is the definition, and
``tests/check_mnn.py`` runs upstream's own function against this module.

The k nearest neighbours are **sklearn's**, not this repository's.  The search
is a classic with a mature implementation, and the hand-written version that
used to sit in :func:`kneighbors` was 28x slower at 3,600 spots and 87x at
8,000 (measured, d=50, k=50), because it built an ``(n, m, d)`` difference
array -- 5.2 GB at 3,600, 160 GB at 20,000.  What this module ports is the
pairing on top of the search.  Cost: ``pip install statools[knn]``.

Four functions, arrays in and arrays/lists out:

* :func:`kneighbors` -- the k nearest rows of ``dst`` for each row of
  ``src``, Euclidean, through the same estimator upstream uses
  (``NearestNeighbors(n_neighbors=k, p=2)``).  Using the estimator rather
  than re-deriving it is what makes the tie behaviour agree with the
  reference by construction: ties are sklearn's to define, on both sides.
* :func:`mutual` -- the two kNN querys intersected after transposing the
  second, which is all upstream's ``mnn()`` does once ``nn`` has returned its
  two sets.
* :func:`create_dictionary` -- upstream's ``mnns``: one dict per ordered
  batch pair, keyed by the anchor's name.  See :func:`create_dictionary` for
  the two orders that matter.
* :func:`aligner_triplets` -- ``train_STAligner.py:194-226``: the anchor and
  its first MNN partner, and one uniform negative from the anchor's own batch.

The only third-party import is sklearn, made inside the one function
that needs it; the pairing itself is numpy.
"""
import itertools

import numpy as np

from statools.errors import ToolError


def _as_float(a):
    a = np.asarray(a, dtype=np.float64)
    return a


def kneighbors(src, dst, k):
    """The k nearest rows of ``dst`` for each row of ``src``: sklearn's search.

    This is a library call on purpose.  Nearest-neighbour search is a classic
    with a mature implementation, and the hand-written version this module
    carried was 32x slower at 3,600 spots and 87x at 8,000 (measured at d=50,
    k=50), because it materialised an ``(n, m, d)`` difference array: 5.2 GB
    at 3,600 and 160 GB at 20,000, where it simply cannot run.  The port's
    subject is the MNN *pairing* below, not the search.  Upstream calls the
    same estimator (``mnn_utils.n_``: ``NearestNeighbors(n_neighbors=knn,
    p=metric_p)``), so the tie behaviour is now theirs to define, and it
    agrees with the reference by construction rather than by argument.

    ``pip install statools[knn]`` brings scikit-learn; without it this raises
    ``ToolError`` with that instruction rather than a bare ImportError.

    Raises ``ValueError`` when ``k`` exceeds ``len(dst)``, as sklearn does.
    """
    src, dst = _as_float(src), _as_float(dst)
    if src.ndim != 2 or dst.ndim != 2 or src.shape[1] != dst.shape[1]:
        raise ValueError("src and dst must be 2-D with the same width")
    if k < 1:
        raise ValueError("k must be positive")
    if k > len(dst):
        raise ValueError(f"k={k} exceeds the {len(dst)} points in dst")
    try:
        from sklearn.neighbors import NearestNeighbors
    except ImportError as exc:
        raise ToolError(
            "knn_unavailable",
            "the MNN pairing searches with scikit-learn's NearestNeighbors "
            "(the same estimator upstream uses) and scikit-learn is not "
            "installed",
            fix="pip install statools[knn]",
            retry_with=None,
        ) from exc
    nn = NearestNeighbors(n_neighbors=k, p=2).fit(dst)
    return nn.kneighbors(src, return_distance=False)


def _pair_set(src, dst, src_names, dst_names, k):
    """Upstream's ``nn``: ``(src_name, dst_name)`` for every kNN edge, a set.

    Built row-major over ``src`` and then over the k columns, exactly as
    upstream adds to its set, because the set's iteration order -- not just
    its contents -- decides the dictionary order downstream (CPython scopes
    that order to ``PYTHONHASHSEED``, as it does upstream's).
    """
    ind = kneighbors(src, dst, k)
    match = set()
    for a in range(ind.shape[0]):
        for b_i in ind[a]:
            match.add((src_names[a], dst_names[b_i]))
    return match


def _mutual_name_pairs(src, dst, src_names, dst_names, k):
    """Upstream's ``mnn()``: ``match1 & set((b, a) for a, b in match2)``.

    The name tuples (not integer positions) are what is intersected, so the
    result's iteration order matches upstream's name-keyed set; see
    :func:`_pair_set`.
    """
    match1 = _pair_set(src, dst, src_names, dst_names, k)
    match2 = _pair_set(dst, src, dst_names, src_names, k)
    return match1 & {(b, a) for a, b in match2}


def mutual(src, dst, k):
    """The mutual-nearest-neighbour set as ``(src_index, dst_index)`` tuples.

    Both directions are asked with :func:`kneighbors`; the second is
    transposed before the intersection, as upstream's ``mnn()`` does.  The
    result is a Python ``set`` and its iteration order is CPython's, not a
    documented order -- :func:`create_dictionary` does not use it for ordering
    for that reason.
    """
    src, dst = _as_float(src), _as_float(dst)
    n_src, n_dst = len(src), len(dst)
    return {(int(a), int(b)) for a, b in _mutual_name_pairs(
        src, dst, list(range(n_src)), list(range(n_dst)), k)}


def _unique_first_seen(values):
    """pandas' ``.unique()`` order: first appearance, not sorted."""
    seen = {}
    out = []
    for v in values:
        key = v.item() if isinstance(v, np.generic) else v
        if key not in seen:
            seen[key] = True
            out.append(key)
    return out


def create_dictionary(embs, names, batches, k, iter_comb=None):
    """Upstream's ``mnns``: ``{"<batch_i>_<batch_j>": {anchor: [partners]}}``.

    ``embs`` is one embedding matrix for all spots, ``names`` the matching
    spot names and ``batches`` their batch labels.  The batches are ordered by
    first appearance (pandas' ``unique()``), and batch pairs come from
    ``itertools.combinations(range(n_batches), 2)`` unless ``iter_comb`` names
    a subset.  For pair ``(i, j)``, batch ``j`` is queried against batch ``i``
    -- so the anchors are ``j``'s spots and the partners ``i``'s, while the
    key is ``"<batch_i>_<batch_j>"``, as upstream writes it.

    Two orders, neither arbitrary:

    * **the dict's key order**, and the order of anchors inside each dict, is
      the order nodes are first seen while the MNN edge set is added to
      networkx' ``Graph`` -- that is, the iteration order of the mutual set;
    * **the partner list's order** is ``np.split(adj.indices, ...)`` on
      ``networkx.adjacency_matrix``'s CSR matrix.  Its indices are sorted by
      node position (scipy canonicalises COO to CSR), so a partner list is
      sorted by the partner's node position, which is also the first-seen
      node order.

    Both are reproduced here from the same name-keyed set upstream builds, so
    an in-process comparison sees the same order; across processes the anchor
    order follows ``PYTHONHASHSEED`` exactly as upstream's does.
    """
    embs, names = _as_float(embs), list(names)
    batches = list(batches)
    if len(embs) != len(names) or len(names) != len(batches):
        raise ValueError("embs, names and batches must have the same length")
    uniq = _unique_first_seen(batches)
    n = len(embs)
    if len(uniq) < 2:
        return {}
    if iter_comb is None:
        iter_comb = list(itertools.combinations(range(len(uniq)), 2))

    members = {u: [p for p in range(n) if batches[p] == u] for u in uniq}
    mnns = {}
    for comb in iter_comb:
        i, j = comb[0], comb[1]
        key = str(uniq[i]) + "_" + str(uniq[j])
        mnns[key] = {}
        new = members[uniq[j]]          # queried batch, the anchors
        ref = members[uniq[i]]          # reference batch, the partners
        match = _mutual_name_pairs(embs[new], embs[ref],
                                   [names[p] for p in new],
                                   [names[p] for p in ref], k)
        # networkx Graph.add_edges_from: nodes are first-seen edge endpoints.
        node_pos, order = {}, []
        for a, b in match:
            for node in (a, b):
                if node not in node_pos:
                    node_pos[node] = len(order)
                    order.append(node)
        adj = [[] for _ in order]
        for a, b in match:
            adj[node_pos[a]].append(node_pos[b])
            adj[node_pos[b]].append(node_pos[a])
        for row in adj:
            row.sort()                  # CSR indices are node-position sorted
        for pos, anchor in enumerate(order):
            mnns[key][anchor] = [order[q] for q in adj[pos]]
    return mnns


def aligner_triplets(embs, names, batches, k, iter_comb=None, rng=np.random):
    """``train_STAligner.py:194-226``: anchor, first MNN partner, negative.

    For every anchor in every ``mnns`` dict, in dict order: the anchor itself,
    its **first** partner from the ordered partner list, and one uniformly
    drawn spot from the anchor's own batch.  ``rng`` supplies the draw through
    ``rng.randint(len(batch))``; pass ``np.random.RandomState(seed)`` to make
    the stream the caller's (the default is the global ``np.random``, which is
    what upstream uses).  ``rng`` must expose ``randint``.

    Returns three integer arrays indexing the concatenated ``names`` list, in
    the order the pairs are visited.  Upstream's ``np.append`` from an empty
    list makes them float64; the values are the same, the dtype is not.
    """
    embs, names, batches = _as_float(embs), list(names), list(batches)
    mnns = create_dictionary(embs, names, batches, k, iter_comb)
    uniq = _unique_first_seen(batches)
    member_names = {u: [names[p] for p in range(len(names))
                        if batches[p] == u] for u in uniq}
    batch_of = {names[p]: batches[p] for p in range(len(names))}
    index_of = {name: p for p, name in enumerate(names)}

    anchor_ind, positive_ind, negative_ind = [], [], []
    for pair in mnns:
        for anchor in mnns[pair]:
            partners = mnns[pair][anchor]
            own = member_names[batch_of[anchor]]
            anchor_ind.append(index_of[anchor])
            positive_ind.append(index_of[partners[0]])
            negative_ind.append(index_of[own[rng.randint(len(own))]])
    return (np.asarray(anchor_ind, dtype=np.intp),
            np.asarray(positive_ind, dtype=np.intp),
            np.asarray(negative_ind, dtype=np.intp))
