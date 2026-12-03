"""The host side: the guidance graph, its intervals and its degree arithmetic."""

import numpy as np

from statools.kernels.stamo._shaders import SHADERS

# =====================================================================
# host-side: the guidance graph, the minibatch collate and the epoch loop
#
# Upstream builds the guidance graph before training (``genomics.py``
# ``rna_anchored_guidance_graph`` 473, its ``window_graph`` 372,
# ``graph.py`` ``compose_multigraph`` 19 / ``reachable_vertices`` 97, and
# ``Bed.expand`` 185 / ``interval_dist`` 352 / ``dist_power_decay`` 445);
# then ``STAMOModel.fit`` (stamo.py 948) turns it into a ``GraphDataset``
# (data.py 800) and a ``AnnDataset`` (data.py 380) whose ``__getitem__``
# (524) appends each anchor's one-hop neighbours, and ``Trainer.fit``
# (base.py 116) runs the epochs with the ``LRScheduler`` and
# ``EarlyStopping`` plugins (plugins.py 176, 64).
#
# These pieces are host-side: numpy arrays in, numpy arrays out.  The
# arithmetic is the index selection, the edge sweep and the schedule; no
# model forward.
# =====================================================================


def attach(dev):
    """Compile this module's shaders onto an existing device, once."""
    for name, code in SHADERS.items():
        if name in dev.pipe:
            continue
        dev.pipe[name] = dev.dev.create_compute_pipeline(
            layout="auto",
            compute={"module": dev.dev.create_shader_module(code=code),
                     "entry_point": "main"})


def _spatial_edges(adj, seed):
    """The spatial edge loss's positive and negative pairs.

    ``sc.STAGATE.forward`` takes the upper triangle of ``nonzero(adj)`` as the
    positives (self-loops included, all of them, only shuffled), then hands
    ``remove_self_loops`` + ``add_self_loops`` to PyG's ``negative_sampling``:
    as many negatives as positives, no self-loop, no existing edge.  That
    sampler is host-side work; this draws it from ``seed`` so a step is
    reproducible, and a caller with its own negatives can pass them in.

    The draws are the ones the one-at-a-time loop made, in the same order:
    ``randint(0, m, (k, 2))`` fills an array element by element, so it is ``k``
    calls of ``randint(0, m, 2)`` with the same values, and the accepted pairs
    are a prefix of the same filtered candidate sequence.  A block that runs
    out before the count is reached keeps its unexamined tail for the next
    round (``queued``): dropping it would start the next block further along
    the stream than the loop got, and on a dense subgraph -- where roughly half
    the draws are rejected -- that happens at once and changes the negatives.
    Only the local generator's final state differs (a block may draw past the
    last pair it needs), and nothing reads it again.

    At tutorial width the loop cost 25 ms of a 32 ms call -- 1,883 accepted
    draws at ~13 us each, almost all of it per-call overhead in ``randint``
    (2026-11-29); the two agree pair for pair in
    ``test_the_spatial_negatives_match_the_one_at_a_time_loop``.
    """
    m = int(adj.shape[0])
    i, j = np.nonzero(adj > 0)
    keep = i <= j
    pos = np.stack([i[keep], j[keep]], 1).astype(np.int64)
    want = int(pos.shape[0])
    if want == 0:
        return pos, np.zeros((0, 2), np.int64)
    # Membership in `known`, without a Python set: the positive pairs, sorted,
    # searched once per block. One direction only -- the loop this replaces
    # wrote `{(b, a) for b, a in known}`, whose variables are already in the
    # tuple's order, so it re-added the same pairs and a reversed pair is a
    # legal negative here. That is the behaviour to keep, not to fix.
    fwd = np.sort(pos[:, 0] * m + pos[:, 1])

    def is_known(flat):
        return fwd[np.clip(np.searchsorted(fwd, flat), 0, fwd.size - 1)] == flat

    rng = np.random.RandomState(seed)
    out, got, queued = [], 0, None
    while got < want:
        block = rng.randint(0, m, (2 * (want - got) + 64, 2))
        if queued is not None and queued.size:
            # candidates a previous block drew but the loop never reached:
            # they come first, or the second block would start further along
            # the stream than the one-at-a-time loop got
            block = np.concatenate([queued, block])
        flat = block[:, 0] * m + block[:, 1]
        acc = np.flatnonzero((block[:, 0] != block[:, 1]) & ~is_known(flat))
        take = min(want - got, int(acc.size))
        if take:
            out.append(block[acc[:take]])
            queued = block[acc[take - 1] + 1:]
            got += take
        else:
            queued = block[:0]
    return pos, np.concatenate(out, 0).astype(np.int64)


# ------------------------------------------------------- the guidance graph
def dist_power_decay(d):
    r"""``genomics.dist_power_decay`` (445): ``((d + 1000) / 1000) ** -0.75``."""
    return ((abs(d) + 1000.0) / 1000.0) ** -0.75


def _interval_dist(chrom_a, a_start, a_stop, chrom_b, b_start, b_stop):
    """``genomics.interval_dist`` (352), on half-open intervals.

    Cross-chromosome intervals are infinitely far apart, signed by the
    chromosome names; touching intervals (``a_stop == b_start``) are one bp
    apart, not zero, because the overlap test is strict (``start < stop``).
    """
    if chrom_a != chrom_b:
        return float("inf") * (-1 if chrom_a < chrom_b else 1)
    if a_start < b_stop and b_start < a_stop:
        return 0
    if a_stop <= b_start:
        return a_stop - b_start - 1
    return a_start - b_stop + 1


def _sort_intervals(chrom, start, stop):
    """The order ``bedtools sort`` produces: chromosome name, then start.

    pybedtools calls ``bedtools sort``, which orders by chromosome
    (lexicographic) then start; ties are left to the implementation, so the
    inputs here should have distinct starts per chromosome.  The index array
    returned keeps the original positions so names stay attached.
    """
    order = np.lexsort((stop, start, np.asarray(chrom, dtype=object)))
    return order


def window_edges(left, right, window_size):
    """``genomics.window_graph`` (372)'s sweep, without pybedtools.

    ``left`` and ``right`` are dictionaries of parallel arrays
    (``chrom``, ``start``, ``stop``, ``name``).  Both are sorted by
    chromosome then start, and a left feature is connected to every right
    feature whose signed distance falls in ``[-window_size, window_size]``.
    The sweep keeps a window of right features already seen; a feature that
    has fallen further than ``window_size`` behind is dropped, and the scan
    of unseen right features breaks as soon as one lies beyond
    ``window_size`` ahead.

    Returns ``(left_pos, right_pos, dist)`` as arrays of original row
    positions, in edge-insertion order.
    """
    li = _sort_intervals(left["chrom"], left["start"], left["stop"])
    ri = _sort_intervals(right["chrom"], right["start"], right["stop"])
    lc = [left["chrom"][i] for i in li]
    ls = [int(left["start"][i]) for i in li]
    le = [int(left["stop"][i]) for i in li]
    rc = [right["chrom"][i] for i in ri]
    rs = [int(right["start"][i]) for i in ri]
    re_ = [int(right["stop"][i]) for i in ri]
    window = []          # positions into the sorted right arrays, in insertion order
    pos = 0              # next unseen right feature
    out_l, out_r, out_d = [], [], []
    for a in range(len(li)):
        keep = True
        for b in list(window):
            d = _interval_dist(lc[a], ls[a], le[a], rc[b], rs[b], re_[b])
            if -window_size <= d <= window_size:
                out_l.append(li[a])
                out_r.append(ri[b])
                out_d.append(d)
            elif d > window_size:
                window.remove(b)
            else:
                keep = False
                break
        if not keep:
            continue
        while pos < len(rc):
            d = _interval_dist(lc[a], ls[a], le[a], rc[pos], rs[pos], re_[pos])
            if -window_size <= d <= window_size:
                out_l.append(li[a])
                out_r.append(ri[pos])
                out_d.append(d)
            elif d > window_size:
                pos += 1
                continue
            window.append(pos)
            pos += 1
            if d < -window_size:
                break
    return (np.asarray(out_l, np.int64), np.asarray(out_r, np.int64),
            np.asarray(out_d, np.int64))


class Guidance:
    """A directed multigraph with the iteration order networkx gives.

    ``networkx`` iterates a ``MultiDiGraph``'s edges grouped by source node,
    in node-insertion order and, within a node, in adjacency-insertion
    order.  ``GraphDataset.graph2triplet`` (data.py 866) walks that order and
    the edge order then decides which edge each random draw lands on, so it
    has to be reproduced, not just the edge set.

    ``names`` is the vertex insertion order and ``edge_names()`` yields
    ``(src, dst, weight, sign, kind)`` in iteration order -- names, not
    indices, so a graph survives a reload.
    """

    def __init__(self):
        self.names = []
        self._idx = {}
        self._out = {}       # name -> list of (dst_name, weight, sign, kind)

    @classmethod
    def from_edges(cls, names, edges):
        """Build from an explicit vertex order and an explicit edge order.

        The order is networkx's: vertices in insertion order, edges grouped by
        source and, within a source, in insertion order.  Read a graphml with
        ``for (u, v, key), d in nx_graph.edges.items()`` to get that order.
        """
        g = cls()
        for n in names:
            if n not in g._idx:
                g._idx[n] = len(g.names)
                g.names.append(n)
                g._out[n] = []
        for u, v, w, s, kind in edges:
            g._out[u].append((v, w, s, kind))
        return g

    def add_edge(self, u, v, weight, sign, kind):
        for n in (u, v):
            if n not in self._idx:
                self._idx[n] = len(self.names)
                self.names.append(n)
                self._out[n] = []
        self._out[u].append((v, weight, sign, kind))

    def edge_names(self):
        """Edges as ``(u, v, weight, sign, kind)``, in upstream's order."""
        for u in self.names:
            for v, w, s, kind in self._out[u]:
                yield u, v, w, s, kind

    def subgraph(self, keep):
        """``nx.Graph.subgraph``: both endpoints kept, order preserved."""
        keep = set(keep)
        g = Guidance()
        for n in self.names:
            if n in keep:
                g._idx[n] = len(g.names)
                g.names.append(n)
                g._out[n] = []
        for u, v, w, s, kind in self.edge_names():
            if u in keep and v in keep:
                g._out[u].append((v, w, s, kind))
        return g

    def reverse(self, kind=None):
        """``networkx.reverse``: re-added in *this* graph's iteration order.

        ``kind`` relabels the reversed edges; upstream sets them to ``"rev"``
        before composing (genomics.py 573-575).
        """
        g = Guidance()
        for u, v, w, s, k in self.edge_names():
            g.add_edge(v, u, w, s, kind if kind is not None else k)
        return g

    def compose(self, other):
        """``graph.compose_multigraph`` (19): this graph's edges then other's."""
        g = Guidance()
        for u, v, w, s, kind in self.edge_names():
            g.add_edge(u, v, w, s, kind)
        for u, v, w, s, kind in other.edge_names():
            g.add_edge(u, v, w, s, kind)
        return g

    def reachable(self, source):
        """``graph.reachable_vertices`` (97): forward descendants plus source."""
        seen = set()
        stack = [n for n in source if n in self._idx]
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            for v, _, _, _ in self._out[n]:
                if v not in seen:
                    stack.append(v)
        return seen


def rna_anchored_guidance_graph(rna, others, gene_region="combined",
                                promoter_len=2000, extend_range=0,
                                extend_fn=dist_power_decay, signs=None,
                                propagate_highly_variable=True):
    """``genomics.rna_anchored_guidance_graph`` (473), on numpy arrays.

    ``rna`` and each of ``others`` are dictionaries of ``name``, ``chrom``,
    ``start``, ``stop``; ``rna`` also carries ``strand`` (+/-/.), used by
    ``gene_region="combined"`` which expands every gene ``promoter_len`` bp
    upstream of its transcription start site only (``Bed.expand`` 185 with
    asymmetric arguments is strand-aware).  ``highly_variable`` is a boolean
    array on both sides when ``propagate_highly_variable`` is set.

    Each ``others`` dataset is one window graph over the same RNA bed,
    signed by ``signs`` (default +1); the graphs are composed, made
    symmetric by composing with the reversed graph, and every feature gets a
    self-loop of weight 1.  Returns ``(guidance, propagated)``, where
    ``propagated`` has one boolean mask per ``others`` dataset (the HVG flags
    upstream writes back into ``other.var``).
    """
    signs = [1] * len(others) if signs is None else list(signs)
    if len(others) != len(signs):
        raise ValueError("Length of `others` and `signs` must match!")
    if set(signs).difference({-1, 1}):
        raise ValueError("`signs` can only contain {-1, 1}!")

    left = {"chrom": list(rna["chrom"]),
            "start": np.asarray(rna["start"], np.int64),
            "stop": np.asarray(rna["stop"], np.int64),
            "name": list(rna["name"])}
    if gene_region in ("combined", "promoter"):
        strand = rna.get("strand")
        if strand is None:
            raise ValueError(f"`gene_region='{gene_region}'` reads strand")
        pos = np.asarray([s == "+" for s in strand])
        neg = np.asarray([s == "-" for s in strand])
        if pos.sum() + neg.sum() != pos.size:
            raise ValueError("Not all features are strand specific!")
        if gene_region == "promoter":
            # strand_specific_start_site (147): a one-bp TSS interval
            left["stop"] = np.where(pos, left["start"] + 1, left["stop"])
            left["start"] = np.where(neg, left["stop"] - 1, left["start"])
        # Bed.expand(promoter_len, 0) (185), asymmetric => strand-aware
        left["start"] = np.where(pos, left["start"] - promoter_len,
                                 left["start"])
        left["stop"] = np.where(neg, left["stop"] + promoter_len, left["stop"])
        left["start"] = np.maximum(left["start"], 0)
    elif gene_region != "gene_body":
        raise ValueError("Unrecognized `gene_region`!")

    graph = Guidance()
    for other, sign in zip(others, signs):
        right = {"chrom": list(other["chrom"]),
                 "start": np.asarray(other["start"], np.int64),
                 "stop": np.asarray(other["stop"], np.int64),
                 "name": list(other["name"])}
        lp, rp, dist = window_edges(left, right, extend_range)
        for a, b, d in zip(lp, rp, dist):
            graph.add_edge(left["name"][int(a)], right["name"][int(b)],
                           float(extend_fn(abs(int(d)))), int(sign), "fwd")

    if propagate_highly_variable:
        hvg = [n for n, h in zip(rna["name"], rna["highly_variable"]) if h]
        reach = graph.reachable(hvg)
        propagated = [[n in reach for n in other["name"]] for other in others]
    else:
        propagated = [list(other["highly_variable"]) for other in others]

    graph = graph.compose(graph.reverse(kind="rev"))

    # every feature in every dataset gets a self-loop (genomics.py 585-589);
    # upstream iterates a set here, so the insertion order of *isolated*
    # features is hash-dependent there and first-seen here
    done = set()
    for ds in (rna,) + tuple(others):
        for n in ds["name"]:
            if n not in done:
                done.add(n)
                graph.add_edge(n, n, 1.0, 1, "loop")
    return graph, propagated


def vertex_degrees(eidx, ewt, vnum=None, direction="both"):
    """``num.vertex_degrees`` (315): weighted degree, scipy's coo sum.

    scipy sums in the matrix's dtype, so the result keeps the weights' dtype;
    the graph's probabilities are computed in it and drive ``numpy``'s
    sampler, which means the dtype is part of the sampling, not cosmetic.
    The sums themselves are accumulated in float64 and cast, so a graph with
    non-unit weights can differ from scipy's float32 accumulation in the last
    bit.
    """
    eidx = np.asarray(eidx, np.int64)
    ewt = np.asarray(ewt)
    dtype = ewt.dtype
    vnum = int(eidx.max()) + 1 if vnum is None else int(vnum)
    if direction == "in":
        return np.bincount(eidx[1], weights=ewt, minlength=vnum).astype(dtype)
    if direction == "out":
        return np.bincount(eidx[0], weights=ewt, minlength=vnum).astype(dtype)
    if direction == "both":
        deg = (np.bincount(eidx[0], weights=ewt, minlength=vnum)
               + np.bincount(eidx[1], weights=ewt, minlength=vnum)).astype(dtype)
        loop = np.bincount(eidx[1][eidx[0] == eidx[1]],
                           weights=ewt[eidx[0] == eidx[1]],
                           minlength=vnum).astype(dtype)
        return deg - loop
    raise ValueError("Unrecognized direction!")


def normalize_edges(eidx, ewt, method="keepvar"):
    """``num.normalize_edges`` (349), the "keepvar" default the trainer uses.

    ``keepvar`` divides each edge by the square root of its target's
    in-degree; vertices with no in-edges normalise to zero (the
    ``~isfinite`` branch) rather than to infinity.
    """
    if method not in ("in", "out", "sym", "keepvar"):
        raise ValueError("Unrecognized method!")
    eidx = np.asarray(eidx, np.int64)
    ewt = np.asarray(ewt)
    enorm = np.array(ewt, copy=True)
    if method in ("in", "keepvar", "sym"):
        deg = vertex_degrees(eidx, ewt, direction="in")
        with np.errstate(divide="ignore"):
            norm = np.power(deg[eidx[1]], -1 if method == "in" else -0.5)
        norm[~np.isfinite(norm)] = 0.0
        enorm = enorm * norm
    if method in ("out", "sym"):
        deg = vertex_degrees(eidx, ewt, direction="out")
        with np.errstate(divide="ignore"):
            norm = np.power(deg[eidx[0]], -1 if method == "out" else -0.5)
        norm[~np.isfinite(norm)] = 0.0
        enorm = enorm * norm
    return enorm


def edge_triplets(guidance, vertices):
    """``GraphDataset.graph2triplet`` (866): edges as index/weight/sign arrays.

    The graph is iterated in its own order (see :class:`Guidance`), and each
    endpoint is looked up in ``vertices``.  Upstream's directed conversion is
    the identity for a guidance graph, which is already directed.
    """
    vertices = list(vertices)
    pos = {n: i for i, n in enumerate(vertices)}
    i, j, w, s = [], [], [], []
    for u, v, weight, sign, _kind in guidance.edge_names():
        if u not in pos or v not in pos:
            raise ValueError("Missing vertices!")
        i.append(pos[u])
        j.append(pos[v])
        w.append(weight)
        s.append(sign)
    # ``get_default_numpy_dtype()`` casts the weights and signs to float32
    # (data.py 863-866); the sampling probabilities are computed in it
    return (np.stack([np.asarray(i, np.int64), np.asarray(j, np.int64)])
            if i else np.zeros((2, 0), np.int64),
            np.asarray(w, np.float32), np.asarray(s, np.float32))


def _get_indexer(haystack, needles):
    """``pandas.Index.get_indexer`` on a list of names: -1 where absent."""
    pos = {n: i for i, n in enumerate(haystack)}
    return np.asarray([pos.get(n, -1) for n in needles], np.int64)
