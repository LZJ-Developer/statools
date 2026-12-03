"""``LightGCN``'s forward side: graphs, gated propagation and BPR scoring."""

from contextlib import contextmanager

import numpy as np

from statools.kernels.core import U, fbits
from statools.kernels.seareg._dispatch import _CSR, _grid, _Rec
from statools.kernels.seareg._graph import _Batch, _batch_bytes, _Graph

__all__ = ["_LGCNForward"]


class _LGCNForward:
    def set_graph(self, src, dst, att):
        """The symmetric block adjacency, normalised by the caller."""
        self.use_graph(self.prepare_graph(src, dst, att, "sr_g"))

    def prepare_graph(self, src, dst, att, tag):
        """Build one block adjacency's device state; hold it and pass it later.

        The sampler hands every step the graph of its shard, and a shard's graph
        is fixed for a whole ``reshard_every`` window, so preparing it once is
        the difference between an ordering cost per step and one per window.
        """
        return _Graph(self.dev, src, dst, att, self.n, tag)

    def use_graph(self, graph):
        self.graph = graph

    def release_graph(self, graph):
        """Free a prepared graph: its buffers and the bind groups built on them.

        A sampler that reshards every hundred epochs hands over sixty new shard
        graphs per window; keeping the old window's would grow without bound,
        and dropping the objects alone frees nothing -- the bind groups hold the
        buffers alive.
        """
        names = (graph.csr.src, graph.csr.sd, graph.csr.ed, graph.att)
        gone = set()
        for name in names:
            buf = self.dev.names.pop(name, None)
            if buf is not None:
                gone.add(id(buf))
        if gone:
            for key in [k for k in self.dev._slot if gone.intersection(k[1])]:
                self.dev._slot.pop(key)
        if getattr(self, "graph", None) is graph:
            self.graph = None

    def set_spatial(self, src, dst, att, att_unscaled=None):
        """The normalised spot graph, already scaled by ``r_spatial``.

        ``att_unscaled`` is the same graph without ``r_spatial``: the depth
        gate's neighbourhood mean divides by a sum of the graph's own weights,
        so it must not carry the radius. Passing it is what makes ``set_gate``
        usable; without it the gate falls back to the scaled weights.
        """
        self.spatial = _CSR(self.dev, src, dst, self.n_spot, "sr_s")
        a = np.asarray(att, np.float32)[self.spatial.order]
        self.dev.register({
            "sr_s_att": self.dev.up(a),
            "sr_s_att1": self.dev.up(a if att_unscaled is None else
                                     np.asarray(att_unscaled, np.float32)
                                     [self.spatial.order]),
            "sr_sout": self.dev.buf((self.n_spot, self.dim))})

    def set_gate(self, gate, coefficient, eps=1e-8):
        """Install the adaptive depth gate's per-spot coefficients.

        ``gate`` is ``g`` (how much of a spot's own first-layer message is
        untrusted) and ``coefficient`` is the receiver weight the learned
        gate ends up multiplying ``clean - u1`` by: protection, coherence gain
        and the microgain budget all fold into it upstream. The forward then
        replaces ``u1`` with ``u1 + c * (S(u1*(1-g)) / max(S(1-g), eps) - u1)``
        and the backward differentiates that row-wise mean.

        The reciprocal normaliser depends only on ``g`` and the graph, so it is
        built here, once per refresh, rather than read back per step.
        """
        ns, d = self.n_spot, self.dim
        if self.spatial is None:
            raise ValueError("set_spatial must come before set_gate")
        g = np.asarray(gate, np.float32).reshape(-1)
        c = np.asarray(coefficient, np.float32).reshape(-1)
        if g.size != ns or c.size != ns:
            raise ValueError(f"gate needs one coefficient per spot ({ns})")
        w = np.float32(1.0) - g
        self.dev.register({
            "sr_gw": self.dev.up(w), "sr_gcoef": self.dev.up(c),
            "sr_gomc": self.dev.up(np.float32(1.0) - c),
            "sr_gden": self.dev.buf((ns,)), "sr_gcinv": self.dev.buf((ns,)),
            "sr_gcc": self.dev.buf((ns,)),
            "sr_gy": self.dev.buf((ns, d)), "sr_gx": self.dev.buf((ns, d)),
            "sr_gz": self.dev.buf((ns, d)), "sr_gfx": self.dev.buf((ns, d)),
            "sr_gfnum": self.dev.buf((ns, d))})
        self.gated = True
        self._gate_eps = float(eps)
        with self.batched():
            self._spmm("sr_s_att1", self.spatial, "sr_gw", "sr_gden", ns, dim=1)
            groups, stride = _grid(ns)
            self._run("sr_recip", ["sr_gden", "sr_gcinv"],
                      U(ns, stride, 0, 0, fbits(self._gate_eps)), groups)
            # the receiver-side weight of the corrected mean: c / max(den, eps)
            self._run("sr_rowmul", ["sr_gcinv", "sr_gcoef", "sr_gcc"],
                      U(1, ns, stride), groups)

    def clear_gate(self):
        """Back to the plain two-layer propagation."""
        self.gated = False

    def set_dna(self, src, dst, att, rd=1.0):
        """The normalised peak/motif block adjacency, and upstream's ``r_dna``.

        ``att`` is ``D`` unscaled. ``propagate`` applies ``r_dna`` to the
        *peak* half of ``D x`` only -- upstream's ``p1 = p1 + r_dna * p1d``
        next to ``k1 = split(...)[1]`` -- so the motif half, and the motif
        table's gradient, stay unweighted. Folding ``r_dna`` into the
        adjacency (which this did) squares it on the second pass and scales
        the motif gradient by it.
        """
        if not self.n_kmer:
            raise ValueError("the DNA graph needs the motif table (n_kmer > 0)")
        self.rd = float(rd)
        self.dna = _CSR(self.dev, src, dst, self.n_peak + self.n_kmer, "sr_d")
        self.dev.register({
            "sr_d_att": self.dev.up(
                np.asarray(att, np.float32)[self.dna.order]),
            # row weights the propagate/backward passes apply to the peak half
            "sr_rdv": self.dev.up(np.full(
                self.n_peak + self.n_kmer, self.rd, np.float32)),
            "sr_rdp": self.dev.up(np.full(self.n_peak, self.rd, np.float32)),
        })

    @contextmanager
    def batched(self):
        """Record the whole phase into one command buffer, if not already in one."""
        outer = self._r is not None
        if not outer:
            self._r = _Rec(self.dev)
        try:
            yield
        finally:
            if not outer and self._r is not None:
                r, self._r = self._r, None
                r.end()

    def propagate(self):
        """``model.py:propagate`` for two layers, with the two optional terms."""
        d, ns, npx, nm = self.dim, self.n_spot, self.n_peak, self.n_kmer
        self._spmm(self.graph.att, self.graph.csr, "sr_emb", "sr_x1", self.n)
        if self.gated:
            # u1 <- (1-c) u1 + c * clean, clean the gate-trusted part of the
            # spot's neighbourhood, taken before the radius term below
            self._rowscale("sr_gw", "sr_x1", "sr_gfx", ns * d)
            self._spmm("sr_s_att1", self.spatial, "sr_gfx", "sr_gfnum", ns)
            self._rowscale("sr_gcinv", "sr_gfnum", "sr_gfx", ns * d)
            self._rowlin("sr_gomc", "sr_gcoef", "sr_x1", "sr_gfx", "sr_gz", ns * d)
            self._copy("sr_gz", "sr_x1", ns * d)
        if self.spatial is not None:
            self._spmm("sr_s_att", self.spatial, "sr_emb", "sr_sout", ns)
            self._add("sr_sout", "sr_x1", ns * d, dst_off=0)
        if self.dna is not None:
            self._copy("sr_emb", "sr_pk0", npx * d, src_off=ns * d)
            self._copy("sr_kmer", "sr_pk0", nm * d, dst_off=npx * d)
            self._spmm("sr_d_att", self.dna, "sr_pk0", "sr_d1out", npx + nm)
            # p1 += r_dna * (D [p0; k0])_peak, and the motif rows here are
            # k1 = (D [p0; k0])_motif unscaled: upstream hands them to the
            # second pass and to kout without r_dna.
            self._rowscale("sr_rdp", "sr_d1out", "sr_pk1", npx * d)
            self._add("sr_pk1", "sr_x1", npx * d, dst_off=ns * d)
            self._copy("sr_d1out", "sr_k1", nm * d, src_off=npx * d)
        self._spmm(self.graph.att, self.graph.csr, "sr_x1", "sr_x2", self.n)
        if self.spatial is not None:
            self._spmm("sr_s_att", self.spatial, "sr_x1", "sr_sout", ns)
            self._add("sr_sout", "sr_x2", ns * d, dst_off=0)
        if self.dna is not None:
            self._copy("sr_x1", "sr_pk1", npx * d, src_off=ns * d)
            self._copy("sr_k1", "sr_pk1", nm * d, dst_off=npx * d)
            self._spmm("sr_d_att", self.dna, "sr_pk1", "sr_d1out", npx + nm)
            self._rowscale("sr_rdp", "sr_d1out", "sr_pk1", npx * d)
            self._add("sr_pk1", "sr_x2", npx * d, dst_off=ns * d)
            # kout = k1 + (D [p1; k1])_motif, both unscaled (model.py:47-53)
            self._copy("sr_k1", "sr_kout", nm * d)
            self._add("sr_d1out", "sr_kout", nm * d, src_off=npx * d)
        self._add("sr_x1", "sr_x2", self.n * d)
        self._copy("sr_x2", "sr_uout", ns * d)
        self._copy("sr_x2", "sr_pout", npx * d, src_off=ns * d)

    def peak_embedding(self):
        """The propagated peak table (``pout``), ``(n_peak, dim)``.

        ``forward``/``propagate`` writes it beside ``uout`` and it is export-only
        there; the downstream regional contrast reads it the way the motif table
        is read, from the state the last ``propagate`` left.
        """
        return self.dev.read("sr_pout", (self.n_peak, self.dim)).copy()

    def motif_embedding(self):
        """``kout = k1 + k2``: upstream's propagated motif table.

        ``propagate`` computes it on every call; it is export-only (no loss
        term reads it), so ``backward`` does not treat it as an output. Same
        shape as the motif table: ``(n_motif, dim)``.
        """
        if not self.n_kmer:
            raise ValueError("the motif embedding needs the motif table")
        return self.dev.read("sr_kout", (self.n_kmer, self.dim)).copy()

    def set_bpr(self, usr, pos, neg, w=None, weight=None):
        """Load one sampler batch into the scratch slot and order its edge lists.

        ``usr``/``pos`` are per group and ``neg`` per triplet (``pn_r`` triplets
        share one group). ``weight`` is the single value every triplet carries
        (the objective's ``1/T``); ``w`` is a per-triplet array, which the
        checks use. Both orderings are counting sorts on the device: sorting
        millions of triplets on the host cost more than the whole step.

        A training loop that revisits the same shards should call ``batch``
        instead, which keeps each shard resident and skips the upload.
        """
        self._fill(self._scratch, usr, pos, neg, w, weight)

    def batch(self, slot, usr, pos, neg, weight):
        """Make ``slot``'s batch active, uploading and ordering only on a miss.

        ``slot`` must determine the arrays: upstream hands the same shard back
        for every epoch of a negative-refresh window, and re-uploading three
        multi-megabyte index arrays per step is then the largest single cost in
        the step (26 MB measured 7.5--12 ms through the staging path, against
        ~1 ms per edge list for the sort it feeds). Eviction is
        least-recently-used within ``budget``.
        """
        hit = self._batches.get(slot)
        if (hit is not None and hit.groups == int(np.asarray(usr).size)
                and hit.triplets == int(np.asarray(neg).size)):
            self.b = hit
            self._order.remove(slot)
            self._order.append(slot)
            return hit
        if hit is not None:
            self._batches.pop(slot)
            self._order.remove(slot)
            self._bytes -= hit.bytes()
            self._release(hit)
        need = _batch_bytes(int(np.asarray(usr).size), int(np.asarray(neg).size))
        while self._order and self._bytes + need > self.budget:
            old = self._batches.pop(self._order.pop(0))
            self._bytes -= old.bytes()
            self._release(old)
        fresh = _Batch(self, self._next_id)
        self._next_id += 1
        self._batches[slot] = fresh
        self._fill(fresh, usr, pos, neg, None, weight)
        self._order.append(slot)
        self._bytes += fresh.bytes()
        return fresh

    def _score(self):
        dev, D, b = self.dev, self.dim, self.b
        R, G = b.R, b.groups
        base = 0
        while base < G:
            take = min(65535 * 4, G - base)
            enc = dev.create_command_encoder()
            cp = dev.pass_(enc)
            dev.dispatch(cp, "sr_score",
                         ["sr_uout", "sr_pout", b.usr, b.pos, b.neg,
                          b.w, "sr_ds", "sr_nds", "sr_gsum", "sr_loss"],
                         U(D // 4, base, G, R,
                           1 if b.per_triplet else 0,
                           fbits(float(b.weight))), (take + 3) // 4)
            cp.end()
            dev.submit(enc)
            base += take

    def bpr_forward(self, read=True):
        """Scores and ``ds`` for the current embeddings.

        The per-group losses are summed on the device and added to a running
        total. ``read=False`` leaves the value on the device, which is what a
        training loop wants: upstream reads its loss once per epoch, and a read
        per step is a queue round trip that stalls the next step's uploads.
        """
        self._score()
        groups, stride = _grid(self.b.groups)
        with self.batched():
            self._run("sr_psum", ["sr_loss", "sr_part"],
                      U(self.b.groups, 0, stride), groups)
            self._run("sr_fsum", ["sr_part", "sr_sum"], U(groups, 0, 0), 1)
            self._add("sr_sum", "sr_sumacc", 1)
        return self.read_loss() if read else None

    def read_loss(self, reset=True):
        """The loss accumulated since the last read, and clear the accumulator."""
        value = float(self.dev.read("sr_sumacc", (1,))[0])
        if reset:
            self._zero("sr_sumacc", 1)
        return value

    def embeddings(self):
        """The current tables as ``(spots, peaks)`` arrays."""
        flat = self.dev.read("sr_emb", (self.n, self.dim))
        self.emb = flat
        return flat[:self.n_spot].copy(), flat[self.n_spot:].copy()
