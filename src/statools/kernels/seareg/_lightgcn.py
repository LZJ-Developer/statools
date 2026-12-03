"""``LightGCN``: the two-layer block model assembled from its three mixins."""

import numpy as np

from statools.kernels.core import U
from statools.kernels.seareg._dispatch import _grid
from statools.kernels.seareg._graph import _Batch
from statools.kernels.seareg._lgn_backward import _LGCNBackward
from statools.kernels.seareg._lgn_build import _LGCNBuild
from statools.kernels.seareg._lgn_forward import _LGCNForward
from statools.kernels.seareg._shaders import attach

__all__ = ["LightGCN"]


class LightGCN(_LGCNBuild, _LGCNForward, _LGCNBackward):
    """Two layers over one fixed block adjacency, sampled grouped BPR, Adam.

    ``set_bpr`` takes the sampler's group-major arrays (``usr``/``pos`` per
    group; ``neg``/``w`` per triplet) and builds the four destination-sorted
    edge lists once. Upstream refreshes negatives every ``negative_refresh``
    epochs, so the sort cost belongs there, not on every step.

    ``set_spatial`` and ``set_dna`` add the two optional terms of upstream's
    ``propagate``; ``set_kmer`` is the motif table they read and write, which
    also carries its own degree-weighted L2 and Adam state.
    """

    def __init__(self, dev, n_spot, n_peak, dim=64, seed=0, n_kmer=0,
                 batch_budget_mb=4096):
        self.dev, self.n_spot, self.n_peak, self.dim = dev, n_spot, n_peak, dim
        self.n_kmer = int(n_kmer)
        self.n = n_spot + n_peak
        attach(dev)
        rng = np.random.default_rng(seed)
        bound = np.sqrt(6.0 / (self.n + dim))       # nn.init.xavier_uniform_
        self.emb = rng.uniform(-bound, bound, (self.n, dim)).astype(np.float32)
        bufs = {
            "sr_emb": dev.up(self.emb), "sr_grad": dev.buf((self.n, dim)),
            "sr_m": dev.buf((self.n, dim)), "sr_v": dev.buf((self.n, dim)),
            "sr_x1": dev.buf((self.n, dim)), "sr_x2": dev.buf((self.n, dim)),
            "sr_uout": dev.buf((n_spot, dim)), "sr_pout": dev.buf((n_peak, dim)),
            "sr_demb": dev.buf((self.n, dim)), "sr_t": dev.buf((self.n, dim)),
            "sr_g0": dev.buf((self.n, dim)),
            "sr_sc": dev.buf((1,)),
            "sr_sum": dev.buf((1,)),
            "sr_sumacc": dev.buf((1,)),
            "sr_lim": dev.buf((1,)),
            "sr_part": dev.buf((2 * 65535,)),
        }
        if self.n_kmer:
            kb = np.sqrt(6.0 / (self.n_kmer + dim))
            self.kmer = rng.uniform(-kb, kb, (self.n_kmer, dim)).astype(np.float32)
            bufs.update({
                "sr_kmer": dev.up(self.kmer), "sr_kgrad": dev.buf((self.n_kmer, dim)),
                "sr_km": dev.buf((self.n_kmer, dim)), "sr_kv": dev.buf((self.n_kmer, dim)),
                "sr_pk0": dev.buf((n_peak + self.n_kmer, dim)),
                "sr_pk1": dev.buf((n_peak + self.n_kmer, dim)),
                "sr_d1out": dev.buf((n_peak + self.n_kmer, dim)),
                "sr_rn": dev.buf((self.n_kmer,)),
                # upstream's k1 = (D [p0; k0])_motif and kout = k1 + k2: the
                # two propagation outputs the peak block produces for the
                # motif table. kout is what the motif-activity readout exports.
                "sr_k1": dev.buf((self.n_kmer, dim)),
                "sr_kout": dev.buf((self.n_kmer, dim)),
            })
        dev.register(bufs)
        self.t = 0
        self._r = None
        self._sizes = {}
        self._has_ego = False
        self._ego_decay = None
        self.spatial = None
        self.dna = None
        self.gated = False
        # resident batches, least recently used first; ``budget`` in bytes
        self.budget = int(batch_budget_mb) * 2 ** 20
        self._batches, self._order, self._bytes, self._next_id = {}, [], 0, 1
        self._scratch = _Batch(self, 0)
        self.b = self._scratch

    groups = property(lambda self: self.b.groups)
    triplets = property(lambda self: self.b.triplets)
    R = property(lambda self: self.b.R)

    def bpr_grads(self):
        """The four gradient matmuls; leaves them in ``*_out`` buffers.

        ``dpneg_out`` accumulates dp- and then dp+ (added in ``backward``), and
        ``duneg_out`` accumulates du- and du+ the same way. The per-edge
        weights are permuted into the sorted order the same way the source rows
        already are.
        """
        b = self.b
        for tag, (csr, wname, rows, n_w) in b.passes.items():
            groups, stride = _grid(n_w)
            self._run("sr_perm", [wname, csr.order, b.att(tag)],
                      U(n_w, 0, stride), groups)
            src = "sr_uout" if tag.startswith("dp") else "sr_pout"
            self._spmm(b.att(tag), csr, src, b.out(tag), rows)

    def backward(self, accumulate=False):
        """The gradient through the two propagated layers and the two side terms.

        ``accumulate`` leaves ``sr_grad`` in place and adds this batch's share,
        which is what a group of slices sharing one optimizer step needs.

        With every graph symmetric each matmul is its own transpose, so the
        reverse chain is the same matmuls: ``dE = A dX + [S dX_u ; 0]`` with
        ``dX = G + A G + [S G_u ; D [G_p ; 0]]``, and the motif table collects
        ``D [dX_p ; dk1]``. ``r_dna`` weights the peak half of both ``D``
        applications and neither motif half: the first application's motif
        rows are ``dk1 = r_dna * (D^T [G_p ; 0])_motif``, the second's are the
        table's own gradient.
        """
        d, ns, npx, nm = self.dim, self.n_spot, self.n_peak, self.n_kmer
        # G, the BPR gradient of the *propagated* embeddings, kept for the two
        # side terms before the accumulation below overwrites the buffer
        b = self.b
        self._copy(b.out("dupos"), "sr_demb", ns * d)
        self._copy(b.out("dppos"), "sr_demb", npx * d, dst_off=ns * d)
        self._add(b.out("duneg"), "sr_demb", ns * d)
        self._add(b.out("dpneg"), "sr_demb", npx * d, dst_off=ns * d)
        self._copy("sr_demb", "sr_g0", self.n * d)
        if self.gated:
            self._gated_backward(accumulate)
            return
        if self.spatial is not None:
            self._spmm("sr_s_att", self.spatial, "sr_g0", "sr_sout", ns)
        if self.dna is not None:
            self._zero("sr_pk1", (npx + nm) * d)
            self._copy("sr_g0", "sr_pk1", npx * d, src_off=ns * d)
            self._spmm("sr_d_att", self.dna, "sr_pk1", "sr_d1out", npx + nm)
            # r_dna rides on both halves here: the peak rows enter dX_p, the
            # motif rows are dk1, which upstream weights the same way
            self._rowscale("sr_rdv", "sr_d1out", "sr_pk0", (npx + nm) * d)
            self._copy("sr_pk0", "sr_k1", nm * d, src_off=npx * d)
        # dX = G + A G
        self._spmm(self.graph.att, self.graph.csr, "sr_demb", "sr_t", self.n)
        self._add("sr_t", "sr_demb", self.n * d)
        if self.spatial is not None:
            self._add("sr_sout", "sr_demb", ns * d, dst_off=0)
        if self.dna is not None:
            self._add("sr_pk0", "sr_demb", npx * d, dst_off=ns * d)
        # dE = A dX
        self._spmm(self.graph.att, self.graph.csr, "sr_demb", "sr_grad", self.n,
                   add=accumulate)
        if self.spatial is not None:
            self._spmm("sr_s_att", self.spatial, "sr_demb", "sr_sout", ns)
            self._add("sr_sout", "sr_grad", ns * d, dst_off=0)
        if self.dna is not None:
            # [r_dna * dX_p ; dk1] is what the first-layer motif matmul read:
            # r_dna scales the peak *input* rows only, so the motif half of
            # D [..] is the table's own gradient, unweighted
            self._copy("sr_demb", "sr_pk1", npx * d, src_off=ns * d)
            self._rowscale("sr_rdp", "sr_pk1", "sr_pk0", npx * d)
            self._copy("sr_pk0", "sr_pk1", npx * d)
            self._copy("sr_k1", "sr_pk1", nm * d, dst_off=npx * d)
            self._spmm("sr_d_att", self.dna, "sr_pk1", "sr_d1out", npx + nm)
            self._add("sr_d1out", "sr_grad", npx * d, dst_off=ns * d)
            # with several batches per step the motif table's gradient is a sum
            # too, so the caller zeroes ``sr_kgrad`` alongside ``sr_grad``
            if accumulate:
                self._add("sr_d1out", "sr_kgrad", nm * d, src_off=npx * d)
            else:
                self._copy("sr_d1out", "sr_kgrad", nm * d, src_off=npx * d)
