"""``LightGCN``'s backward side: gradients, regularization and the step."""

import numpy as np

from statools.kernels.core import U, fbits
from statools.kernels.seareg._dispatch import _ensure, _grid, _replace, _rows_grid

__all__ = ["_LGCNBackward"]


class _LGCNBackward:
    def _gated_backward(self, accumulate=False):
        """The reverse chain when the depth gate rewrote ``u1``.

        The gate is a row-wise affine map of ``u1`` through a normalised
        neighbourhood mean, so the reverse chain splits: the gradient leaving
        ``u1`` is ``(1-c) Y + w * S'((c/den) * Y)``, while the term the radius
        adds straight into the embeddings still needs the pre-correction ``Y``.
        ``Y`` is ``d u1s``: the output's share, the radius term from the second
        layer, and the first-layer message's spot rows.
        """
        d, ns, npx, nm = self.dim, self.n_spot, self.n_peak, self.n_kmer
        self._spmm(self.graph.att, self.graph.csr, "sr_g0", "sr_t", self.n)
        self._copy("sr_g0", "sr_gy", ns * d)
        self._add("sr_t", "sr_gy", ns * d)
        self._spmm("sr_s_att", self.spatial, "sr_g0", "sr_gx", ns)
        self._add("sr_gx", "sr_gy", ns * d)          # Y
        self._spmm("sr_s_att", self.spatial, "sr_gy", "sr_gx", ns)   # r S' Y
        # c/den is a receiver-row weight and rides inside the transposed mean;
        # w is a source-row weight and multiplies the result
        self._rowscale("sr_gcc", "sr_gy", "sr_gz", ns * d)
        self._spmm("sr_s_att1", self.spatial, "sr_gz", "sr_sout", ns)
        self._copy("sr_g0", "sr_demb", npx * d, dst_off=ns * d, src_off=ns * d)
        self._add("sr_t", "sr_demb", npx * d, dst_off=ns * d, src_off=ns * d)
        if self.dna is not None:
            self._zero("sr_pk1", (npx + nm) * d)
            self._copy("sr_g0", "sr_pk1", npx * d, src_off=ns * d)
            self._spmm("sr_d_att", self.dna, "sr_pk1", "sr_d1out", npx + nm)
            self._rowscale("sr_rdv", "sr_d1out", "sr_pk0", (npx + nm) * d)
            self._copy("sr_pk0", "sr_k1", nm * d, src_off=npx * d)
            self._add("sr_pk0", "sr_demb", npx * d, dst_off=ns * d)
        self._rowlin("sr_gomc", "sr_gw", "sr_gy", "sr_sout", "sr_demb", ns * d)
        self._spmm(self.graph.att, self.graph.csr, "sr_demb", "sr_grad", self.n,
                   add=accumulate)
        self._add("sr_gx", "sr_grad", ns * d)
        if self.dna is not None:
            self._copy("sr_demb", "sr_pk1", npx * d, src_off=ns * d)
            self._rowscale("sr_rdp", "sr_pk1", "sr_pk0", npx * d)
            self._copy("sr_pk0", "sr_pk1", npx * d)
            self._copy("sr_k1", "sr_pk1", nm * d, dst_off=npx * d)
            self._spmm("sr_d_att", self.dna, "sr_pk1", "sr_d1out", npx + nm)
            self._add("sr_d1out", "sr_grad", npx * d, dst_off=ns * d)
            if accumulate:
                self._add("sr_d1out", "sr_kgrad", nm * d, src_off=npx * d)
            else:
                self._copy("sr_d1out", "sr_kgrad", nm * d, src_off=npx * d)

    def set_ego_decay(self, decay):
        """Take the ego weights from the active batch's edge counts instead.

        Upstream's coefficient is ``decay/T`` times an edge count per node, over
        the triplet-length arrays: ``pn_r`` repeats of the group arrays for the
        spot side, the group positives plus the negatives for the peak side.
        Counting those on the device is what keeps the three host ``bincount``
        calls -- 29 ms a shard at tutorial scale, on every refresh -- off the
        path. Call after ``batch``/``set_bpr``; ``set_ego`` overrides it.
        """
        self._ego_decay = float(decay)
        self._has_ego = True

    def _ego_coefficients(self):
        """``sr_cu``/``sr_cp`` from the batch's counts, in one pass each."""
        b, scale = self.b, self._ego_decay / float(self.b.triplets)
        for dst, c1, c2, rows, m1, m2 in (
                ("sr_cu", b.cu_cnt, b.cu_cnt, self.n_spot, scale * b.R, 0.0),
                ("sr_cp", b.cp1_cnt, b.cp2_cnt, self.n_peak, scale * b.R, scale)):
            _ensure(self.dev, self._sizes, dst, rows)
            groups, stride = _grid(rows)
            self._run("sr_coefc", [c1, c2, dst],
                      U(rows, stride, fbits(m1), fbits(m2)), groups)

    def set_ego(self, coef_spot, coef_peak):
        """The weights the ego L2 gives each node (``prepare_ego_l2_coefficients``).

        Written into resident buffers: a fresh pair per step would miss the
        cached bind group every time, and ``_ego`` is part of the step.
        """
        for name, arr in (("sr_cu", coef_spot), ("sr_cp", coef_peak)):
            arr = np.asarray(arr, np.float32)
            _replace(self.dev, self._sizes, name, arr)
        self._ego_decay = None
        self._has_ego = True

    def set_kmer_reg(self, coef):
        """Per-motif L2 weights: ``dna_decay * w / n_motif``."""
        if not self.n_kmer:
            raise ValueError("motif regularization needs the motif table")
        self.dev.register({"sr_ck": self.dev.up(np.asarray(coef, np.float32))})
        self._has_kreg = True

    def _ego(self):
        """grad += coef * table, on the *initial* embeddings as upstream does."""
        d = self.dim
        if self._ego_decay is not None:
            self._ego_coefficients()
        for coef, base, rows in (("sr_cu", 0, self.n_spot),
                                 ("sr_cp", self.n_spot, self.n_peak)):
            self._run("sr_ego", [coef, "sr_emb", "sr_grad"],
                      U(d, base, self.n, 0), _rows_grid(rows))
        if self.n_kmer and getattr(self, "_has_kreg", False):
            rows = self.n_kmer
            self._run("sr_ego", ["sr_ck", "sr_kmer", "sr_kgrad"],
                      U(d, 0, rows, 0), _rows_grid(rows))

    def clip_grads(self, clip):
        """``clip_grad_norm_(params, clip)`` over both tables, on the device."""
        if clip <= 0:
            return
        parts = 0
        for name in ("sr_grad", "sr_kgrad"):
            if name == "sr_kgrad" and not self.n_kmer:
                continue
            length = (self.n if name == "sr_grad" else self.n_kmer) * self.dim
            groups, stride = _grid(length)
            self._run("sr_sq", [name, "sr_part"], U(length, parts, stride), groups)
            parts += groups
        self._run("sr_clip", ["sr_part", "sr_sc"], U(parts, 0, fbits(clip)), 1)
        for name in ("sr_grad", "sr_kgrad"):
            if name == "sr_kgrad" and not self.n_kmer:
                continue
            length = (self.n if name == "sr_grad" else self.n_kmer) * self.dim
            groups, stride = _grid(length)
            self._run("sr_scale", ["sr_sc", name], U(length, 0, stride), groups)

    def adam(self, lr=1e-3, weight_decay=0.0):
        self.t += 1
        b1 = 1.0 - 0.9 ** self.t
        b2 = 1.0 - 0.999 ** self.t
        tables = [("sr_emb", "sr_m", "sr_v", "sr_grad", self.n)]
        if self.n_kmer:
            tables.append(("sr_kmer", "sr_km", "sr_kv", "sr_kgrad", self.n_kmer))
        for w, m, v, g, rows in tables:
            length = rows * self.dim
            groups, stride = _grid(length)
            self._run("sr_adam", [w, m, v, g],
                      U(length, fbits(lr), fbits(weight_decay),
                        fbits(b1), fbits(b2), stride), groups)

    def cap_kmer(self, factor, floor=6.0):
        """``model.clip_motif_rows``: cap every motif row at max(mean*factor, floor).

        Row norms, their mean and the rescale are three passes on the device:
        the table is small but reading it back cost a sync on every step.
        """
        if not self.n_kmer or factor <= 0:
            return
        rows, groups_per_row = self.n_kmer, 1
        self._run("sr_rnorm", ["sr_kmer", "sr_rn"],
                  U(self.dim, 0, rows), _rows_grid(rows))
        self._run("sr_caplim", ["sr_rn", "sr_lim"],
                  U(rows, 0, fbits(factor), fbits(floor)), groups_per_row)
        length = rows * self.dim
        groups, stride = _grid(length)
        self._run("sr_kcap", ["sr_rn", "sr_lim", "sr_kmer"],
                  U(length, self.dim, stride), groups)

    def step(self, lr=1e-3, weight_decay=0.0, ego=True, clip=0.5, kmer_cap=2.0):
        """One optimizer step; returns the BPR loss at the pre-step embeddings.

        Two command buffers: the scorer needs its result before the gradients
        and submits on its own, everything else records into one.
        """
        with self.batched():
            self.propagate()
        self.bpr_forward(read=False)
        with self.batched():
            self.bpr_grads()
            self.backward()
            if ego and self._has_ego:
                self._ego()
            self.clip_grads(clip)
            self.adam(lr, weight_decay)
            self.cap_kmer(kmer_cap)
