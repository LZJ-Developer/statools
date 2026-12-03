"""``LightGCN``'s build side: recording, device passes and batch ordering."""

import numpy as np

from statools.kernels.core import U
from statools.kernels.seareg._dispatch import (
    _ensure,
    _grid,
    _Rec,
    _replace,
    _rows_grid,
)
from statools.kernels.seareg._graph import _Sorted

__all__ = ["_LGCNBuild"]


class _LGCNBuild:
    def _restart(self):
        """Close the open recorder and start another: a pass that needs two
        uniforms on one buffer cannot share a command buffer with itself."""
        r, self._r = self._r, None
        if r is not None:
            r.end()
        self._r = _Rec(self.dev)

    def _run(self, name, bufs, uni, groups):
        if self._r is not None:
            self._r.op(name, bufs, uni, groups)
            return
        enc = self.dev.create_command_encoder()
        cp = self.dev.pass_(enc)
        self.dev.dispatch(cp, name, bufs, uni, groups)
        cp.end()
        self.dev.submit(enc)

    def _spmm(self, att, csr, xp, out, rows, dim=None, add=False):
        """One workgroup per destination row, two grid dimensions past 65,535."""
        self._run("sr_spmm", [att, xp, csr.src, csr.sd, csr.ed, out],
                  U(dim or self.dim, 0, rows, 1 if add else 0), _rows_grid(rows))

    def _copy(self, src, dst, length, dst_off=0, src_off=0):
        groups, stride = _grid(length)
        self._run("sr_copy", [src, dst], U(length, dst_off, stride, src_off), groups)

    def _add(self, src, dst, length, dst_off=0, src_off=0):
        groups, stride = _grid(length)
        self._run("sr_add", [src, dst], U(length, dst_off, stride, src_off), groups)

    def _rowscale(self, sc, src, dst, length, dim=None):
        """``dst[i] = sc[i // dim] * src[i]`` over ``length`` elements."""
        groups, stride = _grid(length)
        self._run("sr_rowmul", [sc, src, dst],
                  U(dim or self.dim, length, stride), groups)

    def _rowlin(self, wa, wb, a, b, dst, length, dim=None):
        """``dst[i] = wa[row]*a[i] + wb[row]*b[i]``."""
        groups, stride = _grid(length)
        self._run("sr_rowlin", [wa, wb, a, b, dst],
                  U(dim or self.dim, length, stride), groups)

    def _zero(self, name, length, off=0):
        groups, stride = _grid(length)
        self._run("sr_zero", [name], U(length, off, stride), groups)

    def _release(self, b):
        """Free an evicted batch: its names, its size records, its bind groups.

        Dropping the ``_Batch`` alone frees nothing -- ``dev.names`` holds the
        buffers and ``dev._slot`` holds a bind group per dispatch built from
        them, and a bind group keeps its buffers alive. Eviction that leaks is
        worse than no cache: it runs the card out of memory instead of the pool.
        """
        gone = set()
        for name in b.names():
            buf = self.dev.names.pop(name, None)
            self._sizes.pop(name, None)
            if buf is not None:
                gone.add(id(buf))
        if gone:
            for key in [k for k in self.dev._slot if gone.intersection(k[1])]:
                self.dev._slot.pop(key)

    def _fill(self, b, usr, pos, neg, w, weight):
        """Upload one batch's arrays and (re)order its four edge lists."""
        dev, sizes = self.dev, self._sizes
        usr = np.asarray(usr, np.uint32)
        pos = np.asarray(pos, np.uint32)
        neg = np.asarray(neg, np.uint32)
        b.groups, b.triplets = int(usr.size), int(neg.size)
        b.R = b.triplets // b.groups
        if b.triplets != b.groups * b.R:
            raise ValueError("triplets must be whole groups of pn_r")
        if weight is None and w is None:
            raise ValueError("set_bpr needs either a uniform weight or a per-triplet array")
        _replace(dev, sizes, b.usr, usr)
        _replace(dev, sizes, b.pos, pos)
        _replace(dev, sizes, b.neg, neg)
        _replace(dev, sizes, b.w, np.zeros(1, np.float32) if w is None
                 else np.asarray(w, np.float32))
        for name, n in (("sr_ds", b.triplets), ("sr_nds", b.triplets),
                        ("sr_gsum", b.groups), ("sr_loss", b.groups)):
            _ensure(dev, sizes, name, n)
        # per batch, not per kernel: shards differ in triplet count, so the
        # objective's 1/T differs too, and a cache hit must not inherit another
        # shard's weight (that was a 1.3e-3 loss offset on every cached epoch)
        b.weight = np.float32(0.0 if weight is None else weight)
        b.per_triplet = w is not None
        self.b = b
        # buffer names, not arrays: the three batch arrays are uploaded once
        spec = {
            # tag:  (dst name, dst stride, src name, src stride, edges, rows, weights)
            "dpneg": (b.neg, 1, b.usr, b.R, b.triplets, self.n_peak, "sr_nds"),
            "dppos": (b.pos, 1, b.usr, 1, b.groups, self.n_peak, "sr_gsum"),
            "dupos": (b.usr, 1, b.pos, 1, b.groups, self.n_spot, "sr_gsum"),
            "duneg": (b.usr, b.R, b.neg, 1, b.triplets, self.n_spot, "sr_nds"),
        }
        # the ego L2 reads one weight per node, which is a count of the edges
        # that node appears in; counting them here keeps the three host
        # bincounts (29 ms a shard at tutorial scale) off the refresh path
        for name, n in ((b.cu_cnt, self.n_spot), (b.cp1_cnt, self.n_peak),
                        (b.cp2_cnt, self.n_peak)):
            _ensure(dev, sizes, name, n, np.uint32)
        gs, stride = _grid(b.groups)
        with self.batched():
            for name, n in ((b.cu_cnt, self.n_spot), (b.cp1_cnt, self.n_peak),
                            (b.cp2_cnt, self.n_peak)):
                self._zero(name, n)
            self._run("sr_cnt", [b.cu_cnt, b.usr], U(b.groups, 1, stride), gs)
            self._run("sr_cnt", [b.cp1_cnt, b.pos], U(b.groups, 1, stride), gs)
            ts, tstride = _grid(b.triplets)
            self._run("sr_cnt", [b.cp2_cnt, b.neg], U(b.triplets, 1, tstride), ts)
        b.passes = {}
        for tag, (dst, ds_, src, ss, n_e, rows, wname) in spec.items():
            sorted_ = self._device_sorted(dst, ds_, src, ss, n_e, rows,
                                          b.prefix(tag))
            _ensure(dev, sizes, b.att(tag), n_e)
            _ensure(dev, sizes, b.out(tag), rows * self.dim)
            b.passes[tag] = (sorted_, wname, rows, n_e)
        return b

    def _device_sorted(self, dst, dst_stride, src, src_stride, n_edges, rows, prefix):
        """Counting-sort one edge list into destination order, all on the device.

        Count, prefix sum, chunk offsets and the scatter go into one command
        buffer: the host-side sort this replaces was 102 ms at the T1 batch size
        and 190 ms at P22's, and reading the counts back for a host prefix sum
        was a queue round trip per list.
        """
        dev = self.dev
        sizes = self._sizes
        # the order and its row ranges belong to the batch; the counters that
        # build it are one sort's scratch and are shared by every batch
        names = {k: f"{prefix}_{k}" for k in ("srt", "ord", "sd", "ed")}
        names.update({k: f"sr_ord_{k}" for k in ("cnt", "cur", "ct", "co")})
        chunks = (rows + 1023) // 1024
        for key, n in (("cnt", rows), ("cur", rows), ("srt", n_edges),
                       ("ord", n_edges), ("sd", rows), ("ed", rows),
                       ("ct", chunks), ("co", chunks)):
            _ensure(dev, sizes, names[key], n, np.uint32)
        groups, stride = _grid(n_edges)
        chunks = (rows + 1023) // 1024
        with self.batched():
            self._zero(names["cnt"], rows)
            self._run("sr_cnt", [names["cnt"], dst],
                      U(n_edges, dst_stride, stride), groups)
            self._run("sr_scan1", [names["cnt"], names["sd"], names["ct"]],
                      U(rows, 0, 0), chunks)
            self._run("sr_scan2", [names["ct"], names["co"]], U(chunks, 0, 0), 1)
            self._run("sr_scan3", [names["sd"], names["cnt"], names["co"], names["ed"]],
                      U(rows, 0, stride), _grid(rows)[0])
            self._copy(names["sd"], names["cur"], rows)
            self._run("sr_sort",
                      [names["cur"], dst, src, names["srt"], names["ord"]],
                      U(n_edges, 0, stride, src_stride, dst_stride), groups)
        return _Sorted(names["srt"], names["sd"], names["ed"], names["ord"])
