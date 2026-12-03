"""A normalised block adjacency and the resident sampler batches."""

import numpy as np

from statools.kernels.seareg._dispatch import _CSR

__all__ = ["_Batch", "_Graph", "_Sorted", "_batch_bytes"]


class _Graph:
    """A normalised block adjacency: its CSR and its per-edge values."""

    def __init__(self, dev, src, dst, att, rows, tag):
        self.csr = _CSR(dev, src, dst, rows, tag)
        self.att = f"{tag}_att"
        dev.register({self.att: dev.up(
            np.asarray(att, np.float32)[self.csr.order])})


class _Sorted:
    """The buffer names of one device-sorted edge list."""

    def __init__(self, src, sd, ed, order):
        self.src, self.sd, self.ed, self.order = src, sd, ed, order


def _batch_bytes(groups, triplets):
    """What one resident batch costs: its three inputs and its four orders.

    ``usr``/``pos`` (groups) and ``neg`` (triplets) at 4 bytes; every order
    keeps its sorted index and its permutation (4 bytes each), over ``triplets``
    for the two negative lists and over ``groups`` for the two positive ones.
    The per-step scratch -- ``ds``/``nds``, the sorted weights, the four
    ``*_out`` gradients -- is shared by the kernel, not owned per batch: only
    one batch is active at a time, and it was half of the per-shard cost.
    """
    return 4 * (2 * groups + triplets) + 8 * 2 * (groups + triplets)


class _Batch:
    """One sampler batch: its arrays, its four orders, and their buffer names.

    Every buffer carries the batch's own number, so bind groups built for one
    shard are never read by another's pass. The scratch batch (number 0) is
    overwritten in place and is the only one ``_ensure``'s high-water rule
    applies to.
    """

    def __init__(self, light, bid):
        self.bid = int(bid)
        self.groups = self.triplets = self.R = 0
        self.weight, self.per_triplet = np.float32(0.0), False
        self.passes = {}
        for name in ("usr", "pos", "neg", "w", "cu_cnt", "cp1_cnt", "cp2_cnt"):
            setattr(self, name, self.prefix(name))

    def prefix(self, name):
        return f"sb{self.bid}_{name}"

    def att(self, tag):
        return f"sr_{tag}_att"          # per-step scratch: one batch is active

    def out(self, tag):
        return f"sr_{tag}_out"

    def bytes(self):
        return _batch_bytes(self.groups, self.triplets)

    def names(self):
        """Every buffer this batch owns, so eviction can free it."""
        base = [getattr(self, n) for n in
                ("usr", "pos", "neg", "w", "cu_cnt", "cp1_cnt", "cp2_cnt")]
        for tag in self.passes:
            base += [self.prefix(f"{tag}_{k}") for k in ("srt", "ord", "sd", "ed")]
        return base
