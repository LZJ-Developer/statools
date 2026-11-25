"""The two things STA used dgl for, carried here instead.

`STA` imported dgl for a graph to hold one slice's spatial adjacency and for
`dgl.nn.pytorch.GATConv`. Both are small, and dgl is not: the wheel is 823 MB,
it ships cu124 binaries while the tool lock pins torch 2.8.0+cu128, and it has
to be rebuilt for every torch release. The card never used dgl's sampler --
`generate_dataloader` only entered that branch when `batch_size` was smaller
than the slice, and the runner always passes `batch_size=n_obs`.

`GATConv` is a port of dgl's `gatconv.py`, same operations in the same order:
one `Linear` to `heads*out`, `attn_l`/`attn_r` dotted with the projection,
LeakyReLU on the sum, a softmax over each destination's in-edges per head, a
weighted `index_add_`, then bias. The parameter names and the order they are
initialised in are kept identical, so a fixed seed builds the same weights and
`decoder.conv1.fc.weight` -- read by `trainer.py` for `gene_embedding` -- still
exists.
"""
import torch as th
from torch import nn


class Graph:
    """What STA needs from a graph: two endpoint tensors and node data."""

    def __init__(self, src, dst, num_nodes, ndata=None):
        self.src = src
        self.dst = dst
        self.num_nodes = int(num_nodes)
        self.ndata = dict(ndata or {})

    def edges(self):
        return self.src, self.dst

    def to(self, device):
        return Graph(
            self.src.to(device),
            self.dst.to(device),
            self.num_nodes,
            {k: v.to(device) for k, v in self.ndata.items()},
        )


def _segment_softmax(e, dst, num_nodes):
    """Softmax over each destination node's in-edges, per head.

    Written so a node with no in-edges cannot produce NaN: both the max and the
    denominator are only read at positions that an edge points to.
    """
    rows, heads = num_nodes, e.size(-1)
    # A max is order-independent, so atomics cannot change its value; torch has
    # simply no certified kernel for it. Let only this reduction past the
    # determinism guard, so the row-wise sum below keeps it.
    was = th.are_deterministic_algorithms_enabled()
    th.use_deterministic_algorithms(False)
    try:
        mx = th.full((rows, heads), th.finfo(e.dtype).min, dtype=e.dtype, device=e.device)
        mx.index_reduce_(0, dst, e, "amax", include_self=True)
    finally:
        th.use_deterministic_algorithms(was)
    ex = th.exp(e - mx[dst])
    denom = th.zeros(rows, heads, dtype=e.dtype, device=e.device)
    denom.index_add_(0, dst, ex)
    return ex / denom[dst]


class GATConv(nn.Module):
    """Single-relation graph attention, matching `dgl.nn.pytorch.GATConv`."""

    def __init__(self, in_feats, out_feats, num_heads=1, bias=True,
                 activation=None, negative_slope=0.2, feat_drop=0.0, attn_drop=0.0):
        super().__init__()
        self._num_heads = num_heads
        self._out_feats = out_feats
        self.fc = nn.Linear(in_feats, out_feats * num_heads, bias=False)
        self.attn_l = nn.Parameter(th.empty(1, num_heads, out_feats))
        self.attn_r = nn.Parameter(th.empty(1, num_heads, out_feats))
        self.feat_drop = nn.Dropout(feat_drop)
        self.attn_drop = nn.Dropout(attn_drop)
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        if bias:
            self.bias = nn.Parameter(th.empty(num_heads * out_feats))
        else:
            self.register_buffer("bias", None)
        self.reset_parameters()
        self.activation = activation

    def reset_parameters(self):
        gain = nn.init.calculate_gain("relu")
        nn.init.xavier_normal_(self.fc.weight, gain=gain)
        nn.init.xavier_normal_(self.attn_l, gain=gain)
        nn.init.xavier_normal_(self.attn_r, gain=gain)
        if self.bias is not None:
            nn.init.constant_(self.bias, 0)

    def forward(self, graph, feat):
        h = self.feat_drop(feat)
        feat_src = self.fc(h).view(-1, self._num_heads, self._out_feats)
        el = (feat_src * self.attn_l).sum(dim=-1).unsqueeze(-1)
        er = (feat_src * self.attn_r).sum(dim=-1).unsqueeze(-1)
        src, dst = graph.edges()
        e = self.leaky_relu(el[src] + er[dst]).squeeze(-1)
        a = self.attn_drop(_segment_softmax(e, dst, graph.num_nodes)).unsqueeze(-1)
        out = th.zeros(
            graph.num_nodes, self._num_heads, self._out_feats,
            dtype=feat_src.dtype, device=feat_src.device,
        )
        out.index_add_(0, dst, feat_src[src] * a)
        if self.bias is not None:
            out = out + self.bias.view(1, self._num_heads, self._out_feats)
        if self.activation is not None:
            out = self.activation(out)
        return out
