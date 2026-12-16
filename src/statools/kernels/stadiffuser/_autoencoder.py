"""``vae.SpaAE``: the graph autoencoder, its step and ``get_recon``."""

import numpy as np

from statools.kernels.core import Graph
from statools.kernels.stadiffuser import _opt
from statools.kernels.stadiffuser._ae_backward import _AEBackward
from statools.kernels.stadiffuser._ae_build import _AEBuild
from statools.kernels.stadiffuser._ae_forward import _AEForward
from statools.kernels.stadiffuser._shaders import attach

# ---------------------------------------------------------- the autoencoder
# vae.SpaAE (vae.py:12-74), the graph autoencoder between the counts and the
# latent `sim_embed` is denoised on, plus the two pipeline functions that drive
# it: `train_autoencoder` (pipeline.py:198-272, one batch is 258-263) and
# `get_recon` (pipeline.py:105-196, the eval forward is 161-165).
#
# The network, in the product configuration
# (service/tools/runners/stadiffuser.py:225-230) --
#
#     SpaAE(input_dim=n_vars, block_list=["AttnBlock"],
#           gat_dim=[512, 32], block_out_dims=[32, 32])
#
# is one chain, and every arrow is a place a port can go wrong quietly:
#
#     x                      (n, n_vars)
#     GATConv(n_vars, 512)   graph attention, dropout 0.1 on the edge weights
#     GATConv(512, 32)       graph attention
#     hidden_state           (n, 32)   <- what `get_recon` writes to obsm
#     EncoderAttnBlock(32)   linear, dense self-attention, LN, FF, LN
#     DecoderAttnBlock(32)   dense self-attention, LN, FF, LN, linear
#     GATConv(32, 512)       graph attention
#     GATConv(512, n_vars)   graph attention, dropout 0.1
#     recon                  (n, n_vars)
#
# Three details upstream that a reading of the source alone would not settle:
#
# * **`modules.py`'s `SelfAttention` is over the spots, not over the feature
#   axis.** `x` is (n, 32), so `query @ key.transpose(-2, -1)` is (n, n) and the
#   softmax is one row per spot over every other spot -- a dense graph with no
#   edge list. The port is a GEMM pair with a row softmax (core's `smaxb`/
#   `smaxbb`), and it costs n^2 whatever the spatial graph looks like. That
#   softmax is one workgroup per spot, so one call is bounded by WebGPU's
#   65,535-workgroup dispatch: past that many spots the non-batch `get_recon`
#   path has to chunk, which is what upstream's `batch_mode` does anyway.
# * **the GAT layers are `stagate`'s attention with a leaky ReLU.**
#   `GATConv(heads=1, concat=False, add_self_loops=False, bias=False)` is
#   `softmax_dst(leaky_relu(0.2)(a_src . Wx_src + a_dst . Wx_dst))` and then a
#   sum of `alpha * Wx_src`; no self-loops, no bias, and the mean over one head
#   is the identity. That is core's `score`/`mx`/`exp`/`gsum`/`att`/`msg`
#   forward with the activation switch at 1 (`stagate_epoch.Epoch` already
#   carries the leaky variant for stamarker), and its `datt`/`dxs`/`dden`/
#   `dukv` backward. Reused rather than rewritten.
# * **dropout is on the edge weights and is live in `train_autoencoder`.**
#   `train_autoencoder` calls `model.train()`, so the p=0.1 layers are
#   stochastic. Like the denoiser's noise draw, the mask is a host draw handed
#   in: `set_masks` takes one 0/1 array per dropout layer and writes the
#   inverted mask, and an all-ones mask is what `get_recon`'s `eval()` means.
#
# The MSE is `F.mse_loss(recon, x)` over every spot and gene; the backward is
# the chain above; `clip_grad_norm_(model.parameters(), 5)` and
# `AdamW(lr=1e-4, weight_decay=1e-6)` are the same `sd_final`/`sd_adamw8`/
# `sd_sq18` kernels and `_opt` table `Train` uses, so the two halves cannot
# disagree about the optimiser.
#
# Not ported, and why
# -------------------
# * `SpaVAE` (vae.py:76-113) -- the product path constructs `SpaAE`; `SpaVAE`'s
#   forward does not run as written (`self.in_gat(...)` on a `ModuleList`).
# * `train_autoencoder_multi` (pipeline.py:309) and the triplet/MNN machinery --
#   a different objective, off in the product path.
# * the `NeighborLoader` mini-batch sampler, `prepare_dataset`'s
#   normalization and `get_recon`'s AnnData bookkeeping -- host data pipeline.
#
# Layout: every plane is (rows, channels) row-major; the graph attention keeps
# core's edge-array convention (dst-sorted edges `src`/`dst`, with `idx` from
# the src order). The dense attention is laid out transposed for the softmax
# (`smaxb` normalises down a column), which is why every score buffer appears
# twice: `sc` is (query, key), `st` its transpose.


class Autoencoder(_AEBuild, _AEForward, _AEBackward):
    """``vae.SpaAE`` forward, one ``train_autoencoder`` step, and ``get_recon``.

    ``w`` is a dict keyed by torch's ``state_dict`` names (``init_ae_weights``);
    ``src``/``dst`` are the spatial graph's directed edges, no self-loops. The
    forward keeps every activation the backward needs, so one step is forward,
    backward, reduce, apply -- the order ``pipeline.py:258-263`` writes.

    Dropout.  ``set_masks`` writes one inverted mask per dropout layer (the
    first in-GAT and the last out-GAT, as ``vae.py:29-33`` builds them); a
    ``None`` mask is all ones, which is what ``get_recon``'s ``eval()`` is. The
    mask is applied to the softmaxed edge weights, where `GATConv.edge_update`
    applies ``F.dropout``, and to their gradient on the way back, so the
    forward and the backward use one mask and the optimiser sees the gradient
    of the network it actually ran.

    ``shared`` is the dict :meth:`shared_buffers` returns: when given, the
    weight, transpose and Adam-moment buffers are bound instead of allocated,
    and ``step_no`` continues from it. A mini-batch model is per sampled
    subgraph; these buffers are not.
    """

    PLOSS = 512        # loss reduction partials

    def __init__(self, dev, n, w, src, dst, H=512, L=32, F=128, drop=0.1,
                 lr=1e-4, wd=1e-6, max_norm=5.0, shared=None):
        attach(dev)
        self.dev = dev
        self.n = int(n)
        self.H, self.L, self.F = int(H), int(L), int(F)
        self.drop = float(drop)
        self.lr, self.wd, self.max_norm = float(lr), float(wd), float(max_norm)
        # product config: gat_dim [H, L], blocks [L, L]
        self.G = int(np.shape(w["in_gat.0.lin.weight"])[1])
        self.graph = Graph(dev, src, dst, self.n)
        self.e = self.graph.e
        # the graph's own edge order (`Graph.__init__`'s stable argsort): the
        # attention kernels read the dst-sorted arrays, so a per-edge draw the
        # caller made in the edge_index order has to be permuted into it.
        self.pd = np.argsort(np.asarray(dst, np.uint32), kind="stable")
        # vae.py:29-33 -- only the first in-GAT and the last out-GAT carry the
        # dropout; the rest are constructed with p=0.
        self.gats = [("in_gat.0", self.G, self.H, self.drop),
                     ("in_gat.1", self.H, self.L, 0.0),
                     ("out_gat.0", self.L, self.H, 0.0),
                     ("out_gat.1", self.H, self.G, self.drop)]
        self.shape = {k: tuple(np.shape(v)) for k, v in w.items()}
        self.size = {k: int(np.prod(self.shape[k])) for k in self.shape}
        self.keys = sorted(self.shape)
        self.tpose = [k for k, v in w.items()
                      if np.asarray(v).ndim == 2]
        self.shared = shared          # params + Adam moments, if carried in
        self.step_no = 0 if shared is None else int(shared["step"])
        self.gat_in = [None] * 4
        self.block_in = {}

        n, e, L, F, G = self.n, self.e, self.L, self.F, self.G
        b = dict(self.graph.b)
        self.b = b
        b["x"] = dev.buf((n, G))
        b["drec"] = dev.buf((n, G))
        b["ploss"] = dev.buf(self.PLOSS)
        b["gpart"] = dev.buf(len(self.keys))
        # The optimiser table, built by the same helper ``Train`` uses.
        self._chunks = _opt.chunks(dev, b, self.keys, self.size)
        b["stat"] = dev.buf(3)
        b["lnstat"] = dev.buf((n, 2))
        cmax = max(L, F)
        b["lnp1"] = dev.buf((n, cmax))
        b["lnp2"] = dev.buf((n, cmax))
        for k in self.keys:
            # A mini-batch model is built per sampled subgraph; the weights and
            # both Adam moments do not depend on the subgraph, so a carried
            # ``shared`` dict rebinds them instead of uploading and zero-filling
            # them again (ADR 0010's resident-parameters fix, same reason).
            if shared is None:
                b["w:" + k] = dev.up(np.ascontiguousarray(w[k], np.float32))
                b["m:" + k] = dev.buf(self.size[k])
                b["v:" + k] = dev.buf(self.size[k])
            else:
                b["w:" + k] = shared["w"][k]
                b["m:" + k] = shared["m"][k]
                b["v:" + k] = shared["v"][k]
            b["g:" + k] = dev.buf(self.size[k])
        for k in self.tpose:
            if shared is None:
                v = np.asarray(w[k], np.float32)
                b["t:" + k] = dev.up(np.ascontiguousarray(v.T))
            else:
                b["t:" + k] = shared["t"][k]
        for i, (key, cin, cout) in enumerate(
                [(k, c, o) for k, c, o, _ in self.gats]):
            b[f"xp{i}"] = dev.buf((n, cout))
            b[f"out{i}"] = dev.buf((n, cout))
            b[f"dxp{i}"] = dev.buf((n, cout))
            b[f"dx{i}"] = dev.buf((n, cin))
            for nm in ("us", "ud", "mx", "den", "dus", "dud", "dden"):
                b[f"{nm}{i}"] = dev.buf(n)
            for nm in ("s", "ex", "att", "mu", "batt", "du", "datt",
                       "dattm"):
                b[f"{nm}{i}"] = dev.buf(e)
        for t in ("E", "D"):
            for nm in ("q", "k", "v", "att", "n1", "ff", "n2", "dn2", "dn1",
                       "dn1b", "dr1", "dq", "dk", "dv", "dxa"):
                b[nm + t] = dev.buf((n, L))
            for nm in ("ffp", "ffh", "dpre"):
                b[nm + t] = dev.buf((n, F))
            for nm in ("sc", "st", "s2", "ot"):
                b[nm + t] = dev.buf((n, n))
        b["lpE"] = dev.buf((n, L))
        b["dhinE"] = dev.buf((n, L))
        b["outD"] = dev.buf((n, L))
        b["z"] = dev.buf((n, L))          # decode's input, the sampled latent
        self.set_masks(None)

    # -- inputs ----------------------------------------------------------
    def set_input(self, x):
        self.dev.queue.write_buffer(
            self.b["x"], 0, np.ascontiguousarray(x, np.float32).tobytes())

    def set_masks(self, masks):
        """Write each dropout layer's inverted mask; ``None`` means eval.

        ``masks`` is keyed by the GAT layer's state_dict prefix; a value is a
        0/1 array of length ``e``. The kernel multiplies the softmaxed weights
        by ``mask / (1 - p)``, which is what ``F.dropout`` returns.
        """
        for i, (key, _, _, p) in enumerate(self.gats):
            if p == 0.0 or masks is None:
                mu = np.ones(self.e, np.float32)      # eval: no dropout at all
            else:
                mu = (np.asarray(masks[key], np.float64)[self.pd]
                      * (1.0 / (1.0 - p))).astype(np.float32)
            self.dev.queue.write_buffer(self.b[f"mu{i}"], 0, mu.tobytes())

    # -- reads -----------------------------------------------------------
    def read(self, name, shape):
        return self.dev.read(name, shape, scope=self.b)

    def latent(self):
        """``hidden_state`` -- vae.py:63: it is the *encoder block's* output,
        not the in-GAT's, and it is what ``get_recon`` stores in ``obsm``."""
        return self.read("n2E", (self.n, self.L))

    def recon(self):
        return self.read("out3", (self.n, self.G))

    def grads(self):
        return {k: self.read("g:" + k, self.shape[k]) for k in self.keys}

    def params_now(self):
        return {k: self.read("w:" + k, self.shape[k]) for k in self.keys}

    def optimizer_state(self):
        """AdamW's moments and the global step, for a per-batch rebuild.

        A mini-batch model is constructed over its own nodes, so its
        ``m:``/``v:`` buffers start at zero. Reading them back and writing
        them into the next batch's model is what makes the sequence of steps
        one optimiser's state -- bias correction depends on the step count,
        not on the number of models built.
        """
        return {"m": {k: self.read("m:" + k, self.shape[k])
                      for k in self.keys},
                "v": {k: self.read("v:" + k, self.shape[k])
                      for k in self.keys},
                "step": int(self.step_no)}

    def set_optimizer(self, state):
        for k in self.keys:
            for tag in ("m", "v"):
                self.dev.queue.write_buffer(
                    self.b[f"{tag}:{k}"], 0,
                    np.ascontiguousarray(state[tag][k], np.float32).tobytes())
        self.step_no = int(state["step"])

    def shared_buffers(self):
        """The weight and Adam-moment buffers a per-batch rebuild may carry.

        Shapes depend on the feature width, not on the sampled subgraph, so
        the next batch's model binds these instead of uploading weights and
        zero-filling the moments. ``step`` travels with them because the
        AdamW bias correction is a function of the global step, not of the
        number of models built.
        """
        return {"w": {k: self.b["w:" + k] for k in self.keys},
                "m": {k: self.b["m:" + k] for k in self.keys},
                "v": {k: self.b["v:" + k] for k in self.keys},
                "t": {k: self.b["t:" + k] for k in self.tpose},
                "step": int(self.step_no)}

    def release(self, keep_buffers=None):
        """Destroy this model's buffers, graph included.

        The graph's buffers are registered under their names on the device;
        they are removed from that table first, and only when the table still
        points at this graph's buffer (a later graph rebinds the name).
        wgpu-native keeps a buffer alive through the pipeline's bind-group
        cache until the buffer itself is destroyed -- measured 2026-12-03:
        122 MiB per 600-node model, 24 GB after 200 build-and-drop cycles.

        ``keep_buffers`` is the dict this model's owner carried out with
        :meth:`shared_buffers`; those weight and moment buffers belong to the
        chain, not to this model, and are left alone.
        """
        keep = set()
        for tag in ("w", "m", "v", "t"):
            keep |= {id(x) for x in (keep_buffers or {}).get(tag, {}).values()}
        if self.shared is not None:
            keep |= {id(x) for tag in ("w", "m", "v", "t")
                     for x in self.shared[tag].values()}
        for name, b in self.graph.b.items():
            if self.dev.names.get(name) is b:
                del self.dev.names[name]
        # The bind-group pool pins the wrappers this model is about to
        # destroy -- ``keep`` in ``Device._bind`` exists precisely so a cached
        # bind group never outlives its buffers. ``stamo/_train.py`` drops
        # those entries per step; this path did not, so a batched run added a
        # pool entry per batch and kept it for the rest of the process.
        doomed = [b for b in self.b.values() if id(b) not in keep]
        self.dev.forget(doomed)
        for b in doomed:
            b.destroy()
        self.b.clear()

    def stats(self):
        return self.read("stat", (3,))
