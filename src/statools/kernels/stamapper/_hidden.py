"""stamapper's shared relational hidden block, ``HiddenRRGCN``."""
import numpy as np

from statools.kernels.core import U, fbits
from statools.kernels.stamapper._dispatch import (
    _adam_step,
    _edge_sets,
    _ln,
    _lnb,
    _rsum,
    _xavier_uniform,
    attach,
)
from statools.kernels.stamapper._notes import HIDDEN_RELS, HIDDEN_TAGS, NTYPE


class HiddenBlock:
    """``HiddenRRGCN``'s shared ``BaseMixConvLayer`` (hidden.py:191-267), one
    ``GraphConvLayer`` per relation, applied ``apps`` times with one set of
    weights.

    ``PARAMETERS.py:40-41`` selects ``share_hidden_weights=True`` with
    ``num_hidden_layers=2``, so ``HiddenRGCN`` is not the branch a trained run
    takes: the same module runs twice (hidden.py:253-262).  Every relation is
    a ``GraphConvLayer(in_dim=out_dim=h_dim, norm='right', weight=True,
    bias=False, activation=None)`` (hidden.py:163-175), so the aggregate is
    summed first and multiplied afterwards, and ``HeteroGraphConv`` sums the
    relations that land on the same node type (heteroframe.py:179-183).  Then
    ``apply_out``: LayerNorm on each node type, bias, LeakyReLU(0.05)
    (base_layers.py:165-174).  ``share_layernorm=True`` leaves
    ``self.layernorms`` None (hidden.py:200-204), which is why no second
    LayerNorm sits between the two applications.

    ``rels`` maps a relation name to ``(src type, dst type, src, dst)``.  Only
    the five names ``HiddenRRGCN`` builds modules for are used; any other edge
    type is skipped the way ``HeteroGraphConv`` skips it (heteroframe.py:145).
    """

    def __init__(self, dev, n_cell, n_gene, H, rels, apps=2, seed=0,
                 slope=0.05, lr=3e-4, wd=1e-2, dropout=0.0):
        attach(dev)
        self.dev = dev
        self.Nc, self.Ng, self.H = int(n_cell), int(n_gene), int(H)
        self.apps = int(apps)
        self.slope = float(slope)
        # `dropout=0.2` per application in train mode (hidden.py:191-198 is
        # commented out upstream, so this is BaseMixConvLayer.apply_out's), 0
        # is eval and is what the float64 reference is written against.
        self.dropout = float(dropout)
        self.seed = int(seed)
        # one mask draw per forward; the Adam clock (``t``) is not the same
        # thing and must not move when a caller runs a forward without update
        self.draws = 0
        # eval-mode forward (upstream's ``model.train(False)`` at inference):
        # no mask draw, dropout is the identity
        self.eval_mode = False
        self.lr, self.wd, self.t = float(lr), float(wd), 0
        self.n = {"cell": self.Nc, "gene": self.Ng}
        self.rel = []          # (name, tag, src type, dst type)
        b = {}
        for name in HIDDEN_RELS:
            if name not in rels:
                continue
            st, dt, src, dst = rels[name]
            tag = HIDDEN_TAGS[name]
            sets, e = _edge_sets(dev, src, dst, self.n[st], self.n[dt],
                                 "h_" + tag)
            if e == 0:
                continue
            b.update(sets)
            self.rel.append((name, tag, st, dt))
        assert self.rel, "no relation of HiddenRRGCN's five has an edge"
        rng = np.random.RandomState(seed)
        self.init = {}
        for _, tag, _, _ in self.rel:
            # GraphConvLayer.reset_parameters: xavier_uniform_ with gain 1.0
            self.init["h_W_" + tag] = _xavier_uniform(
                rng, (self.H, self.H), 1.0)
        for t in ("C", "G"):
            self.init["h_b" + t] = np.zeros(self.H, np.float32)
            self.init["h_gam" + t] = np.ones(self.H, np.float32)
            self.init["h_bet" + t] = np.zeros(self.H, np.float32)
        self.pshape = {k: v.shape for k, v in self.init.items()}
        self.pgrad = [(k, "g" + k) for k in self.init]
        for k, v in self.init.items():
            b[k] = dev.up(v)
            b["g" + k] = dev.buf(v.shape)
            b["m_" + k] = dev.buf(v.shape)
            b["v_" + k] = dev.buf(v.shape)
        b["stat"] = dev.up(np.array([0.0, 0.0, 1.0], np.float32))
        for a in range(self.apps):
            for _, tag, _, dt in self.rel:
                b[f"h{a}_agg_{tag}"] = dev.buf((self.n[dt], self.H))
                b[f"h{a}_aw_{tag}"] = dev.buf((self.n[dt], self.H))
                b[f"h{a}_daw_{tag}"] = dev.buf((self.n[dt], self.H))
                b[f"h{a}_dagg_{tag}"] = dev.buf((self.n[dt], self.H))
            for t, n in self.n.items():
                for nm in ("y", "xh", "z", "pre", "out", "dp", "dy"):
                    b[f"h{a}_{nm}_{t}"] = dev.buf((n, self.H))
                b[f"h{a}_din_{t}"] = dev.buf((n, self.H))
                b[f"h{a}_rstd_{t}"] = dev.buf(n)
                if self.dropout > 0.0:
                    # the mask this application draws for this node type
                    b[f"h{a}_dm_{t}"] = dev.buf((n, self.H))
        for t, n in self.n.items():
            b[f"h_tmp_{t}"] = dev.buf((n, self.H))
        self.b = b
        # app 0 reads the embedding, every later app reads the previous output
        last = self.apps - 1
        self.out_cell = f"h{last}_out_cell"
        self.out_gene = f"h{last}_out_gene"
        self.din_cell = "h0_din_cell"
        self.din_gene = "h0_din_gene"
        dev.register(self.b)

    def _dm_seed(self, app, ntype):
        """The mask seed for one application, node type and draw.

        ``draws`` counts forwards, not optimiser steps: consecutive forwards
        get different masks whether or not they update, and a rerun of the
        same script replays the same sequence. The mixers are the usual
        32-bit odd constants; the point is that the three axes do not collide.
        """
        cell = 0 if ntype == "cell" else 1
        return ((0x9E3779B1 * self.draws + 0x85EBCA6B * (app + 1)
                 + 0xC2B2AE35 * (cell + 1) + self.seed) & 0xFFFFFFFF)

    # ---- forward -------------------------------------------------------
    def forward(self):
        dev, b = self.dev, self.b
        H = self.H
        if not self.eval_mode:
            self.draws += 1
        enc = dev.create_command_encoder()
        for a in range(self.apps):
            for t in self.n:
                enc.clear_buffer(b[f"h{a}_y_{t}"], 0, self.n[t] * H * 4)
        cp = dev.pass_(enc)
        for a in range(self.apps):
            src = {t: (f"e_out_{t}" if a == 0
                       else f"h{a - 1}_out_{t}") for t in self.n}
            for _, tag, st, dt in self.rel:
                n_dt = self.n[dt]
                gr, stride = dev.grid(n_dt * H)
                _rsum(dev, cp, [f"h_{tag}_SRC", f"h_{tag}_SD", f"h_{tag}_ED",
                                src[st], f"h{a}_agg_{tag}"], n_dt, H, 0, b)
                dev.gemm(cp, f"h{a}_agg_{tag}", "h_W_" + tag,
                         f"h{a}_aw_{tag}", n_dt, H, H, A=(H, 1), B=(H, 1),
                         scope=b)
                dev.dispatch(cp, "sm_axpyr",
                             [f"h{a}_aw_{tag}", f"h_{tag}_INV",
                              f"h{a}_y_{dt}"],
                             U(n_dt * H, H, stride, 1), gr, scope=b)
            for t, n in self.n.items():
                gr, stride = dev.grid(n * H)
                _ln(dev, cp, [f"h{a}_y_{t}", "h_gam" + NTYPE[t],
                                   "h_bet" + NTYPE[t], "h_b" + NTYPE[t],
                                   f"h{a}_xh_{t}", f"h{a}_z_{t}",
                                   f"h{a}_pre_{t}", f"h{a}_rstd_{t}"],
                         n, H, 1e-5, b)
                out = f"h{a}_out_{t}"
                if self.dropout == 0.0 or self.eval_mode:
                    dev.dispatch(cp, "sm_lky", [f"h{a}_pre_{t}", out],
                                 U(n * H, fbits(self.slope), stride), gr,
                                 scope=b)
                else:
                    # apply_out ends on the mask (base_layers.py:165-174:
                    # layernorm, bias, activation, dropout). The unmasked
                    # activation lands in the scratch the backward also uses;
                    # the head reads only the masked one.
                    dev.dispatch(cp, "sm_lky", [f"h{a}_pre_{t}", f"h_tmp_{t}"],
                                 U(n * H, fbits(self.slope), stride), gr,
                                 scope=b)
                    dev.dispatch(cp, "sm_dm", [f"h{a}_dm_{t}"],
                                 U(n * H, self._dm_seed(a, t), stride,
                                   fbits(1.0 - self.dropout)), gr, scope=b)
                    dev.dispatch(cp, "mul",
                                 [f"h_tmp_{t}", f"h{a}_dm_{t}", out],
                                 U(n * H, stride), gr, scope=b)
        cp.end()
        dev.submit(enc)

    # ---- backward ------------------------------------------------------
    def backward(self, dout_gene, dout_cell):
        dev, b = self.dev, self.b
        H = self.H
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        slope = fbits(self.slope)
        for a in reversed(range(self.apps)):
            first = (a == self.apps - 1)
            dout = {"cell": dout_cell if first else f"h{a + 1}_din_cell",
                    "gene": dout_gene if first else f"h{a + 1}_din_gene"}
            acc = 0 if first else 1
            for t, n in self.n.items():
                gr, stride = dev.grid(n * H)
                din = dout[t]
                if self.dropout > 0.0:
                    # the same mask, on the way in only: the leaky
                    # derivative is still taken at the unmasked pre-activation
                    dev.dispatch(cp, "mul",
                                 [dout[t], f"h{a}_dm_{t}", f"h_tmp_{t}"],
                                 U(n * H, stride), gr, scope=b)
                    din = f"h_tmp_{t}"
                dev.dispatch(cp, "sm_lkyb", [f"h{a}_pre_{t}", din,
                                             f"h{a}_dp_{t}"],
                             U(n * H, slope, stride), gr, scope=b)
                dev.dispatch(cp, "sm_csum",
                             [f"h{a}_dp_{t}", "gh_b" + NTYPE[t]],
                             U(n, H, acc), H, scope=b)
                dev.dispatch(cp, "mul",
                             [f"h{a}_dp_{t}", f"h{a}_xh_{t}",
                              f"h_tmp_{t}"], U(n * H, stride), gr, scope=b)
                dev.dispatch(cp, "sm_csum",
                             [f"h_tmp_{t}", "gh_gam" + NTYPE[t]],
                             U(n, H, acc), H, scope=b)
                dev.dispatch(cp, "sm_csum",
                             [f"h{a}_dp_{t}", "gh_bet" + NTYPE[t]],
                             U(n, H, acc), H, scope=b)
                _lnb(dev, cp, [f"h{a}_dp_{t}", f"h{a}_xh_{t}",
                                    f"h{a}_rstd_{t}", "h_gam" + NTYPE[t],
                                    f"h{a}_dy_{t}"], n, H, b)
            # one backward per relation; the source gradient accumulates
            # across the relations that share a source node type
            seen = set()
            for _, tag, st, dt in self.rel:
                n_dt, n_st = self.n[dt], self.n[st]
                gr, stride = dev.grid(n_dt * H)
                dev.dispatch(cp, "sm_axpyr",
                             [f"h{a}_dy_{dt}", f"h_{tag}_INV",
                              f"h{a}_daw_{tag}"],
                             U(n_dt * H, H, stride, 0), gr, scope=b)
                dev.dw_gemm(cp, f"h{a}_agg_{tag}", f"h{a}_daw_{tag}",
                            "gh_W_" + tag, H, H, n_dt, acc=acc, scope=b)
                dev.gemm(cp, f"h{a}_daw_{tag}", "h_W_" + tag,
                         f"h{a}_dagg_{tag}", n_dt, H, H, A=(H, 1),
                         B=(1, H), scope=b)
                din = f"h{a}_din_{st}"
                _rsum(dev, cp, [f"h_{tag}_DST", f"h_{tag}_SS", f"h_{tag}_ES",
                                f"h{a}_dagg_{tag}", din], n_st, H,
                      1 if st in seen else 0, b)
                seen.add(st)
        cp.end()
        dev.submit(enc)

    # ---- readouts ------------------------------------------------------
    def tensors(self):
        H = self.H
        get = lambda n, s: self.dev.read(n, s, self.b)
        out = {}
        for a in range(self.apps):
            for _, tag, _, dt in self.rel:
                n = self.n[dt]
                out[f"a{a}_agg_{tag}"] = get(f"h{a}_agg_{tag}", (n, H))
                out[f"a{a}_aw_{tag}"] = get(f"h{a}_aw_{tag}", (n, H))
            for t, n in self.n.items():
                for nm in ("y", "xh", "pre", "out", "dp", "dy"):
                    out[f"a{a}_{nm}_{t}"] = get(f"h{a}_{nm}_{t}", (n, H))
                out[f"a{a}_rstd_{t}"] = get(f"h{a}_rstd_{t}", (n,))
        return out

    def grads(self):
        H = self.H
        get = lambda n, s: self.dev.read(n, s, self.b)
        out = {k: get("g" + k, self.pshape[k]) for k in self.init}
        for t, n in self.n.items():
            out["din_" + t] = get(f"h0_din_{t}", (n, H))
        return out

    def params(self):
        return {k: self.dev.read(k, v.shape, self.b)
                for k, v in self.init.items()}

    def apply(self, stat="stat"):
        self.t += 1
        enc = self.dev.create_command_encoder()
        cp = self.dev.pass_(enc)
        _adam_step(self.dev, cp, self.b, self.pgrad, self.pshape,
                   self.t, self.lr, self.wd, stat)
        cp.end()
        self.dev.submit(enc)

    update = apply
