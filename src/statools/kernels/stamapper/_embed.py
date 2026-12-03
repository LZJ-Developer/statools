"""stamapper's embedding layer over ``express`` and ``self_loop_cell``."""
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


class EmbedLayer:
    """``GeneralRGCLayer`` over ``express`` and ``self_loop_cell``.

    From ``CGGCNet._build_embed_layer`` (cggc.py:306-324) and
    ``GeneralRGCLayer`` (base_layers.py:413-591), at the parameters of
    PARAMETERS.py:29-54: ``norm='right'``, a ``(n_feats, h_dim)`` weight per
    relation ``xavier_uniform_(gain=sqrt(2))`` (the 'relu' gain), bias on both
    node types, ``activation=LeakyReLU(0.05)``, and a LayerNorm on both node
    types because ``layernorm_ntypes`` is set to ``g.ntypes``.

    ``GraphConvLayer`` (base_layers.py:760-915) aggregates the source rows
    over in-edges, multiplies by the relation weight and divides by the
    destination's in-degree (clamped to 1).  Upstream multiplies *before*
    aggregating when ``in_dim > out_dim`` (base_layers.py:881-897) and after
    otherwise; the two are the same function because aggregation is linear,
    so this port keeps one order (``self.pre``) chosen the way upstream
    chooses it, and the check runs both.

    ``express`` is ``(src cell, dst gene)``, ``self_loop`` is
    ``(src cell, dst cell)`` -- upstream a sparse identity.  The two relations
    write to different destination types, so ``HeteroGraphConv``'s sum has
    nothing to add up here; it matters in ``HiddenBlock``.
    """

    def __init__(self, dev, n_cell, n_gene, n_feat, H, express, self_loop,
                 seed=0, slope=0.05, lr=3e-4, wd=1e-2, dropout=0.0):
        attach(dev)
        self.dev = dev
        self.Nc, self.Ng = int(n_cell), int(n_gene)
        self.F, self.H = int(n_feat), int(H)
        self.slope = float(slope)
        # CGGCNet passes the model's ``dropout`` down to this layer too
        # (cggc.py:148-150 overrides _build_embed_layer's own default of 0),
        # and GeneralRGCLayer's ``_apply`` ends on it (base_layers.py:454).
        # ``dropout_feat``, the one on the input features, stays 0.
        self.dropout = float(dropout)
        self.seed = int(seed)
        self.draws = 0
        # eval-mode forward (upstream's ``model.train(False)`` at inference):
        # no mask draw, dropout is the identity
        self.eval_mode = False
        self.lr, self.wd, self.t = float(lr), float(wd), 0
        # GraphConvLayer's two arithmetic paths (base_layers.py:881-897)
        self.pre = self.F > self.H
        rng = np.random.RandomState(seed)
        gain = np.sqrt(2.0)                    # calculate_gain('relu')
        self.init = {
            "e_WX": _xavier_uniform(rng, (self.F, self.H), gain),
            "e_WSELF": _xavier_uniform(rng, (self.F, self.H), gain),
            "e_bG": np.zeros(self.H, np.float32),
            "e_bC": np.zeros(self.H, np.float32),
            "e_gamG": np.ones(self.H, np.float32),
            "e_betG": np.zeros(self.H, np.float32),
            "e_gamC": np.ones(self.H, np.float32),
            "e_betC": np.zeros(self.H, np.float32),
        }
        self.pshape = {k: v.shape for k, v in self.init.items()}
        self.pgrad = [(k, "g" + k) for k in self.init]
        Nc, Ng, F, H = self.Nc, self.Ng, self.F, self.H
        b = {k: dev.up(v) for k, v in self.init.items()}
        b["e_X"] = dev.buf((Nc, F))
        for k in self.init:
            b["g" + k] = dev.buf(self.init[k].shape)
            b["m_" + k] = dev.buf(self.init[k].shape)
            b["v_" + k] = dev.buf(self.init[k].shape)
        b["stat"] = dev.up(np.array([0.0, 0.0, 1.0], np.float32))
        ex, e_ex = _edge_sets(dev, express[0], express[1], Nc, Ng, "e_ex")
        sc, e_sc = _edge_sets(dev, self_loop[0], self_loop[1], Nc, Nc, "e_sc")
        assert e_ex > 0, "the express relation has no edge"
        assert e_sc > 0, "the self_loop_cell relation has no edge"
        b.update(ex)
        b.update(sc)
        if self.pre:
            b["e_fm_ex"] = dev.buf((Nc, H))
            b["e_fm_sc"] = dev.buf((Nc, H))
            b["e_agg_ex"] = dev.buf((Ng, H))
            b["e_agg_sc"] = dev.buf((Nc, H))
            # the weight was already applied, so the "after relation weight"
            # tensor is the aggregation itself
            b["e_aw_ex"] = b["e_agg_ex"]
            b["e_aw_sc"] = b["e_agg_sc"]
            b["e_dfm_ex"] = dev.buf((Nc, H))
            b["e_dfm_sc"] = dev.buf((Nc, H))
        else:
            b["e_agg_ex"] = dev.buf((Ng, F))
            b["e_agg_sc"] = dev.buf((Nc, F))
            b["e_aw_ex"] = dev.buf((Ng, H))
            b["e_aw_sc"] = dev.buf((Nc, H))
            b["e_dagg_ex"] = dev.buf((Ng, F))
            b["e_dagg_sc"] = dev.buf((Nc, F))
        for t, n in (("g", Ng), ("c", Nc)):
            for nm in ("y", "xh", "z", "pre", "dp", "dy", "tmp"):
                b[f"e_{nm}_{t}"] = dev.buf((n, H))
            b[f"e_rstd_{t}"] = dev.buf(n)
            if self.dropout > 0.0:
                b[f"e_dm_{t}"] = dev.buf((n, H))
        # The two outputs the next layer reads, named by node type: the hidden
        # block addresses its input by ("cell", "gene"), not by this module's
        # short "c"/"g" tags.
        b["e_out_gene"] = dev.buf((Ng, H))
        b["e_out_cell"] = dev.buf((Nc, H))
        b["e_daw_ex"] = dev.buf((Ng, H))
        b["e_daw_sc"] = dev.buf((Nc, H))
        b["e_dx"] = dev.buf((Nc, F))
        self.b = b
        dev.register(self.b)

    def _dm_seed(self, ntype):
        """The mask seed for one node type and draw; see
        ``HiddenBlock._dm_seed``."""
        gene = 1 if ntype == "g" else 0
        return ((0x9E3779B1 * self.draws + 0x85EBCA6B * (gene + 1)
                 + self.seed) & 0xFFFFFFFF)

    # ---- inputs --------------------------------------------------------
    def set_input(self, X):
        assert np.shape(X) == (self.Nc, self.F), np.shape(X)
        self.dev.queue.write_buffer(
            self.b["e_X"], 0, np.ascontiguousarray(X, np.float32).tobytes())

    # ---- forward -------------------------------------------------------
    def forward(self):
        dev, b = self.dev, self.b
        Nc, Ng, F, H = self.Nc, self.Ng, self.F, self.H
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        if self.pre:
            dev.gemm(cp, "e_X", "e_WX", "e_fm_ex", Nc, H, F, A=(F, 1),
                     B=(H, 1), scope=b)
            _rsum(dev, cp, ["e_ex_SRC", "e_ex_SD", "e_ex_ED", "e_fm_ex",
                            "e_agg_ex"], Ng, H, 0, b)
            dev.gemm(cp, "e_X", "e_WSELF", "e_fm_sc", Nc, H, F, A=(F, 1),
                     B=(H, 1), scope=b)
            _rsum(dev, cp, ["e_sc_SRC", "e_sc_SD", "e_sc_ED", "e_fm_sc",
                            "e_agg_sc"], Nc, H, 0, b)
        else:
            _rsum(dev, cp, ["e_ex_SRC", "e_ex_SD", "e_ex_ED", "e_X",
                            "e_agg_ex"], Ng, F, 0, b)
            dev.gemm(cp, "e_agg_ex", "e_WX", "e_aw_ex", Ng, H, F, A=(F, 1),
                     B=(H, 1), scope=b)
            _rsum(dev, cp, ["e_sc_SRC", "e_sc_SD", "e_sc_ED", "e_X",
                            "e_agg_sc"], Nc, F, 0, b)
            dev.gemm(cp, "e_agg_sc", "e_WSELF", "e_aw_sc", Nc, H, F,
                     A=(F, 1), B=(H, 1), scope=b)
        gr, st = dev.grid(Ng * H)
        dev.dispatch(cp, "sm_axpyr", ["e_aw_ex", "e_ex_INV", "e_y_g"],
                     U(Ng * H, H, st, 0), gr, scope=b)
        gr, st = dev.grid(Nc * H)
        dev.dispatch(cp, "sm_axpyr", ["e_aw_sc", "e_sc_INV", "e_y_c"],
                     U(Nc * H, H, st, 0), gr, scope=b)
        slope = fbits(self.slope)
        if not self.eval_mode:
            self.draws += 1
        for n, t, gam, bet, bias in ((Ng, "g", "e_gamG", "e_betG", "e_bG"),
                                     (Nc, "c", "e_gamC", "e_betC", "e_bC")):
            _ln(dev, cp, [f"e_y_{t}", gam, bet, bias, f"e_xh_{t}",
                           f"e_z_{t}", f"e_pre_{t}", f"e_rstd_{t}"],
                    n, H, 1e-5, b)
            gr, st = dev.grid(n * H)
            out = "e_out_gene" if t == "g" else "e_out_cell"
            if self.dropout == 0.0 or self.eval_mode:
                dev.dispatch(cp, "sm_lky", [f"e_pre_{t}", out],
                             U(n * H, slope, st), gr, scope=b)
            else:
                dev.dispatch(cp, "sm_lky", [f"e_pre_{t}", f"e_tmp_{t}"],
                             U(n * H, slope, st), gr, scope=b)
                dev.dispatch(cp, "sm_dm", [f"e_dm_{t}"],
                             U(n * H, self._dm_seed(t), st,
                               fbits(1.0 - self.dropout)), gr, scope=b)
                dev.dispatch(cp, "mul", [f"e_tmp_{t}", f"e_dm_{t}", out],
                             U(n * H, st), gr, scope=b)
        cp.end()
        dev.submit(enc)

    # ---- backward ------------------------------------------------------
    def backward(self, dout_gene, dout_cell):
        dev, b = self.dev, self.b
        Nc, Ng, F, H = self.Nc, self.Ng, self.F, self.H
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        slope = fbits(self.slope)
        for n, t, out, gam, bias in ((Ng, "g", dout_gene, "e_gamG", "e_bG"),
                                     (Nc, "c", dout_cell, "e_gamC", "e_bC")):
            gr, st = dev.grid(n * H)
            din = out
            if self.dropout > 0.0:
                # the forward's own mask, ahead of the activation's derivative
                dev.dispatch(cp, "mul", [out, f"e_dm_{t}", f"e_tmp_{t}"],
                             U(n * H, st), gr, scope=b)
                din = f"e_tmp_{t}"
            dev.dispatch(cp, "sm_lkyb", [f"e_pre_{t}", din, f"e_dp_{t}"],
                         U(n * H, slope, st), gr, scope=b)
            dev.dispatch(cp, "sm_csum", [f"e_dp_{t}", "g" + bias],
                         U(n, H, 0), H, scope=b)
            dev.dispatch(cp, "mul", [f"e_dp_{t}", f"e_xh_{t}", f"e_tmp_{t}"],
                         U(n * H, st), gr, scope=b)
            dev.dispatch(cp, "sm_csum", [f"e_tmp_{t}", "g" + gam],
                         U(n, H, 0), H, scope=b)
            dev.dispatch(cp, "sm_csum", [f"e_dp_{t}", "g" + gam.replace("gam", "bet")],
                         U(n, H, 0), H, scope=b)
            _lnb(dev, cp, [f"e_dp_{t}", f"e_xh_{t}", f"e_rstd_{t}", gam,
                            f"e_dy_{t}"], n, H, b)
        # express: d(aggregate) = dY / in-degree, then dW and dX
        gr, st = dev.grid(Ng * H)
        dev.dispatch(cp, "sm_axpyr", ["e_dy_g", "e_ex_INV", "e_daw_ex"],
                     U(Ng * H, H, st, 0), gr, scope=b)
        if self.pre:
            _rsum(dev, cp, ["e_ex_DST", "e_ex_SS", "e_ex_ES", "e_daw_ex",
                            "e_dfm_ex"], Nc, H, 0, b)
            dev.dw_gemm(cp, "e_X", "e_dfm_ex", "g" + "e_WX", F, H, Nc, scope=b)
            dev.gemm(cp, "e_dfm_ex", "e_WX", "e_dx", Nc, F, H, A=(H, 1),
                     B=(1, H), acc=0, scope=b)
        else:
            dev.dw_gemm(cp, "e_agg_ex", "e_daw_ex", "ge_WX", F, H, Ng, scope=b)
            dev.gemm(cp, "e_daw_ex", "e_WX", "e_dagg_ex", Ng, F, H, A=(H, 1),
                     B=(1, H), scope=b)
            _rsum(dev, cp, ["e_ex_DST", "e_ex_SS", "e_ex_ES", "e_dagg_ex",
                            "e_dx"], Nc, F, 0, b)
        # self_loop_cell: the same, accumulating into dX
        gr, st = dev.grid(Nc * H)
        dev.dispatch(cp, "sm_axpyr", ["e_dy_c", "e_sc_INV", "e_daw_sc"],
                     U(Nc * H, H, st, 0), gr, scope=b)
        if self.pre:
            _rsum(dev, cp, ["e_sc_DST", "e_sc_SS", "e_sc_ES", "e_daw_sc",
                            "e_dfm_sc"], Nc, H, 0, b)
            dev.dw_gemm(cp, "e_X", "e_dfm_sc", "ge_WSELF", F, H, Nc, scope=b)
            dev.gemm(cp, "e_dfm_sc", "e_WSELF", "e_dx", Nc, F, H, A=(H, 1),
                     B=(1, H), acc=1, scope=b)
        else:
            dev.dw_gemm(cp, "e_agg_sc", "e_daw_sc", "ge_WSELF", F, H, Nc,
                        scope=b)
            dev.gemm(cp, "e_daw_sc", "e_WSELF", "e_dagg_sc", Nc, F, H,
                     A=(H, 1), B=(1, H), scope=b)
            _rsum(dev, cp, ["e_sc_DST", "e_sc_SS", "e_sc_ES", "e_dagg_sc",
                            "e_dx"], Nc, F, 1, b)
        cp.end()
        dev.submit(enc)

    # ---- readouts ------------------------------------------------------
    def tensors(self):
        Nc, Ng, H = self.Nc, self.Ng, self.H
        get = lambda n, s: self.dev.read(n, s, self.b)
        out = {"agg_ex": get("e_agg_ex", (Ng, H if self.pre else self.F)),
               "aw_ex": get("e_aw_ex", (Ng, H)),
               "agg_sc": get("e_agg_sc", (Nc, H if self.pre else self.F)),
               "aw_sc": get("e_aw_sc", (Nc, H))}
        for t, n in (("g", Ng), ("c", Nc)):
            for nm in ("y", "xh", "pre", "dp", "dy"):
                out[f"{nm}_{t}"] = get(f"e_{nm}_{t}", (n, H))
            out[f"out_{t}"] = get(
                "e_out_gene" if t == "g" else "e_out_cell", (n, H))
            out[f"rstd_{t}"] = get(f"e_rstd_{t}", (n,))
        return out

    def grads(self):
        get = lambda n, s: self.dev.read(n, s, self.b)
        out = {k: get("g" + k, self.pshape[k]) for k in self.init}
        out["dx"] = get("e_dx", (self.Nc, self.F))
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
