"""stamapper's ``BaseMixConvLayer(GAT over expressed_by)`` head."""
import numpy as np

from statools.kernels.core import Device, U, fbits
from statools.kernels.stamapper._dispatch import (
    _adam_step,
    _edge_index,
    _ln,
    _lnb,
    _split_part,
    _split_reduce,
    attach,
)


class GATHead:
    """``BaseMixConvLayer(GAT over expressed_by)`` + LayerNorm + LS-CE.

    One ``run()`` is one encoder: forward, backward, no readback.
    ``update()`` applies one Adam step to the seven parameters, in the shape
    ``stagate_epoch.Epoch.apply`` has; it reads the clip factor from ``stat``,
    which starts at 1.0 because the trainer never clips (utils/train.py:312).

    ``xg``/``xc`` name the two input buffers the forward reads.  They default
    to this module's own ``hg``/``hc`` (the tracer's fixed embedding); a
    ``CGGC`` points them at the hidden block's last output, so the head reads
    it where it already is instead of copying it.
    """

    def __init__(self, dev: Device, n_cell, n_gene, h, heads, n_class,
                 src, dst, seed=0, eps=0.1, lr=3e-4, wd=1e-2,
                 attn_dropout=0.0):
        attach(dev)
        self.dev = dev
        self.n_cell, self.n_gene = int(n_cell), int(n_gene)
        self.H, self.NH, self.C = int(h), int(heads), int(n_class)
        self.HC = self.NH * self.C
        self.eps = float(eps)
        self.e = int(np.asarray(src).size)
        # `attn_drop=0.6` in train mode (base_layers.py, GraphAttentionLayer):
        # applied to the softmax'd coefficients, 0 is eval
        self.attn_dropout = float(attn_dropout)
        self.seed = int(seed)
        self.draws = 0
        # upstream's inference path (`infer_for_nodes`) calls
        # ``model.train(False)`` before scoring, so the scored logits are
        # eval-mode: no dropout draw and no mask. Training keeps the masks.
        self.eval_mode = False
        src = np.asarray(src, np.int64)
        dst = np.asarray(dst, np.int64)
        assert src.min() >= 0 and src.max() < self.n_gene
        assert dst.min() >= 0 and dst.max() < self.n_cell
        self.idx = _edge_index(dev, src, dst, self.n_gene, self.n_cell)
        # the longest reduction the split kernels can be handed: one gene's
        # edges (DELG/dF) and one spot's (DELD)
        self.max_g = int(np.bincount(src, minlength=self.n_gene).max())
        self.max_c = int(np.bincount(dst, minlength=self.n_cell).max())
        # set to an int to pin the split count; a check uses it to exercise the
        # stacked path on a test-sized graph
        self.force_splits = None
        nc, ng, H, NH, C, HC, e = (self.n_cell, self.n_gene, self.H, self.NH,
                                   self.C, self.HC, self.e)
        rng = np.random.RandomState(seed)
        # xavier_normal(gain=sqrt(2)), as reset_parameters does: for a weight
        # (out, in) that is gain*sqrt(2/(in+out)); for attn of shape
        # (1, heads, C) torch reads fan_in = heads*C and fan_out = C.
        wstd = np.sqrt(2.0) * np.sqrt(2.0 / (H + HC))
        astd = np.sqrt(2.0) * np.sqrt(2.0 / (HC + C))
        self.init = {
            "WS": (rng.randn(HC, H) * wstd).astype(np.float32),
            "WD": (rng.randn(HC, H) * wstd).astype(np.float32),
            "AL": (rng.randn(NH, C) * astd).astype(np.float32),
            "AR": (rng.randn(NH, C) * astd).astype(np.float32),
            "GAM": np.ones(C, np.float32),
            "BET": np.zeros(C, np.float32),
            "BS": np.zeros(C, np.float32),
        }
        b = {k: dev.up(v) for k, v in self.init.items()}
        self.pshape = {k: v.shape for k, v in self.init.items()}
        self.pgrad = [(k, "g" + k) for k in self.init]
        for k in self.init:
            b["g" + k] = dev.buf(self.init[k].shape)
            b["m_" + k] = dev.buf(self.init[k].shape)
            b["v_" + k] = dev.buf(self.init[k].shape)
        # stat[2] is the clip factor Adam scales the gradient by; upstream's
        # trainer never clips, so it starts at 1.0 and update() leaves it there.
        b["stat"] = dev.up(np.array([0.0, 0.0, 1.0], np.float32))
        b.update(self.idx)
        b.update({
            "hg": dev.buf((ng, H)), "hc": dev.buf((nc, H)),
            "FG": dev.buf((ng, HC)), "FC": dev.buf((nc, HC)),
            "EL": dev.buf((ng, NH)), "ER": dev.buf((nc, NH)),
            "S": dev.buf((e, NH)), "MX": dev.buf((nc, NH)),
            "EX": dev.buf((e, NH)), "DEN": dev.buf((nc, NH)),
            "AT": dev.buf((e, NH)),
            # the attention after dropout (aliases AT when it is off)
            "ATm": dev.buf((e, NH)), "ATM": dev.buf((e, NH)),
            "DATTm": dev.buf((e, NH)),
            "O": dev.buf((nc, C)), "XH": dev.buf((nc, C)),
            "Z": dev.buf((nc, C)), "Y": dev.buf((nc, C)),
            "RSTD": dev.buf(nc),
            "DLOG": dev.buf((nc, C)), "ROWL": dev.buf(nc),
            "LOSS": dev.buf(1), "DLBL": dev.buf((nc, C)),
            "GTMP": dev.buf((nc, C)),
            "DO": dev.buf((nc, C)), "DATT": dev.buf((e, NH)),
            "DSD": dev.buf((nc, NH)), "DU": dev.buf((e, NH)),
            "DELG": dev.buf((ng, NH)), "DELD": dev.buf((nc, NH)),
            "DFG": dev.buf((ng, HC)), "DFC": dev.buf((nc, HC)),
            "DHG": dev.buf((ng, H)), "DHC": dev.buf((nc, H)),
            "YLAB": dev.buf(nc, np.uint32), "WT": dev.buf(C),
            # 1 for the rows in the loss, 0 for the rest; all ones until a
            # minibatch step narrows it (see set_rows)
            "MSK": dev.up(np.ones(nc, np.float32)),
        })
        self.b = b
        self.wsum = 0.0
        # per-row loss weights and the batch's two normalisers; set_labels and
        # set_rows keep them in step with the device mask
        self._y = np.zeros(nc, np.uint32)
        self._w = np.zeros(C, np.float32)
        self._rows = nc
        self._wsum = 0.0
        self.lr, self.wd, self.t = float(lr), float(wd), 0
        self.xg, self.xc = "hg", "hc"

    def _dm_seed(self):
        """This step's attention-mask seed; see ``HiddenBlock._dm_seed``."""
        return ((0x9E3779B1 * self.draws + 0x27D4EB2F + self.seed)
                & 0xFFFFFFFF)

    # ---- inputs --------------------------------------------------------
    def set_labels(self, labels, weights):
        """The loss's two inputs, for a caller that supplies its own embedding
        (``CGGC`` points ``xg``/``xc`` at the hidden block's output)."""
        dev, b = self.dev, self.b
        q = dev.queue
        y = np.asarray(labels, np.uint32).reshape(-1)
        w = np.asarray(weights, np.float32).reshape(-1)
        assert y.shape == (self.n_cell,), y.shape
        assert w.shape == (self.C,), w.shape
        q.write_buffer(b["YLAB"], 0, y.tobytes())
        q.write_buffer(b["WT"], 0, w.tobytes())
        # the batch's own weight sum, the NLL term's normaliser; a full-batch
        # step has every row in the mask
        self.wsum = float(w[y].sum())
        assert self.wsum > 0.0, "the class weights give every label zero mass"
        self._y, self._w = y, w
        self._rows, self._wsum = int(self.n_cell), self.wsum
        q.write_buffer(b["MSK"], 0,
                       np.ones(self.n_cell, np.float32).tobytes())

    def set_rows(self, rows):
        """Restrict the loss to ``rows`` (cell indices); ``None`` restores all.

        DGL's neighbour sampler hands every step a batch of reference cells.
        The rows outside it contribute nothing to the loss or its gradient,
        and both normalisers -- the row count and the class-weight sum -- are
        taken over the batch, which is what upstream's per-batch
        cross-entropy does. ``set_labels`` must have run: the weight sum is
        read from the labels and class weights.
        """
        if rows is None:
            mask = np.ones(self.n_cell, np.float32)
        else:
            mask = np.zeros(self.n_cell, np.float32)
            mask[np.asarray(rows, np.int64)] = 1.0
        rows_n = int(mask.sum())
        if rows_n == 0:
            raise ValueError("set_rows was handed an empty batch")
        wsum = float((self._w[self._y] * mask).sum())
        if wsum <= 0.0:
            raise ValueError("the batch's class weights sum to zero")
        self.dev.queue.write_buffer(self.b["MSK"], 0, mask.tobytes())
        self._rows, self._wsum = rows_n, wsum

    def set_inputs(self, h_gene, h_cell, labels, weights):
        dev, b = self.dev, self.b
        q = dev.queue
        for name, arr in (("hg", h_gene), ("hc", h_cell)):
            q.write_buffer(b[name], 0,
                           np.ascontiguousarray(arr, np.float32).tobytes())
        self.set_labels(labels, weights)

    def _splits(self, n_items, cap=64, target=64):
        """How many ways to cut a reduction axis of ``n_items``.

        ``target`` is the least work a thread is worth waking for; below it the
        partials and the stacking pass cost more than the serial chain saved.
        """
        if self.force_splits:
            return int(self.force_splits)
        return max(1, min(cap, int(n_items) // target))

    # ---- one step ------------------------------------------------------
    def run(self, stop="backward"):
        dev, b = self.dev, self.b
        ng, nc, e = self.n_gene, self.n_cell, self.e
        H, NH, C, HC = self.H, self.NH, self.C, self.HC
        gh = fbits(1.0 / NH)
        ge = fbits(self.eps)
        if not self.eval_mode:
            self.draws += 1
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)

        # forward: embeddings, per-head scores and the per-spot softmax
        dev.gemm(cp, self.xg, "WS", "FG", ng, HC, H, A=(H, 1), B=(1, H),
                 scope=b)
        dev.gemm(cp, self.xc, "WD", "FC", nc, HC, H, A=(H, 1), B=(1, H),
                 scope=b)
        dev.dispatch(cp, "sm_dot", ["FG", "AL", "EL"], U(ng, NH, C, gh),
                     dev.grid(ng * NH)[0], scope=b)
        dev.dispatch(cp, "sm_dot", ["FC", "AR", "ER"], U(nc, NH, C, gh),
                     dev.grid(nc * NH)[0], scope=b)
        dev.dispatch(cp, "sm_score", ["EL", "ER", "SRC", "DST", "S"],
                     U(e, NH, dev.grid(e * NH)[1]), dev.grid(e * NH)[0],
                     scope=b)
        dev.dispatch(cp, "sm_mx", ["S", "SD", "ED", "MX"],
                     U(nc, NH, dev.grid(nc * NH)[1]), dev.grid(nc * NH)[0],
                     scope=b)
        dev.dispatch(cp, "sm_ex", ["S", "MX", "DST", "EX"],
                     U(e, NH, dev.grid(e * NH)[1]), dev.grid(e * NH)[0],
                     scope=b)
        dev.dispatch(cp, "sm_den", ["EX", "SD", "ED", "DEN"],
                     U(nc, NH, dev.grid(nc * NH)[1]), dev.grid(nc * NH)[0],
                     scope=b)
        dev.dispatch(cp, "sm_att", ["EX", "DEN", "DST", "AT"],
                     U(e, NH, dev.grid(e * NH)[1]), dev.grid(e * NH)[0],
                     scope=b)
        # attn_drop: applied to the softmax'd coefficients, as upstream's
        # GraphAttentionLayer does before the message pass
        att = "AT"
        if self.attn_dropout > 0.0 and not self.eval_mode:
            gr, st = dev.grid(e * NH)
            dev.dispatch(cp, "sm_dm", ["ATM"],
                         U(e * NH, self._dm_seed(), st,
                           fbits(1.0 - self.attn_dropout)), gr, scope=b)
            dev.dispatch(cp, "mul", ["AT", "ATM", "ATm"], U(e * NH, st), gr,
                         scope=b)
            att = "ATm"
        dev.dispatch(cp, "sm_msg", [att, "FG", "SRC", "SD", "ED", "O"],
                     U(nc, NH, C, gh, dev.grid(nc * C)[1]),
                     dev.grid(nc * C)[0], scope=b)
        if stop == "msg":
            cp.end()
            dev.submit(enc)
            return
        _ln(dev, cp, ["O", "GAM", "BET", "BS", "XH", "Z", "Y", "RSTD"],
            nc, C, 1e-5, b)
        dev.dispatch(cp, "sm_lsce", ["Y", "YLAB", "WT", "DLOG", "ROWL", "MSK"],
                     U(nc, C, ge, fbits(self._wsum), dev.grid(nc)[1],
                       fbits(float(self._rows))),
                     dev.grid(nc)[0], scope=b)
        dev.dispatch(cp, "sumv", ["ROWL", "LOSS"], U(nc), 1, scope=b)
        if stop in ("forward", "logits"):
            cp.end()
            dev.submit(enc)
            return

        # backward: loss -> LN -> head mean -> edge softmax -> el/er -> fc
        dev.dispatch(cp, "colsum", ["DLOG", "gBS"], U(nc, C), C, scope=b)
        _lnb(dev, cp, ["DLOG", "XH", "RSTD", "GAM", "DO"], nc, C, b)
        # dgamma/dbeta: column sums of dy*xhat and dy
        dev.dispatch(cp, "mul", ["DLOG", "XH", "GTMP"],
                     U(nc * C, dev.grid(nc * C)[1]), dev.grid(nc * C)[0],
                     scope=b)
        dev.dispatch(cp, "colsum", ["GTMP", "gGAM"], U(nc, C), C, scope=b)
        dev.dispatch(cp, "colsum", ["DLOG", "gBET"], U(nc, C), C, scope=b)
        dev.dispatch(cp, "sm_datt", ["DO", "FG", "SRC", "DST", "DATT"],
                     U(e, NH, C, gh, dev.grid(e * NH)[1]),
                     dev.grid(e * NH)[0], scope=b)
        datt = "DATT"
        if self.attn_dropout > 0.0:
            gr, st = dev.grid(e * NH)
            dev.dispatch(cp, "mul", ["DATT", "ATM", "DATTm"],
                         U(e * NH, st), gr, scope=b)
            datt = "DATTm"
        # the incoming gradient is masked (dropout's backward), but the
        # softmax Jacobian is taken at the *pre-dropout* coefficients:
        # dropout sits after the softmax, so its output is not the softmax
        # probability the Jacobian needs. Passing the masked ``att`` here
        # corrupts the gradient at attn_drop=0.6 (measured: 0.52 accuracy).
        dev.dispatch(cp, "sm_sumd", [datt, "AT", "SD", "ED", "DSD"],
                     U(nc, NH, dev.grid(nc * NH)[1]), dev.grid(nc * NH)[0],
                     scope=b)
        dev.dispatch(cp, "sm_du", [datt, "DSD", "DEN", "EX", "S", "DST",
                                   "DU"],
                     U(e, NH, dev.grid(e * NH)[1]), dev.grid(e * NH)[0],
                     scope=b)
        # the three long reductions: each is split over its own axis and stacked
        s_de = self._splits(self.max_g)
        ndg = ng * NH
        part = _split_part(dev, "DELG", ndg, s_de)
        dev.dispatch(cp, "sm_des", ["DU", "IDX", "SG", "EG", part],
                     U(ng, NH, s_de, 1), ((ndg + 63) // 64 * s_de,), scope=b)
        _split_reduce(dev, cp, part, "DELG", ndg, s_de, b)
        s_dld = self._splits(self.max_c)
        ndd = nc * NH
        part = _split_part(dev, "DELD", ndd, s_dld)
        dev.dispatch(cp, "sm_des", ["DU", "IDX", "SD", "ED", part],
                     U(nc, NH, s_dld, 0), ((ndd + 63) // 64 * s_dld,), scope=b)
        _split_reduce(dev, cp, part, "DELD", ndd, s_dld, b)
        s_dxf = self._splits(self.max_g)
        ndf = ng * HC
        part = _split_part(dev, "DFG", ndf, s_dxf)
        dev.dispatch(cp, "sm_dxfs", [att, "DO", "IDX", "DSTG", "SG", "EG",
                                     part],
                     U(ng, NH, C, s_dxf, gh), ((ndf + 63) // 64 * s_dxf,),
                     scope=b)
        _split_reduce(dev, cp, part, "DFG", ndf, s_dxf, b)
        dev.dispatch(cp, "sm_dotb", ["DELG", "AL", "DFG"],
                     U(ng, NH, C, dev.grid(ng * HC)[1], 0),
                     dev.grid(ng * HC)[0], scope=b)
        dev.dispatch(cp, "sm_dotb", ["DELD", "AR", "DFC"],
                     U(nc, NH, C, dev.grid(nc * HC)[1], 1),
                     dev.grid(nc * HC)[0], scope=b)
        # dA: the node axis is 32,340 long on the cell side -- split, then stack
        for de, f, out, nodes in (("DELG", "FG", "gAL", ng),
                                  ("DELD", "FC", "gAR", nc)):
            s_dab = self._splits(nodes, cap=128, target=256)
            part = _split_part(dev, out, HC, s_dab)
            dev.dispatch(cp, "sm_dabs", [de, f, part], U(NH, C, nodes, s_dab),
                         ((HC + 63) // 64 * s_dab,), scope=b)
            _split_reduce(dev, cp, part, out, HC, s_dab, b)
        dev.dw_gemm(cp, "DFG", self.xg, "gWS", HC, H, ng, scope=b)
        dev.dw_gemm(cp, "DFC", self.xc, "gWD", HC, H, nc, scope=b)
        dev.gemm(cp, "DFG", "WS", "DHG", ng, H, HC, A=(HC, 1), B=(H, 1),
                 scope=b)
        dev.gemm(cp, "DFC", "WD", "DHC", nc, H, HC, A=(HC, 1), B=(H, 1),
                 scope=b)
        cp.end()
        dev.submit(enc)

    # ---- readouts ------------------------------------------------------
    def logits(self):
        return self.dev.read("Y", (self.n_cell, self.C), self.b)

    def loss(self):
        return float(self.dev.read("LOSS", (1,), self.b)[0])

    def tensors(self):
        """Every intermediate the check compares, in one readback."""
        nc, ng, e, NH, C, HC = (self.n_cell, self.n_gene, self.e, self.NH,
                                self.C, self.HC)
        get = lambda n, s: self.dev.read(n, s, self.b)
        return {
            "FG": get("FG", (ng, HC)), "FC": get("FC", (nc, HC)),
            "EL": get("EL", (ng, NH)), "ER": get("ER", (nc, NH)),
            "S": get("S", (e, NH)), "EX": get("EX", (e, NH)),
            "AT": get("AT", (e, NH)), "O": get("O", (nc, C)),
            "Z": get("Z", (nc, C)), "Y": get("Y", (nc, C)),
            "DLOG": get("DLOG", (nc, C)), "DO": get("DO", (nc, C)),
            "DATT": get("DATT", (e, NH)), "DU": get("DU", (e, NH)),
            "DELG": get("DELG", (ng, NH)), "DELD": get("DELD", (nc, NH)),
        }

    def grads(self):
        nc, ng, H, NH, C, HC = (self.n_cell, self.n_gene, self.H, self.NH,
                                self.C, self.HC)
        get = lambda n, s: self.dev.read(n, s, self.b)
        return {"WS": get("gWS", (HC, H)), "WD": get("gWD", (HC, H)),
                "AL": get("gAL", (NH, C)), "AR": get("gAR", (NH, C)),
                "GAM": get("gGAM", (C,)), "BET": get("gBET", (C,)),
                "BS": get("gBS", (C,)),
                "hg": get("DHG", (ng, H)), "hc": get("DHC", (nc, H))}

    def params(self):
        return {k: self.dev.read(k, v.shape, self.b)
                for k, v in self.init.items()}

    # ---- optimiser -----------------------------------------------------
    def apply(self, stat="stat"):
        """One Adam step over the seven parameters, signed like
        ``stagate_epoch.Epoch.apply``: ``self.t`` gives the bias correction,
        ``stat[2]`` scales the gradient, and the weight decay is folded into
        it inside core's kernel the way torch does it."""
        self.t += 1
        enc = self.dev.create_command_encoder()
        cp = self.dev.pass_(enc)
        _adam_step(self.dev, cp, self.b, self.pgrad, self.pshape,
                   self.t, self.lr, self.wd, stat)
        cp.end()
        self.dev.submit(enc)

    update = apply
