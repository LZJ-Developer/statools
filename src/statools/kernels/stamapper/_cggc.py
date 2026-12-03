"""``CGGCNet`` as one device-side forward/backward/Adam step."""
from statools.kernels.stamapper._dispatch import _adam_step
from statools.kernels.stamapper._embed import EmbedLayer
from statools.kernels.stamapper._gat import GATHead
from statools.kernels.stamapper._hidden import HiddenBlock


class CGGC:
    """``CGGCNet.forward`` (cggc.py:187-210) as one device-side step.

    One step is five calls: ``embed.forward``, ``hidden.forward`` (both
    applications), ``head.run`` (its forward and backward), then
    ``hidden.backward`` and ``embed.backward`` -- the two backwards upstream's
    autograd would run in reverse order.  The head reads the hidden block's
    last output by name
    (``GATHead.xg``/``xc``), so no tensor is copied between modules, and the
    head's ``DHG``/``DHC`` are registered under two aliases for the hidden
    block's backward to consume.

    ``edges`` maps a relation name to ``(src type, dst type, src, dst)``; it
    must contain ``express`` and ``self_loop_cell`` (the embed layer) and
    ``expressed_by`` (the head).  ``update`` steps every module's parameters
    with one encoder and one bias-correction clock, the shape
    ``stagate_epoch.Epoch.apply`` has, so a joint clip could be added where
    ``stat`` is read.
    """

    def __init__(self, dev, n_cell, n_gene, n_feat, H, heads, n_class, edges,
                 seed=0, eps=0.1, slope=0.05, lr=3e-4, wd=1e-2,
                 dropout_hidden=0.0, dropout_attn=0.0):
        self.dev = dev
        ex, sl, eb = edges["express"], edges["self_loop_cell"], \
            edges["expressed_by"]
        self.embed = EmbedLayer(dev, n_cell, n_gene, n_feat, H, ex[2:],
                                sl[2:], seed=seed, slope=slope, lr=lr, wd=wd,
                                dropout=dropout_hidden)
        self.hidden = HiddenBlock(dev, n_cell, n_gene, H, edges,
                                  seed=seed + 1, slope=slope, lr=lr, wd=wd,
                                  dropout=dropout_hidden)
        self.head = GATHead(dev, n_cell, n_gene, H, heads, n_class,
                            eb[2], eb[3], seed=seed + 2, eps=eps,
                            lr=lr, wd=wd, attn_dropout=dropout_attn)
        self.head.xg, self.head.xc = self.hidden.out_gene, self.hidden.out_cell
        # eval-mode forward: upstream's scoring calls ``model.train(False)``
        # (infer_for_nodes), so the scored logits drop no unit; training keeps
        # the masks. ``set_eval`` is the one switch; ``forward`` reads it.
        self.eval_mode = False
        # the head's input gradients, for the hidden block's backward
        dev.register({"sm_dh_gene": self.head.b["DHG"],
                      "sm_dh_cell": self.head.b["DHC"]})

    # ---- inputs --------------------------------------------------------
    def set_inputs(self, X, labels, weights):
        self.embed.set_input(X)
        self.head.set_labels(labels, weights)

    def set_rows(self, rows):
        """Which cells the loss is over this step; ``None`` is the whole graph."""
        self.head.set_rows(rows)

    # ---- the step ------------------------------------------------------
    def set_eval(self, flag=True):
        """Put all three layers in eval mode (dropout off), or back in train
        mode. Upstream scores in eval mode: ``infer_for_nodes`` calls
        ``model.train(False)`` before reading the logits."""
        self.eval_mode = bool(flag)
        self.embed.eval_mode = self.eval_mode
        self.hidden.eval_mode = self.eval_mode
        self.head.eval_mode = self.eval_mode

    def forward(self):
        """Forward through all three layers; the logits and the loss are the
        head's.  The head's backward is not run here."""
        self.embed.eval_mode = self.eval_mode
        self.hidden.eval_mode = self.eval_mode
        self.head.eval_mode = self.eval_mode
        self.embed.forward()
        self.hidden.forward()
        self.head.run(stop="forward")

    def run(self, update=True):
        """Forward, backward, and (by default) one Adam step per module."""
        self.embed.forward()
        self.hidden.forward()
        self.head.run()
        self.hidden.backward(dout_gene="sm_dh_gene", dout_cell="sm_dh_cell")
        self.embed.backward(dout_gene=self.hidden.din_gene,
                            dout_cell=self.hidden.din_cell)
        if update:
            self.update()

    step = run

    def update(self):
        enc = self.dev.create_command_encoder()
        cp = self.dev.pass_(enc)
        for m in (self.embed, self.hidden, self.head):
            m.t += 1
            _adam_step(self.dev, cp, m.b, m.pgrad, m.pshape,
                       m.t, m.lr, m.wd)
        cp.end()
        self.dev.submit(enc)

    # ---- readouts ------------------------------------------------------
    def loss(self):
        return self.head.loss()

    def logits(self):
        return self.head.logits()

    def tensors(self):
        out = {"e_" + k: v for k, v in self.embed.tensors().items()}
        out.update({"h_" + k: v for k, v in self.hidden.tensors().items()})
        out.update({"hd_" + k: v for k, v in self.head.tensors().items()})
        return out

    def grads(self):
        """Every parameter gradient plus both input gradients.  The keys are
        the modules' own (already prefixed) parameter names, with the head's
        under ``hd_``."""
        out = dict(self.embed.grads())
        out.update(self.hidden.grads())
        out.update({"hd_" + k: v for k, v in self.head.grads().items()})
        return out

    def params(self):
        out = dict(self.embed.params())
        out.update(self.hidden.params())
        out.update({"hd_" + k: v for k, v in self.head.params().items()})
        return out
