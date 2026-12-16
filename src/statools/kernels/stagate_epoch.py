"""One stagate epoch, fully resident on the GPU: no torch, no CUDA.

The model is the vendored four-layer attention autoencoder, float32::

    xp1  = x @ w1
    u    = (xp1 @ a1s)[src] + (xp1 @ a1d)[dst]
    att  = softmax over dst of exp(sigmoid(u))          (max-shifted)
    out1 = Wdst(att) @ xp1 ;  h1 = elu(out1) ;  z  = h1 @ w2
    out3 = Wdst(att) @ (z @ w3) ;  h3 = elu(out3) ;  rec = h3 @ w4
    loss = mse(rec, x)

An epoch is three submits -- forward, backward+clip, optimiser -- and no read
back: the clip factor the step needs is computed on the device into the buffer
the step reads. The only sync is the caller's, after the last epoch.

The optimiser half is split into ``reduce`` (loss mean, gradient norm, clip
factor) and ``apply`` (one Adam step scaled by that factor) so a *joint* step
can clip two models against one norm before either steps -- stacame's
``joint_train`` clips the concatenated parameter list, and two independent
``update`` calls would clip each model against its own. ``update`` is the two
of them back to back, which is what the single-model callers use.

A ``target`` gives the epoch a reconstruction of another width and an untied
fourth layer -- upstream's ``STACAME_Decoder``, whose input is a latent and
whose output is the wide matrix it decodes to.

``check_epoch.py`` is the acceptance test: every forward tensor and every
parameter gradient against the numpy reference in float64.
``tools/torch_diff_stacame.py`` covers both layer shapes against the vendored
classes themselves.
"""
import numpy as np

from statools.kernels.core import Device, Graph, U, fbits


class Epoch:
    def __init__(self, x, src, dst, H=512, L=30, seed=42, wd=1e-4, lr=1e-3,
                 max_norm=5.0, activation="sigmoid", dev=None, target=None):
        self.dev = Device() if dev is None else dev
        self.n, self.G = x.shape
        self.H, self.L, self.e = H, L, int(src.size)
        # ``target`` switches the fourth layer from "w1 transposed" to a free
        # matrix of its own, so the reconstruction can have a width of its own.
        # Upstream has both shapes: `STACAME` (the encoder used for the
        # pretrain and for the auxiliary view) ties w4 = w1.T, while
        # `STACAME_Decoder` (the joint model) takes the 30-d latent in and
        # gives back merge_X, with conv4 left free -- `STACAME.py:116-140`
        # ties conv3 to conv2 and nothing else.
        self.tied = target is None
        self.Gout = self.G if self.tied else int(target.shape[1])
        self.tname = "x" if self.tied else "tgt"
        # the fourth layer's name: with a target it is conv4's own matrix. The
        # tied case reads *w1's storage*, and must name w1 -- there is no w4
        # buffer, and on a device that already holds another model's "w4" the
        # name would silently resolve to that one.
        self.w4name = "w1" if self.tied else "w4"
        self.wd, self.lr, self.max_norm = wd, lr, max_norm
        # 0 = sigmoid on the score (stagate and three siblings),
        # 1 = leaky_relu(0.2) (stamarker, stax, stamo, stamapper)
        self.act = 1 if activation == "leaky" else 0
        # partial count for the two reductions: 16 workgroups over 10.9M
        # elements left the card idle and cost 3.96 ms -- more than both big
        # matrix products together
        self.W = 4096
        self.graph = Graph(self.dev, src, dst, self.n)
        self.g = self.graph.b
        self._mk_tensors(x, target)
        self._init_params(seed)
        self.t = 0

    def _mk_tensors(self, x, target):
        n, H, L, e, Go = self.n, self.H, self.L, self.e, self.Gout
        self.b = {
            "x": self.dev.up(x.astype(np.float32)), "drec": self.dev.buf((n, Go)),
            "xp1": self.dev.buf((n, H)), "out1": self.dev.buf((n, H)), "h1": self.dev.buf((n, H)),
            "z": self.dev.buf((n, L)), "xp3": self.dev.buf((n, H)),
            "out3": self.dev.buf((n, H)), "h3": self.dev.buf((n, H)), "rec": self.dev.buf((n, Go)),
            "dh3": self.dev.buf((n, H)), "dh1": self.dev.buf((n, H)), "dzin": self.dev.buf((n, L)),
            "du_s": self.dev.buf(n), "du_d": self.dev.buf(n),
            "s": self.dev.buf(e), "ex": self.dev.buf(e), "den": self.dev.buf(n),
            "mx": self.dev.buf(n), "att": self.dev.buf(e),
            "datt": self.dev.buf(e), "dus": self.dev.buf(n), "dud": self.dev.buf(n),
            "dden": self.dev.buf(n), "du": self.dev.buf(e), "dxp": self.dev.buf((n, H)),
            "stat": self.dev.buf(4),
            "ploss": self.dev.buf(self.W),
        }
        if not self.tied:
            self.b["tgt"] = self.dev.up(np.ascontiguousarray(target, np.float32))

    def _init_params(self, seed):
        rng = np.random.RandomState(seed)
        G, H, L = self.G, self.H, self.L

        def xav(shape):
            return (rng.randn(*shape) * (1.414 * np.sqrt(2.0 / (shape[0] + shape[1])))
                    ).astype(np.float32)
        w1, w2 = xav((G, H)), xav((H, L))
        # Upstream draws the attention vector with xavier_normal_(gain=1.414)
        # on a (1, heads, H) tensor: std = 1.414 * sqrt(2 / (H + H)) = 1.414/sqrt(H),
        # i.e. 0.0625 at H=512, not 1.414. At 1.414 the full-graph attention at
        # inference is a near-hard argmax (u_std 65.6, entropy 0.06 bits against
        # the golden checkpoint's 2.29 and 1.95) and the encoder lands in another
        # basin: stamarker's member ARI against the golden consensus was 0.35.
        att = 1.414 * np.sqrt(2.0 / (H + H))
        a1s = (rng.randn(H) * att).astype(np.float32)
        a1d = (rng.randn(H) * att).astype(np.float32)
        self.pinit = {"w1": w1, "a1s": a1s, "a1d": a1d, "w2": w2}
        self.shape = {"w1": (G, H), "a1s": (H,), "a1d": (H,), "w2": (H, L)}
        if not self.tied:
            self.pinit["w4"] = xav((self.Gout, H))
            self.shape["w4"] = (self.Gout, H)
        self.p = {k: self.dev.up(v) for k, v in self.pinit.items()}
        # w4 = w1.T and w3 = w2.T share storage, as upstream's transposed views
        # do. The two gradient tensors live in the storage layout (G,H) and
        # (H,L) so one contiguous optimiser update serves both. With a
        # ``target`` w4 is conv4's own matrix -- upstream leaves it untied --
        # and gets its own storage, moments and update.
        self.grad = {"g_w1": self.dev.buf((G, H)),
                     "g_w4": self.dev.buf((self.Gout, H)),
                     "g_w2": self.dev.buf((H, L)), "g_w3": self.dev.buf((H, L)),
                     "g_a1s": self.dev.buf(H), "g_a1d": self.dev.buf(H)}
        self.mom = {k: (self.dev.buf(v), self.dev.buf(v)) for k, v in self.grad_shape().items()}
        self.part = {k: self.dev.buf(self.W) for k in
                     ("g_w1", "g_w4", "g_w2", "g_w3", "g_a1s", "g_a1d")}
        # one flat name space for bind-group lookup
        self.named = dict(self.p)
        for k, (m, v) in self.mom.items():
            self.named[f"m_{k}"], self.named[f"v_{k}"] = m, v
        for k, b in self.part.items():
            self.named[f"part_{k}"] = b
        self.bind()

    def bind(self):
        """Point the device's flat name space at this model's buffers.

        The device has one name space, so two models on one device (stacame's
        joint step) cannot both stay registered -- the second would answer to
        the first's ``w1``. Every pass below therefore binds itself first: a
        dispatch resolves names when its encoder records it, and the bind group
        is cached by buffer id, so a later bind does not disturb a command
        buffer already built.

        Forgetting a bind is silent, which is why it is not left to the caller:
        the other model's buffers answer, the numbers stay plausible, and only
        a diff test notices. That is how stacame's first joint step read both
        models' gradient norms off one model's partials.
        """
        self.dev.register(self.g, self.b, self.grad, self.named)

    def input_grad(self, dz):
        """Saliency: the gradient of a scalar with respect to ``x``, given its
        gradient at the embedding.

        stamarker backprops the selected class score to the expression matrix
        this way. It runs the encoder only -- the decoder is not on that path --
        and reuses the activations the forward left in place rather than
        recomputing them, so this is the same derivative the training step uses.
        """
        n, G, H, e = self.n, self.G, self.H, self.e
        dev = self.dev.dev
        g, s = self.dev.grid(n * H)
        b = self.b
        if "dz" not in b:
            b["dz"] = self.dev.buf((n, self.L))
            b["dx"] = self.dev.buf((n, G))
            self.dev.register(b)
        dev.queue.write_buffer(b["dz"], 0,
                               np.ascontiguousarray(dz.astype(np.float32)).tobytes())
        enc = dev.create_command_encoder()
        enc.clear_buffer(b["datt"], 0, e * 4)
        cp = self.dev.pass_(enc)
        self.dev.gemm(cp, "dz", "w2", "dh1", n, H, self.L, A=(self.L, 1), B=(1, self.L))
        self.dev.dispatch(cp, "elug", ["out1", "h1", "dh1"], U(n * H, 0, s), g)
        self.dev.dispatch(cp, "datt", ["dh1", "xp1", "src", "dst", "datt"],
                          U(e, H), (e + 63) // 64)
        self.dev.dispatch(cp, "dxs", ["att", "dh1", "ss", "es", "idx", "dst_s", "dxp"],
                          U(n, H), n)
        self.dev.dispatch(cp, "dden", ["datt", "att", "den", "dst", "sd", "ed", "dden"],
                          U(n), n)
        self.dev.dispatch(cp, "dukv", ["datt", "den", "dden", "ex", "s", "dst", "du"],
                          U(e, self.act), (e + 63) // 64)
        self.dev.dispatch(cp, "gsum", ["du", "sd", "ed", "idx", "dud"], U(n, 0, 0), n)
        self.dev.dispatch(cp, "gsum", ["du", "ss", "es", "idx", "dus"], U(n, 1, 0), n)
        self.dev.dispatch(cp, "rank1", ["dus", "a1s", "dxp"], U(n, H), n)
        self.dev.dispatch(cp, "rank1", ["dud", "a1d", "dxp"], U(n, H), n)
        self.dev.gemm(cp, "dxp", "w1", "dx", n, G, H, A=(H, 1), B=(1, H))
        cp.end()
        self.dev.submit(enc)
        return self.dev.read("dx", (n, G))

    def grad_shape(self):
        return {"g_w1": (self.G, self.H), "g_w4": (self.Gout, self.H),
                "g_w2": (self.H, self.L), "g_w3": (self.H, self.L),
                "g_a1s": (self.H,), "g_a1d": (self.H,)}

    # ---- the epoch ----------------------------------------------------
    def epoch(self, update=True, stop="all", dz_extra=None):
        """One epoch. ``dz_extra`` adds a gradient on the embedding -- the hook
        staligner's triplet term uses -- and joins the reconstruction's before
        the encoder is differentiated, so there is one backward, not two."""
        self.forward()
        if stop == "forward":
            return
        self.backward(dz_extra=dz_extra)
        if stop == "backward":
            return
        self.update()

    def forward(self, *, encoder_only=False):
        """Stop after z for saliency. Full backward needs the decoder too."""
        self.bind()
        n, G, H, L, e, dev = self.n, self.G, self.H, self.L, self.e, self.dev.dev
        Go = self.Gout
        g, s = self.dev.grid(n * H)   # the elementwise kernels stride

        # -- forward: one pass, one submit ------------------------------
        enc = dev.create_command_encoder()
        cp = self.dev.pass_(enc)
        self.dev.gemm(cp, "x", "w1", "xp1", n, H, G, A=(G, 1), B=(H, 1))
        self.dev.gemm(cp, "xp1", "a1s", "du_s", n, 1, H, A=(H, 1), B=(1, 1))
        self.dev.gemm(cp, "xp1", "a1d", "du_d", n, 1, H, A=(H, 1), B=(1, 1))
        self.dev.dispatch(cp, "score", ["du_s", "du_d", "src", "dst", "s"], U(e, self.act), (e + 63) // 64)
        self.dev.dispatch(cp, "mx", ["s", "sd", "ed", "mx"], U(n), n)
        self.dev.dispatch(cp, "exp", ["s", "mx", "dst", "ex"], U(e), (e + 63) // 64)
        self.dev.dispatch(cp, "gsum", ["ex", "sd", "ed", "idx", "den"], U(n, 0, 0), n)
        self.dev.dispatch(cp, "att", ["ex", "den", "dst", "att"], U(e), (e + 63) // 64)
        self.dev.dispatch(cp, "msg", ["att", "xp1", "src", "sd", "ed", "out1"], U(n, H), n)
        self.dev.dispatch(cp, "elu", ["out1", "h1"], U(n * H, 0, s), g)
        self.dev.gemm(cp, "h1", "w2", "z", n, L, H, A=(H, 1), B=(L, 1))
        if not encoder_only:
            self.dev.gemm(cp, "z", "w2", "xp3", n, H, L, A=(L, 1), B=(1, L))   # z @ w3, w3 = w2.T
            self.dev.dispatch(cp, "msg", ["att", "xp3", "src", "sd", "ed", "out3"], U(n, H), n)
            self.dev.dispatch(cp, "elu", ["out3", "h3"], U(n * H, 0, s), g)
            self.dev.gemm(cp, "h3", self.w4name, "rec", n, Go, H, A=(H, 1), B=(1, H))
            size = n * Go
            self.dev.dispatch(cp, "mse", ["rec", self.tname, "drec", "ploss"],
                           U(size, fbits(2.0 / size), self.W * 64), self.W)
        cp.end()
        dev.queue.submit([enc.finish()])

    def backward(self, dz_extra=None):
        self.bind()
        # -- backward + clip: one pass, one submit ----------------------
        n, G, H, L, e, dev = self.n, self.G, self.H, self.L, self.e, self.dev.dev
        Go = self.Gout
        g, s = self.dev.grid(n * H)   # the elementwise kernels stride
        enc = dev.create_command_encoder()
        for k in ("g_w1", "g_w4", "g_w2", "g_w3", "g_a1s", "g_a1d"):
            enc.clear_buffer(self.grad[k], 0, int(np.prod(self.grad_shape()[k])) * 4)
        enc.clear_buffer(self.b["datt"], 0, e * 4)
        cp = self.dev.pass_(enc)
        # dw4 in w4's layout: (Gout,H) = drec.T @ h3
        self.dev.gemm(cp, "drec", "h3", "g_w4", Go, H, n, A=(1, Go), B=(H, 1), acc=1)
        self.dev.gemm(cp, "drec", self.w4name, "dh3", n, H, Go, A=(Go, 1), B=(H, 1))
        self.dev.dispatch(cp, "elug", ["out3", "h3", "dh3"], U(n * H, 0, s), g)
        self.dev.dispatch(cp, "datt", ["dh3", "xp3", "src", "dst", "datt"],
                       U(e, H), (e + 63) // 64)
        self.dev.dispatch(cp, "dxs", ["att", "dh3", "ss", "es", "idx", "dst_s", "dxp"],
                       U(n, H), n)
        # dw3 in w2's layout: (H,L) = dxp.T @ z
        self.dev.tn_grad(cp, "dxp", "z", "g_w3", H, L, n, ordered=True)
        self.dev.gemm(cp, "dxp", "w2", "dzin", n, L, H, A=(H, 1), B=(L, 1))   # dxp @ w3.T
        if dz_extra is not None:
            # an objective that lives on the embedding adds here, once, so the
            # encoder sees the sum of both gradients
            gv, sv = self.dev.grid(n * L)
            self.dev.dispatch(cp, "vadd", ["dzin", dz_extra],
                              U(n * L, 0, sv), gv)
        self.dev.tn_grad(cp, "h1", "dzin", "g_w2", H, L, n, ordered=True)  # dw2 = h1.T @ dzin
        self.dev.gemm(cp, "dzin", "w2", "dh1", n, H, L, A=(L, 1), B=(1, L))   # dh1 = dzin @ w2.T
        self.dev.dispatch(cp, "elug", ["out1", "h1", "dh1"], U(n * H, 0, s), g)
        self.dev.dispatch(cp, "datt", ["dh1", "xp1", "src", "dst", "datt"],
                       U(e, H), (e + 63) // 64)
        self.dev.dispatch(cp, "dxs", ["att", "dh1", "ss", "es", "idx", "dst_s", "dxp"],
                       U(n, H), n)
        # attention backward: both contributions are in datt by now, so the
        # destination normaliser is differentiated exactly once
        self.dev.dispatch(cp, "dden", ["datt", "att", "den", "dst", "sd", "ed", "dden"],
                       U(n), n)
        self.dev.dispatch(cp, "dukv", ["datt", "den", "dden", "ex", "s", "dst", "du"],
                       U(e, self.act), (e + 63) // 64)
        self.dev.dispatch(cp, "gsum", ["du", "sd", "ed", "idx", "dud"], U(n, 0, 0), n)
        self.dev.dispatch(cp, "gsum", ["du", "ss", "es", "idx", "dus"], U(n, 1, 0), n)
        self.dev.tn_grad(cp, "xp1", "dus", "g_a1s", H, 1, n, ordered=True)
        self.dev.tn_grad(cp, "xp1", "dud", "g_a1d", H, 1, n, ordered=True)
        self.dev.dispatch(cp, "rank1", ["dus", "a1s", "dxp"], U(n, H), n)
        self.dev.dispatch(cp, "rank1", ["dud", "a1d", "dxp"], U(n, H), n)
        self.dev.gemm(cp, "x", "dxp", "g_w1", G, H, n, A=(1, G), B=(H, 1), acc=1)
        for k in ("g_w1", "g_w4", "g_w2", "g_w3", "g_a1s", "g_a1d"):
            self.dev.dispatch(cp, "sq", [k, f"part_{k}"],
                           U(int(np.prod(self.grad_shape()[k])), 0, self.W * 64), self.W)
        cp.end()
        dev.queue.submit([enc.finish()])

    def load_state(self, other):
        """Take another epoch's parameters and Adam moments.

        Upstream builds the pretrain model once -- ``if species_order == 0`` in
        ``STACAME_trainer.py:292-301`` -- and re-uses it, optimiser included,
        for every species after the first. So a two-species pretrain is one
        network trained twice, not two networks. Host round trip, once per
        species.
        """
        assert self.shape == other.shape, (self.shape, other.shape)
        for k, buf in self.p.items():
            v = other.dev.read(k, other.shape[k], other.p)
            self.dev.queue.write_buffer(buf, 0, v.tobytes())
        for k, (m, v) in self.mom.items():
            shape = self.grad_shape()[k]
            self.dev.queue.write_buffer(
                m, 0, other.dev.read("m_" + k, shape, other.named).tobytes())
            self.dev.queue.write_buffer(
                v, 0, other.dev.read("v_" + k, shape, other.named).tobytes())
        self.t = other.t

    def loss(self):
        """The reconstruction mean ``reduce`` last wrote."""
        return float(self.dev.read("stat", (4,), self.b)[0])

    def update(self, stat="stat"):
        self.reduce(stat)
        self.apply(stat)

    def reduce(self, stat="stat"):
        """Loss mean, gradient norm and clip factor into the buffer ``stat``.

        Split out of ``update`` so a joint step can clip several models
        against one norm (core's jstat joins two of these) and still step
        each model exactly once.
        """
        self.bind()
        n = self.n
        dev = self.dev.dev
        # -- statistics, then the step: the clip factor never leaves the GPU
        enc = dev.create_command_encoder()
        cp = self.dev.pass_(enc)
        self.dev.dispatch(cp, "final",
                       ["ploss", "part_g_w1", "part_g_w4", "part_g_w2",
                        "part_g_w3", "part_g_a1s", "part_g_a1d", stat],
                       U(n * self.Gout, fbits(self.max_norm), self.W), 1)
        cp.end()
        dev.queue.submit([enc.finish()])

    def apply(self, stat="stat"):
        self.bind()
        self.t += 1
        c1, c2 = 1 - 0.9 ** self.t, 1 - 0.999 ** self.t
        dev = self.dev.dev
        # w4 and w3 share w1's and w2's storage, so each tied pair gets two
        # updates on the same buffer, each with its own moments -- which is
        # what upstream's transposed views do to a torch optimiser.
        enc = dev.create_command_encoder()
        cp = self.dev.pass_(enc)
        w4 = "w1" if self.tied else "w4"
        for gname, pname in (("g_w1", "w1"), ("g_w4", w4), ("g_w2", "w2"),
                             ("g_w3", "w2"), ("g_a1s", "a1s"), ("g_a1d", "a1d")):
            ln = int(np.prod(self.grad_shape()[gname]))
            self.dev.dispatch(cp, "adam",
                           [pname, f"m_{gname}", f"v_{gname}", gname, stat],
                           U(ln, fbits(self.lr), fbits(self.wd), fbits(c1), fbits(c2)),
                           (ln + 63) // 64)
        cp.end()
        dev.queue.submit([enc.finish()])
