"""stax: a VAE over one full-batch spatial graph, with batch norm in the decoder.

Vendored model (``STAX/STA/model/{graph,layer,model}.py``), float32::

    xp1 = x @ W1                     one attention head
    h1  = GAT(xp1)                   + bias
    h2  = mean_h GAT_h(h1 @ W2_h) + h1         two heads, residual
    mu  = mean_h GAT_h(h2 @ Wm_h)
    mv  = mean_h GAT_h(h2 @ Wv_h) ;  var = exp(mv)
    z   = mu + sqrt(var) * eps
    o   = mean_h GAT_h(z @ Wd_h) ; BN(o) ; leaky(0.01)(o)
    pre = GAT(t @ Wo) ;  rec = relu(pre)
    loss = alpha*mse(rec, x) + beta*KL(N(mu, var) || N(0, 1))

Three things the vendored model does that a port can silently lose:

* the attention score is ``leaky_relu(0.2)`` -- dgl's GATConv default -- not
  the sigmoid stagate uses, so ``score`` runs with ``b = 1``;
* ``mean(-2)`` is a mean **over heads**, and every head is a full GAT pass with
  its own weights. The port keeps no (nodes, heads, out) tensor: heads are
  separate passes over the same graph, summed with a scale. Every kernel is one
  stagate already uses, plus the batch-norm, activation and posterior
  primitives -- which stage and stalocator need as well;
* the KL term is differentiated into the same two surfaces the sampling path
  uses (``mu`` and ``log var``) in a single kernel, so one backward covers the
  reconstruction and the regulariser.

``check_stax.py`` is the acceptance test: the forward tensors and every
parameter gradient against a float64 reference written from these formulae.
"""
import numpy as np

from statools.kernels.core import Device, Graph, U, fbits

# (tag, input buffer) -> output width, built in __init__ from the dimensions
LAYERS = ("e1", "e2", "m", "v", "d", "o")


class Stax:
    def __init__(self, x, src, dst, h=16, multiple=8, heads=2, seed=42,
                 lr=1e-3, wd=5e-4, max_norm=10.0, alpha=1.0, beta=1.0,
                 n_epoch=None):
        self.dev = Device()
        self.n, self.F = map(int, x.shape)
        self.e = int(np.asarray(src).size)
        self.HL, self.D, self.NH = int(h), int(h * multiple), int(heads)
        self.lr, self.wd, self.max_norm = lr, wd, max_norm
        self.alpha, self.beta = alpha, beta
        self.n_epoch = n_epoch
        self.graph = Graph(self.dev, src, dst, self.n)
        self.W = 4096
        self.t = 0
        rng = np.random.RandomState(seed)
        # The vendored loop draws the sampling noise from torch's ambient RNG,
        # a fresh array per forward. A resident array is what a one-step diff
        # needs (both sides must see the same draw), but training with it is a
        # different model: the encoder can spend its capacity cancelling one
        # fixed noise field instead of modelling the posterior. So the default
        # is upstream's fresh draw, drawn here from its own stream (the init
        # stream must not shift), and `forward(eps=...)` pins a draw for the
        # diffs.
        self.nrng = np.random.RandomState(seed + 1)
        self.eps_np = rng.randn(self.n, self.HL).astype(np.float32)

        # (tag, input buffer, input dim, output dim), one entry per attention
        # head, in the order the mean sums them.
        F, D, HL, NH = self.F, self.D, self.HL, self.NH
        self.plan = [("e1", "x", F, D)]
        self.plan += [(f"e2_{i}", "h1", D, D) for i in range(NH)]
        self.plan += [(f"m_{i}", "h2", D, HL) for i in range(NH)]
        self.plan += [(f"v_{i}", "h2", D, HL) for i in range(NH)]
        self.plan += [(f"d_{i}", "z", HL, D) for i in range(NH)]
        self.plan += [("o", "t", D, F)]

        n = self.n
        self.b = {
            "x": self.dev.up(x.astype(np.float32)),
            "eps": self.dev.up(self.eps_np),
            "h1": self.dev.buf((n, D)), "h2": self.dev.buf((n, D)),
            "mu": self.dev.buf((n, HL)), "mv": self.dev.buf((n, HL)),
            "var": self.dev.buf((n, HL)), "z": self.dev.buf((n, HL)),
            "bn_x": self.dev.buf((n, D)), "xh": self.dev.buf((n, D)),
            "bn_y": self.dev.buf((n, D)), "t": self.dev.buf((n, D)),
            "bnstat": self.dev.buf(2 * D),
            "pre": self.dev.buf((n, F)), "rec": self.dev.buf((n, F)),
            "drec": self.dev.buf((n, F)), "dt": self.dev.buf((n, D)),
            "dmu": self.dev.buf((n, HL)), "dmv": self.dev.buf((n, HL)),
            "dz": self.dev.buf((n, HL)),
            "dh2": self.dev.buf((n, D)), "dh1": self.dev.buf((n, D)),
            "ploss": self.dev.buf(self.W), "stat": self.dev.buf(8),
        }
        self.named = {"gamma": self.dev.up(np.ones(D, np.float32)),
                      "beta": self.dev.up(np.zeros(D, np.float32)),
                      "g_gamma": self.dev.buf(D), "g_beta": self.dev.buf(D),
                      "part_gamma": self.dev.buf(self.W),
                      "part_beta": self.dev.buf(self.W),
                      "m_gamma": self.dev.buf(D), "v_gamma": self.dev.buf(D),
                      "m_beta": self.dev.buf(D), "v_beta": self.dev.buf(D)}
        self.named.update({f"comb{i}": self.dev.buf(self.W) for i in range(6)})
        self.init = {"gamma": np.ones(D, np.float32),
                     "beta": np.zeros(D, np.float32)}
        self.shape = {"gamma": (D,), "beta": (D,)}
        self.layers, self.grads = {}, {}
        for tag, xin, k, w in self.plan:
            self._mk_layer(tag, xin, k, w, rng)
        self.dev.register(self.b, self.graph.b, self.named)
        # Preserve the order of additions into the six norm accumulators.
        self.norm_plan = []
        for tag in [t for t, *_ in self.plan] + [""]:
            prefix = f"{tag}_" if tag else ""
            for name in (("W", "al", "ar", "b") if tag else ("gamma", "beta")):
                size = int(np.prod(self.shape[prefix + name]))
                live = min(self.W, (size + 63) // 64)
                self.norm_plan.append((prefix + "g_" + name, prefix + "part_" + name,
                                       size, live))

    # ---- construction -------------------------------------------------
    def _mk_layer(self, tag, xin, k, w, rng):
        """One attention head: its weights, activations and gradient buffers."""
        dev, n, e = self.dev, self.n, self.e
        # dgl initialises `fc.weight` (out, in) and `attn_l/attn_r` (1, heads,
        # out) with xavier_normal(gain=sqrt(2)); a zero bias.
        std = np.sqrt(2.0) * np.sqrt(2.0 / (k + w))
        g = np.sqrt(2.0) * np.sqrt(2.0 / (2 * w))
        W = (rng.randn(k, w) * std).astype(np.float32)
        al = (rng.randn(w) * g).astype(np.float32)
        ar = (rng.randn(w) * g).astype(np.float32)
        bias = np.zeros(w, np.float32)
        self.init.update({f"{tag}_W": W, f"{tag}_al": al, f"{tag}_ar": ar,
                          f"{tag}_b": bias})
        self.shape.update({f"{tag}_W": (k, w), f"{tag}_al": (w,),
                           f"{tag}_ar": (w,), f"{tag}_b": (w,)})
        self.layers[tag] = {
            "W": dev.up(W), "al": dev.up(al), "ar": dev.up(ar),
            "b": dev.up(bias),
            "xp": dev.buf((n, w)), "el": dev.buf(n), "er": dev.buf(n),
            "s": dev.buf(e), "mx": dev.buf(n), "ex": dev.buf(e),
            "den": dev.buf(n), "att": dev.buf(e), "out": dev.buf((n, w)),
            "dout": dev.buf((n, w)),
            "xin": xin, "k": k, "w": w,
        }
        self.grads[tag] = {
            "g_W": dev.buf((k, w)), "g_al": dev.buf(w), "g_ar": dev.buf(w),
            "g_b": dev.buf(w),
            "datt": dev.buf(e), "dxp": dev.buf((n, w)), "dden": dev.buf(n),
            "du": dev.buf(e), "dus": dev.buf(n), "dud": dev.buf(n),
            "m_W": dev.buf((k, w)), "v_W": dev.buf((k, w)),
            "m_al": dev.buf(w), "v_al": dev.buf(w),
            "m_ar": dev.buf(w), "v_ar": dev.buf(w),
            "m_b": dev.buf(w), "v_b": dev.buf(w),
        }
        # one partial buffer per gradient: the reduction overwrites its output
        self.grads[tag].update({f"part_{p}": dev.buf(self.W)
                                for p in ("W", "al", "ar", "b")})
        for kk, v in self.layers[tag].items():
            if not isinstance(v, (str, int)):
                self.named[f"{tag}_{kk}"] = v
        for kk, v in self.grads[tag].items():
            self.named[f"{tag}_{kk}"] = v

    # ---- one attention pass ------------------------------------------
    def _gat(self, cp, tag, out=None):
        """xp = xin @ W ; attention over dst ; out = sum(att*xp) + bias."""
        L = self.layers[tag]
        n, e = self.n, self.e
        k, d = L["k"], L["w"]
        o = out or f"{tag}_out"
        dev = self.dev
        dev.gemm(cp, L["xin"], f"{tag}_W", f"{tag}_xp", n, d, k,
                 A=(k, 1), B=(d, 1))
        dev.gemm(cp, f"{tag}_xp", f"{tag}_al", f"{tag}_el", n, 1, d,
                 A=(d, 1), B=(1, 1))
        dev.gemm(cp, f"{tag}_xp", f"{tag}_ar", f"{tag}_er", n, 1, d,
                 A=(d, 1), B=(1, 1))
        dev.dispatch(cp, "score", [f"{tag}_el", f"{tag}_er", "src", "dst",
                                   f"{tag}_s"], U(e, 1), (e + 63) // 64)
        dev.dispatch(cp, "mx", [f"{tag}_s", "sd", "ed", f"{tag}_mx"], U(n), n)
        dev.dispatch(cp, "exp", [f"{tag}_s", f"{tag}_mx", "dst", f"{tag}_ex"],
                     U(e), (e + 63) // 64)
        dev.dispatch(cp, "gsum", [f"{tag}_ex", "sd", "ed", "idx", f"{tag}_den"],
                     U(n, 0, 0), n)
        dev.dispatch(cp, "att", [f"{tag}_ex", f"{tag}_den", "dst", f"{tag}_att"],
                     U(e), (e + 63) // 64)
        dev.dispatch(cp, "msg", [f"{tag}_att", f"{tag}_xp", "src", "sd", "ed", o],
                     U(n, d), n)
        gb, sb = dev.grid(n * d)
        dev.dispatch(cp, "bias", [f"{tag}_b", o], U(n * d, d, sb), gb)

    def _gat_back(self, cp, tag, dout=None, dxin=None):
        """Backward of one attention pass; ``dxin`` accumulates the input grad."""
        n, e = self.n, self.e
        L = self.layers[tag]
        k, d = L["k"], L["w"]
        dev = self.dev
        g = dout or f"{tag}_dout"
        dev.dispatch(cp, "datt", [g, f"{tag}_xp", "src", "dst", f"{tag}_datt"],
                     U(e, d), (e + 63) // 64)
        dev.dispatch(cp, "dxs", [f"{tag}_att", g, "ss", "es", "idx", "dst_s",
                                 f"{tag}_dxp"], U(n, d), n)
        dev.dispatch(cp, "dden", [f"{tag}_datt", f"{tag}_att", f"{tag}_den",
                                  "dst", "sd", "ed", f"{tag}_dden"], U(n), n)
        dev.dispatch(cp, "dukv", [f"{tag}_datt", f"{tag}_den", f"{tag}_dden",
                                  f"{tag}_ex", f"{tag}_s", "dst", f"{tag}_du"],
                     U(e, 1), (e + 63) // 64)
        dev.dispatch(cp, "gsum", [f"{tag}_du", "sd", "ed", "idx", f"{tag}_dud"],
                     U(n, 0, 0), n)
        dev.dispatch(cp, "gsum", [f"{tag}_du", "ss", "es", "idx", f"{tag}_dus"],
                     U(n, 1, 0), n)
        dev.gemm(cp, f"{tag}_xp", f"{tag}_dus", f"{tag}_g_al", d, 1, n,
                 A=(1, d), B=(1, 1), acc=1)
        dev.gemm(cp, f"{tag}_xp", f"{tag}_dud", f"{tag}_g_ar", d, 1, n,
                 A=(1, d), B=(1, 1), acc=1)
        dev.dispatch(cp, "rank1", [f"{tag}_dus", f"{tag}_al", f"{tag}_dxp"],
                     U(n, d), n)
        dev.dispatch(cp, "rank1", [f"{tag}_dud", f"{tag}_ar", f"{tag}_dxp"],
                     U(n, d), n)
        dev.dispatch(cp, "colsum", [g, f"{tag}_g_b"], U(n, d), d)
        dev.gemm(cp, L["xin"], f"{tag}_dxp", f"{tag}_g_W", k, d, n,
                 A=(1, k), B=(d, 1), acc=1)
        if dxin is not None:
            dev.gemm(cp, f"{tag}_dxp", f"{tag}_W", dxin, n, k, d,
                     A=(d, 1), B=(1, d), acc=1)

    def _mean(self, cp, dst, srcs, w, scale):
        """dst = scale * sum(srcs) -- the mean over heads, on the device."""
        ln = self.n * w
        dev = self.dev
        gb, sb = dev.grid(ln)
        dev.dispatch(cp, "scale", [srcs[0], dst],
                     U(ln, fbits(scale), fbits(0.0), sb), gb)
        for s in srcs[1:]:
            dev.dispatch(cp, "scale", [s, dst],
                         U(ln, fbits(scale), fbits(1.0), sb), gb)

    def _head_grad(self, cp, src, dst, scale):
        """dst = scale * src, the per-head share of an upstream gradient."""
        ln = self.n * self.layers[dst.rsplit("_dout", 1)[0]]["w"]
        gb, sb = self.dev.grid(ln)
        self.dev.dispatch(cp, "scale", [src, dst],
                          U(ln, fbits(scale), fbits(0.0), sb), gb)

    # ---- the epoch ----------------------------------------------------
    def _clear(self, enc):
        # Every surface a gemm accumulates into with acc=1 has to start at
        # zero, or the previous step's gradient is still in it. That is obvious
        # for parameter gradients and easy to miss for activation gradients
        # that are summed into rather than overwritten: `dt` takes the decoder
        # head's input gradient, `dz` the two decoder heads' and `dh2` the two
        # mean and the two variance heads'. Left out, the gradient doubles on
        # the second step and the KL runs away -- invisible to a one-step diff,
        # which starts on zeros. (`dh1` and each layer's `dxp` are refilled by
        # an overwriting kernel first, so they need no clear.)
        for tag in self.grads:
            g = self.grads[tag]
            for name in ("g_W", "g_al", "g_ar", "g_b"):
                ln = int(np.prod(self.shape[f"{tag}_{name[2:]}"]))
                enc.clear_buffer(g[name], 0, ln * 4)
            enc.clear_buffer(g["datt"], 0, self.e * 4)
        enc.clear_buffer(self.b["dt"], 0, self.n * self.D * 4)
        enc.clear_buffer(self.b["dz"], 0, self.n * self.HL * 4)
        enc.clear_buffer(self.b["dh2"], 0, self.n * self.D * 4)
        enc.clear_buffer(self.named["g_gamma"], 0, self.D * 4)
        enc.clear_buffer(self.named["g_beta"], 0, self.D * 4)

    def forward(self, eps=None):
        dev = self.dev
        n, F, D, HL, NH = self.n, self.F, self.D, self.HL, self.NH
        # upstream reparameterises with a fresh draw every forward; `eps` pins
        # one so a diff can compare the same step on both sides
        if eps is None:
            eps = self.nrng.randn(n, HL).astype(np.float32)
        eps = np.ascontiguousarray(eps, np.float32)
        self.eps_np = eps
        dev.queue.write_buffer(self.b["eps"], 0, eps.tobytes())
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        self._gat(cp, "e1", out="h1")
        for i in range(NH):
            self._gat(cp, f"e2_{i}")
        self._mean(cp, "h2", [f"e2_{i}_out" for i in range(NH)], D, 1.0 / NH)
        dev.dispatch(cp, "vadd", ["h2", "h1"],
                     U(n * D, 0, ((n * D + 63) // 64) * 64),
                     (n * D + 63) // 64)
        for i in range(NH):
            self._gat(cp, f"m_{i}")
        self._mean(cp, "mu", [f"m_{i}_out" for i in range(NH)], HL, 1.0 / NH)
        for i in range(NH):
            self._gat(cp, f"v_{i}")
        self._mean(cp, "mv", [f"v_{i}_out" for i in range(NH)], HL, 1.0 / NH)
        gv, sv = dev.grid(n * HL)
        dev.dispatch(cp, "act", ["mv", "var"], U(n * HL, 3, sv), gv)
        dev.dispatch(cp, "reparam", ["mu", "var", "eps", "z"], U(n * HL),
                     (n * HL + 63) // 64)
        for i in range(NH):
            self._gat(cp, f"d_{i}")
        self._mean(cp, "bn_x", [f"d_{i}_out" for i in range(NH)], D, 1.0 / NH)
        dev.dispatch(cp, "bnstats", ["bn_x", "gamma", "beta", "xh", "bn_y",
                                     "bnstat"], U(n, D), D)
        gat_, sat = dev.grid(n * D)
        dev.dispatch(cp, "act", ["bn_y", "t"], U(n * D, 1, sat), gat_)
        self._gat(cp, "o", out="pre")
        gr_, sr = dev.grid(n * F)
        dev.dispatch(cp, "act", ["pre", "rec"], U(n * F, 0, sr), gr_)
        cp.end()
        dev.submit(enc)

    def step(self, update=True, stop="all", eps=None):
        self.forward(eps)
        if stop == "forward":
            return
        self.backward()
        if stop == "backward":
            return
        if update:
            self.update()

    def backward(self):
        dev = self.dev
        n, F, D, HL, NH = self.n, self.F, self.D, self.HL, self.NH
        enc = dev.create_command_encoder()
        self._clear(enc)
        cp = dev.pass_(enc)
        # reconstruction: drec = alpha*2*(rec-x)/n, plus the loss partials
        dev.dispatch(cp, "mse", ["rec", "x", "drec", "ploss"],
                     U(n * F, fbits(2.0 * self.alpha / n), self.W * 64), self.W)
        gr_, sr = dev.grid(n * F)
        dev.dispatch(cp, "actg", ["pre", "rec", "drec"], U(n * F, 0, sr), gr_)
        self._gat_back(cp, "o", dout="drec", dxin="dt")
        gd_, sd_ = dev.grid(n * D)
        dev.dispatch(cp, "actg", ["bn_y", "t", "dt"], U(n * D, 1, sd_), gd_)
        dev.dispatch(cp, "bnback", ["dt", "xh", "gamma", "bnstat", "g_gamma",
                                    "g_beta"], U(n, D), D)
        for i in range(NH):
            self._head_grad(cp, "dt", f"d_{i}_dout", 1.0 / NH)
            self._gat_back(cp, f"d_{i}", dxin="dz")
        # the KL term and the sampling path meet here, once
        dev.dispatch(cp, "pg", ["dz", "eps", "var", "mu", "dmu", "dmv"],
                     U(n * HL, fbits(self.beta / n), fbits(0.5 * self.beta / n)),
                     (n * HL + 63) // 64)
        for i in range(NH):
            self._head_grad(cp, "dmu", f"m_{i}_dout", 1.0 / NH)
            self._gat_back(cp, f"m_{i}", dxin="dh2")
            self._head_grad(cp, "dmv", f"v_{i}_dout", 1.0 / NH)
            self._gat_back(cp, f"v_{i}", dxin="dh2")
        # the residual carries h2 into h1, and every head's 1/NH with it
        gh_, sh_ = dev.grid(n * D)
        dev.dispatch(cp, "scale", ["dh2", "dh1"],
                     U(n * D, fbits(1.0), fbits(0.0), sh_), gh_)
        for i in range(NH):
            self._head_grad(cp, "dh2", f"e2_{i}_dout", 1.0 / NH)
            self._gat_back(cp, f"e2_{i}", dxin="dh1")
        self._gat_back(cp, "e1", dout="dh1")
        cp.end()
        dev.submit(enc)

    def update(self):
        dev = self.dev
        T = self.n_epoch or 1
        warm = int(T * 0.1)
        lam = (self.t / max(1, warm)) if self.t < warm \
            else max(0.0, (T - self.t) / max(1, T - warm))
        lr = self.lr * lam
        enc = dev.create_command_encoder()
        for i in range(6):
            enc.clear_buffer(self.named[f"comb{i}"], 0, self.W * 4)
        cp = dev.pass_(enc)
        # Keep the original grid stride for large weights. For short vectors
        # the omitted workgroups only wrote zeros. Never read that tail.
        for grad, part, size, live in self.norm_plan:
            dev.dispatch(cp, "sq", [grad, part], U(size, 0, self.W * 64), live)
        for i, (_, part, _, live) in enumerate(self.norm_plan):
            dev.dispatch(cp, "vadd", [f"comb{i % 6}", part],
                         U(live, 0, self.W * 64), (live + 63) // 64)
        dev.dispatch(cp, "final", ["ploss", "comb0", "comb1", "comb2", "comb3",
                                   "comb4", "comb5", "stat"],
                     U(self.n, fbits(self.max_norm), self.W), 1)
        self.t += 1
        c1, c2 = 1 - 0.9 ** self.t, 1 - 0.999 ** self.t
        for tag in self.grads:
            for name in ("W", "al", "ar", "b"):
                ln = int(np.prod(self.shape[f"{tag}_{name}"]))
                dev.dispatch(cp, "adam", [f"{tag}_{name}", f"{tag}_m_{name}",
                                          f"{tag}_v_{name}", f"{tag}_g_{name}",
                                          "stat"],
                             U(ln, fbits(lr), fbits(self.wd), fbits(c1), fbits(c2)),
                             (ln + 63) // 64)
        # the batch-norm group runs at ten times the learning rate upstream
        for name in ("gamma", "beta"):
            dev.dispatch(cp, "adam", [name, f"m_{name}", f"v_{name}", f"g_{name}",
                                      "stat"],
                         U(self.D, fbits(lr * 10.0), fbits(self.wd), fbits(c1),
                           fbits(c2)), (self.D + 63) // 64)
        cp.end()
        dev.submit(enc)

    # ---- readouts -----------------------------------------------------
    def grads_np(self):
        out = {}
        for tag in self.grads:
            for name in ("W", "al", "ar", "b"):
                out[f"{tag}_{name}"] = self.dev.read(f"{tag}_g_{name}",
                                                    self.shape[f"{tag}_{name}"])
        for name in ("gamma", "beta"):
            out[name] = self.dev.read(f"g_{name}", (self.D,))
        return out

    def loss(self):
        """Standalone diagnostic for callers without the original input."""
        x = self.dev.read("x", (self.n, self.F))
        return self.readout(x)[2:]

    def readout(self, x):
        """Return the current forward outputs and loss using the host input."""
        rec = self.dev.read("rec", (self.n, self.F))
        mu = self.dev.read("mu", (self.n, self.HL))
        mv = self.dev.read("mv", (self.n, self.HL)).astype(np.float64)
        # Match the uploaded float32 input and the original float64 reduction.
        residual = np.subtract(rec, np.asarray(x, np.float32), dtype=np.float64)
        np.square(residual, out=residual)
        mse = residual.mean() * self.F
        return mu, rec, self.alpha * mse, self._kl(mu.astype(np.float64), mv)

    def _kl(self, mu, mv):
        var = np.exp(mv)
        kl = (0.5 * (var + mu ** 2 - 1.0 - mv)).sum(1).mean()
        return self.beta * kl
