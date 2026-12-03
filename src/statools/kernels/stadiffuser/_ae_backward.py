"""The autoencoder backward and one AdamW step."""

import math

from statools.kernels.core import U, fbits


class _AEBackward:
    """The backward half and the step the optimiser is applied in."""

    def _gat_bwd(self, cp, dout, i, need_dx=True):
        """``vae.py`` GATConv backward; ``datt`` is cleared before the pass."""
        key, cin, cout, _ = self.gats[i]
        dev, n, e = self.dev, self.n, self.e
        gr = (e + 63) // 64
        dev.dispatch(cp, "datt", [dout, f"xp{i}", "src", "dst", f"datt{i}"],
                     U(e, cout), gr, scope=self.b)
        g, s = dev.grid(e)
        dev.dispatch(cp, "mul", [f"datt{i}", f"mu{i}", f"dattm{i}"],
                     U(e, s), g, scope=self.b)
        # dXP[src] += beta dOut[dst]; beta is the masked weight the forward used
        dev.dispatch(cp, "dxs", [f"batt{i}", dout, "ss", "es", "idx",
                                 "dst_s", f"dxp{i}"], U(n, cout), n,
                     scope=self.b)
        dev.dispatch(cp, "dden", [f"dattm{i}", f"att{i}", f"den{i}", "dst",
                                  "sd", "ed", f"dden{i}"], U(n), n,
                     scope=self.b)
        dev.dispatch(cp, "dukv", [f"dattm{i}", f"den{i}", f"dden{i}",
                                  f"ex{i}", f"s{i}", "dst", f"du{i}"],
                     U(e, 1), gr, scope=self.b)
        dev.dispatch(cp, "gsum", [f"du{i}", "sd", "ed", "idx", f"dud{i}"],
                     U(n, 0, 0), n, scope=self.b)
        dev.dispatch(cp, "gsum", [f"du{i}", "ss", "es", "idx", f"dus{i}"],
                     U(n, 1, 0), n, scope=self.b)
        for nm, d in (("att_src", f"dus{i}"), ("att_dst", f"dud{i}")):
            dev.gemm(cp, f"xp{i}", d, f"g:{key}.{nm}", cout, 1, n,
                     A=(1, cout), B=(1, 1), scope=self.b)
            dev.dispatch(cp, "rank1", [d, f"w:{key}.{nm}", f"dxp{i}"],
                         U(n, cout), n, scope=self.b)
        # dW = dXP^T @ X: the layer input is the *second* operand
        dev.gemm(cp, f"dxp{i}", self.gat_in[i], f"g:{key}.lin.weight", cout,
                 cin, n, A=(1, cout), B=(cin, 1), scope=self.b)
        if not need_dx:
            return None
        dev.gemm(cp, f"dxp{i}", f"w:{key}.lin.weight", f"dx{i}", n, cin,
                 cout, A=(cout, 1), B=(cin, 1), scope=self.b)
        return f"dx{i}"

    def _dense_bwd(self, cp, t, dy, xin):
        """Backward of ``_dense_fwd``; returns dX, accumultating the weights."""
        dev, n, L = self.dev, self.n, self.L
        pre = "encoder.0" if t == "E" else "decoder.0"
        tot = n * n
        gr, gs = dev.grid(tot)
        dev.gemm(cp, "ot" + t, dy, "dv" + t, n, L, n, A=(n, 1), B=(L, 1),
                 scope=self.b)
        dev.gemm(cp, "v" + t, dy, "st" + t, n, n, L, A=(L, 1), B=(1, L),
                 scope=self.b)
        dev.dispatch(cp, "smaxbb", ["ot" + t, "st" + t, "sc" + t], U(n, n), n,
                     scope=self.b)
        dev.dispatch(cp, "sd_tr", ["sc" + t, "st" + t], U(tot, n, n, gs), gr,
                     scope=self.b)
        dev.dispatch(cp, "scale", ["st" + t, "s2" + t],
                     U(tot, fbits(1.0 / math.sqrt(L)), 0, gs), gr,
                     scope=self.b)
        dev.gemm(cp, "s2" + t, "k" + t, "dq" + t, n, L, n, A=(n, 1),
                 B=(L, 1), scope=self.b)
        dev.gemm(cp, "s2" + t, "q" + t, "dk" + t, n, L, n, A=(1, n),
                 B=(L, 1), scope=self.b)
        self._linb(cp, xin, "dq" + t, pre + ".attention.query_projection",
                   "dxa" + t, n, L, L, acc=0)
        self._linb(cp, xin, "dk" + t, pre + ".attention.key_projection",
                   "dxa" + t, n, L, L, acc=1)
        self._linb(cp, xin, "dv" + t, pre + ".attention.value_projection",
                   "dxa" + t, n, L, L, acc=1)
        return "dxa" + t

    def _enc_bwd(self, cp, dout):
        n, L, F = self.n, self.L, self.F
        pre = "encoder.0"
        tot = n * L
        self._gnb(cp, "ffE", dout, pre + ".norm2", "dn2E", L)
        self._linb(cp, "ffhE", "dn2E", pre + ".feed_forward.2", "dpreE",
                   n, F, L)
        self._actb(cp, "ffpE", "dpreE", n * F)
        self._linb(cp, "n1E", "dpreE", pre + ".feed_forward.0", "dn1E",
                   n, L, F)
        self._flat(cp, "dn1E", "dn2E", tot)             # dn1 = dr2 + FF path
        self._gnb(cp, "attE", "dn1E", pre + ".norm1", "dr1E", L)
        self._dense_bwd(cp, "E", "dr1E", "lpE")
        # r1 = lin_proj(x) + attention(lin_proj(x)): the gradient on the
        # projection's output is the residual's plus the three projections'
        self._flat(cp, "dxaE", "dr1E", tot)
        self._linb(cp, self.block_in["E"], "dxaE", pre + ".lin_proj",
                   "dhinE", n, L, L)
        return "dhinE"

    def _dec_bwd(self, cp, dout):
        n, L, F = self.n, self.L, self.F
        pre = "decoder.0"
        tot = n * L
        self._linb(cp, "n2D", dout, pre + ".lin_proj", "dn2D", n, L, L)
        self._gnb(cp, "ffD", "dn2D", pre + ".norm2", "dn1D", L)
        self._linb(cp, "ffhD", "dn1D", pre + ".feed_forward.2", "dpreD",
                   n, F, L)
        self._actb(cp, "ffpD", "dpreD", n * F)
        self._linb(cp, "n1D", "dpreD", pre + ".feed_forward.0", "dn1bD",
                   n, L, F)
        self._flat(cp, "dn1bD", "dn1D", tot)
        self._gnb(cp, "attD", "dn1bD", pre + ".norm1", "dr1D", L)
        self._dense_bwd(cp, "D", "dr1D", self.block_in["D"])
        self._flat(cp, "dxaD", "dr1D", tot)             # residual
        return "dxaD"

    def backward(self):
        dev = self.dev
        enc = dev.create_command_encoder()
        for i in range(4):
            enc.clear_buffer(self.b[f"datt{i}"], 0, self.e * 4)
        cp = enc.begin_compute_pass()
        d = self._gat_bwd(cp, "drec", 3)
        d = self._gat_bwd(cp, d, 2)
        d = self._dec_bwd(cp, d)
        d = self._enc_bwd(cp, d)
        d = self._gat_bwd(cp, d, 1)
        self._gat_bwd(cp, d, 0, need_dx=False)
        cp.end()
        dev.submit(enc)

    def reduce(self):
        dev = self.dev
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        for i, k in enumerate(self.keys):
            dev.dispatch(cp, "sd_sq1", [f"g:{k}", "gpart"],
                         U(self.size[k], i), 1, scope=self.b)
        dev.dispatch(cp, "sd_final", ["ploss", "gpart", "stat"],
                     U(self.PLOSS, fbits(self.max_norm), len(self.keys),
                       self.n * self.G), 1, scope=self.b)
        cp.end()
        dev.submit(enc)

    def apply(self):
        dev = self.dev
        self.step_no += 1
        c1 = 1.0 - 0.9 ** self.step_no
        c2 = 1.0 - 0.999 ** self.step_no
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        for k in self.keys:
            ln = self.size[k]
            dev.dispatch(cp, "sd_adamw",
                         [f"w:{k}", f"m:{k}", f"v:{k}", f"g:{k}", "stat"],
                         U(ln, fbits(self.lr), fbits(self.wd), fbits(c1),
                           fbits(c2)), (ln + 63) // 64, scope=self.b)
        for k in self.tpose:
            s = self.shape[k]
            n = s[0] * s[1]
            g, st = dev.grid(n)
            dev.dispatch(cp, "sd_tr", [f"w:{k}", f"t:{k}"],
                         U(n, s[0], s[1], st), g, scope=self.b)
        cp.end()
        dev.submit(enc)

    def train_step(self, x, masks=None):
        """One batch of ``train_autoencoder``: forward, backward, clip, AdamW."""
        self.forward(x, masks)
        self.backward()
        self.reduce()
        out = self.stats()
        self.apply()
        return out
