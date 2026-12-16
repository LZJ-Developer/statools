"""The autoencoder forward: graph attention, dense blocks, the step."""

import math

import numpy as np

from statools.kernels.core import U, fbits


class _AEForward:
    """The forward half, from the in-GAT to ``recon`` and the decode path."""

    # -- GAT layer -------------------------------------------------------
    def _gat_fwd(self, cp, x, i):
        key, cin, cout, _ = self.gats[i]
        dev, n, e = self.dev, self.n, self.e
        dev.gemm(cp, x, f"t:{key}.lin.weight", f"xp{i}", n, cout, cin,
                 A=(cin, 1), B=(cout, 1), scope=self.b)
        for nm in ("att_src", "att_dst"):
            dev.gemm(cp, f"xp{i}", f"w:{key}.{nm}",
                     f"us{i}" if nm == "att_src" else f"ud{i}", n, 1, cout,
                     A=(cout, 1), B=(1, 1), scope=self.b)
        gr = (e + 63) // 64
        dev.dispatch(cp, "score", [f"us{i}", f"ud{i}", "src", "dst", f"s{i}"],
                     U(e, 1), gr, scope=self.b)          # 1 = leaky_relu(0.2)
        dev.dispatch(cp, "mx", [f"s{i}", "sd", "ed", f"mx{i}"], U(n), n,
                     scope=self.b)
        dev.dispatch(cp, "exp", [f"s{i}", f"mx{i}", "dst", f"ex{i}"], U(e), gr,
                     scope=self.b)
        dev.dispatch(cp, "gsum", [f"ex{i}", "sd", "ed", "idx", f"den{i}"],
                     U(n, 0, 0), n, scope=self.b)
        dev.dispatch(cp, "att", [f"ex{i}", f"den{i}", "dst", f"att{i}"], U(e),
                     gr, scope=self.b)
        g, s = dev.grid(e)
        dev.dispatch(cp, "mul", [f"att{i}", f"mu{i}", f"batt{i}"],
                     U(e, s), g, scope=self.b)           # dropout's mask
        dev.dispatch(cp, "msg", [f"batt{i}", f"xp{i}", "src", "sd", "ed",
                                 f"out{i}"], U(n, cout), n, scope=self.b)
        return f"out{i}"

    # -- the two attention blocks ---------------------------------------
    def _dense_fwd(self, cp, t, x):
        """`modules.SelfAttention` over the spots plus its three projections."""
        dev, n, L = self.dev, self.n, self.L
        pre = "encoder.0" if t == "E" else "decoder.0"
        for nm, buf in (("query_projection", "q"), ("key_projection", "k"),
                        ("value_projection", "v")):
            self._lin(cp, x, f"{pre}.attention.{nm}", buf + t, n, L, L)
        # scores[i,j] = q_i . k_j / sqrt(L); smaxb normalises down a column, so
        # the softmax input is the transpose.
        dev.gemm(cp, "q" + t, "k" + t, "sc" + t, n, n, L, A=(L, 1), B=(1, L),
                 scope=self.b)
        tot = n * n
        gr, gs = dev.grid(tot)
        dev.dispatch(cp, "sd_tr", ["sc" + t, "st" + t], U(tot, n, n, gs), gr,
                     scope=self.b)
        dev.dispatch(cp, "scale", ["st" + t, "s2" + t],
                     U(tot, fbits(1.0 / math.sqrt(L)), 0, gs), gr,
                     scope=self.b)
        dev.dispatch(cp, "smaxb", ["s2" + t, "ot" + t], U(n, n), n,
                     scope=self.b)
        dev.gemm(cp, "ot" + t, "v" + t, "att" + t, n, L, n, A=(1, n),
                 B=(L, 1), scope=self.b)

    def _enc_fwd(self, cp, x):
        """`EncoderAttnBlock` (modules.py:123-147)."""
        n, L, F = self.n, self.L, self.F
        pre = "encoder.0"
        self._lin(cp, x, pre + ".lin_proj", "lpE", n, L, L)
        self._dense_fwd(cp, "E", "lpE")
        tot = n * L
        self._flat(cp, "attE", "lpE", tot)              # r1 = x + attended
        self._gn(cp, "attE", pre + ".norm1", "n1E", L)
        self._lin(cp, "n1E", pre + ".feed_forward.0", "ffpE", n, L, F)
        self._act(cp, "ffpE", "ffhE", n * F)
        self._lin(cp, "ffhE", pre + ".feed_forward.2", "ffE", n, F, L)
        self._flat(cp, "ffE", "n1E", tot)               # r2 = n1 + ff
        self._gn(cp, "ffE", pre + ".norm2", "n2E", L)
        return "n2E"

    def _dec_fwd(self, cp, x):
        """`DecoderAttnBlock` (modules.py:150-181) -- attention acts on the
        block input, and the projection is the last thing in the block."""
        n, L, F = self.n, self.L, self.F
        pre = "decoder.0"
        self._dense_fwd(cp, "D", x)
        tot = n * L
        self._flat(cp, "attD", x, tot)
        self._gn(cp, "attD", pre + ".norm1", "n1D", L)
        self._lin(cp, "n1D", pre + ".feed_forward.0", "ffpD", n, L, F)
        self._act(cp, "ffpD", "ffhD", n * F)
        self._lin(cp, "ffhD", pre + ".feed_forward.2", "ffD", n, F, L)
        self._flat(cp, "ffD", "n1D", tot)
        self._gn(cp, "ffD", pre + ".norm2", "n2D", L)
        self._lin(cp, "n2D", pre + ".lin_proj", "outD", n, L, L)
        return "outD"

    # -- the step --------------------------------------------------------
    def forward_layers(self, cp):
        h = "x"
        self.gat_in[0] = h
        h = self._gat_fwd(cp, h, 0)
        self.gat_in[1] = h
        h = self._gat_fwd(cp, h, 1)                     # hidden_state
        self.block_in["E"] = h
        h = self._enc_fwd(cp, h)
        self.block_in["D"] = h
        h = self._dec_fwd(cp, h)
        self.gat_in[2] = h
        h = self._gat_fwd(cp, h, 2)
        self.gat_in[3] = h
        h = self._gat_fwd(cp, h, 3)                     # recon
        nl = self.n * self.G
        self.dev.dispatch(cp, "mse", [h, "x", "drec", "ploss"],
                          U(nl, fbits(2.0 / nl), self.PLOSS * 64), self.PLOSS,
                          scope=self.b)

    def forward(self, x, masks=None):
        """One forward submit; leaves the activations for ``backward``."""
        self.set_input(x)
        self.set_masks(masks)
        self.forward_resident()

    def forward_resident(self):
        """Reuse the input and dropout masks already bound to this graph."""
        dev = self.dev
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        self.forward_layers(cp)
        cp.end()
        dev.submit(enc)

    def run(self, x, masks=None):
        """``get_recon``'s model call: forward, then latent and reconstruction."""
        self.forward(x, masks)
        return self.latent(), self.recon()

    def decode_layers(self, cp):
        """The decoder-only half of ``forward``, from the latent."""
        h = self._dec_fwd(cp, "z")
        self.block_in["D"] = "z"
        self.gat_in[2] = h
        h = self._gat_fwd(cp, h, 2)
        self.gat_in[3] = h
        return self._gat_fwd(cp, h, 3)

    def decode(self, z):
        """``SpaAE.decode`` (vae.py:53-62): a latent back to counts.

        ``pipeline.simulate`` ends with this call (``pipeline.py:603``), so it
        is the last arrow of the product path. Upstream's ``no_grad=True``
        default also calls ``self.eval()``, so dropout is off here whatever the
        last training step left behind -- which is why the masks go back to
        ones.
        """
        self.set_masks(None)
        self.dev.queue.write_buffer(
            self.b["z"], 0, np.ascontiguousarray(z, np.float32).tobytes())
        dev = self.dev
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        self.decode_layers(cp)
        cp.end()
        dev.submit(enc)
        return self.recon()
