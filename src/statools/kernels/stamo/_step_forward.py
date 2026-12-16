"""`Step`'s forward half: encoders, decoders, guidance, edges, cosine, the discriminator."""

from statools.kernels.core import U, fbits


class _StepForward:
    """The forward pass: every buffer it writes survives for the backward."""

    def _attn_fwd(self, cp, L, out):
        """xp = xin @ W; a masked softmax over sigmoid(a1[dest] + a2[src]);
        out = attention @ xp.  STAGATE's layer has no bias."""
        dev, G, p, t, m, nx, nk = (self.dev, L["G"], L["p"], L["tag"],
                                   L["m"], L["nx"], L["nk"])
        e = self.dim[int(p[1])]["e"]
        dev.gemm(cp, L["xin"], L["W"], f"{p}xp{t}", m, nx, nk,
                 A=(nk, 1), B=(nx, 1))
        dev.gemm(cp, f"{p}xp{t}", L["a1"], f"{p}a1h{t}", m, 1, nx,
                 A=(nx, 1), B=(1, 1))
        dev.gemm(cp, f"{p}xp{t}", L["a2"], f"{p}a2h{t}", m, 1, nx,
                 A=(nx, 1), B=(1, 1))
        # core's `score` is US[src] + UD[dest]: a2 rides the source, a1 the
        # destination -- STAGATE's alpha[i, j] = Wh1[i] + Wh2[j].
        dev.dispatch(cp, "score", [f"{p}a2h{t}", f"{p}a1h{t}", G["src"],
                                   G["dst"], f"{p}s{t}"], U(e, 0),
                     (e + 63) // 64)
        dev.dispatch(cp, "mx", [f"{p}s{t}", G["sd"], G["ed"], f"{p}mx{t}"],
                     U(m), m)
        dev.dispatch(cp, "exp", [f"{p}s{t}", f"{p}mx{t}", G["dst"],
                                 f"{p}ex{t}"], U(e), (e + 63) // 64)
        dev.dispatch(cp, "gsum", [f"{p}ex{t}", G["sd"], G["ed"], G["idx"],
                                  f"{p}den{t}"], U(m, 0, 0), m)
        dev.dispatch(cp, "att", [f"{p}ex{t}", f"{p}den{t}", G["dst"],
                                 f"{p}att{t}"], U(e), (e + 63) // 64)
        dev.dispatch(cp, "msg", [f"{p}att{t}", f"{p}xp{t}", G["src"], G["sd"],
                                 G["ed"], out], U(m, nx), m)

    # ---- forward --------------------------------------------------------
    def forward(self):
        """Every encoder, both decoders, the guidance graph, the edge losses,
        the paired cosine and the first discriminator pass.  No readback."""
        dev = self.dev
        enc = dev.create_command_encoder()
        enc.clear_buffer(self.named["cs_mean"], 0,
                         self.batch * self.shape["vrepr"][1] * 4)
        cp = dev.pass_(enc)
        self._guide_fwd(cp)
        for k in range(self.K):
            self._enc_fwd(cp, k)
            self._dec_fwd(cp, k)
        self._cos_fwd(cp)
        self._du_fwd(cp)
        cp.end()
        dev.submit(enc)

    def _encoder_mean(self, cp, k):
        dev, d, p = self.dev, self.dim[k], f"k{k}_"
        m, H = d["m"], d["H"]
        self._attn_fwd(cp, self._layer(k, "0"), p + "out0")
        g, s = dev.grid(m * H)
        dev.dispatch(cp, "lky", [p + "out0", p + "lk0"], U(m * H, 0, s), g)
        dev.dispatch(cp, "bnstats", [p + "lk0", p + "bng", p + "bnb", p + "xh0",
                                     p + "bn0", p + "bnstat"], U(m, H), H)
        self._mul(cp, p + "bn0", p + "dm", p + "h", m * H)
        self._attn_fwd(cp, self._layer(k, "l"), p + "loc")

    def _enc_fwd(self, cp, k):
        dev, d, p = self.dev, self.dim[k], f"k{k}_"
        m, L = d["m"], d["L"]
        self._encoder_mean(cp, k)
        self._attn_fwd(cp, self._layer(k, "s"), p + "pre")
        g, s = dev.grid(m * L)
        dev.dispatch(cp, "sp", [p + "pre", p + "std"], U(m * L, 0, s), g)
        dev.dispatch(cp, "rep", [p + "loc", p + "std", p + "eps", p + "z"],
                     U(m * L), (m * L + 63) // 64)
        # the KL term's value, with a zero gradient weight: the backward's own
        # call adds the gradient, but the loss is read before it runs
        dev.dispatch(cp, "klg", [p + "loc", p + "std", p + "dloc", p + "dstd",
                                 p + "klp"], U(m * L, fbits(0.0), s),
                     (m * L + 63) // 64)
        self._scale(cp, p + "z", p + "usamp", self.batch * L, 1.0, 0.0)
        # the spatial edge loss, straight from z
        npairs, ep, en = d["npairs"], d["ep"], d["en"]
        dev.dispatch(cp, "edge", [p + "sp_src", p + "sp_dst", p + "z",
                                  p + "sp_sg", p + "sp_y", p + "sp_dco",
                                  p + "sp_part"],
                     U(npairs, L, fbits(1.0 / max(ep, 1)),
                       fbits(1.0 / max(en, 1)), fbits(self.lam_gate), d["ng"]),
                     d["ng"])
        g, _ = dev.grid(2 * npairs)
        dev.dispatch(cp, "gath", [p + "perm2", p + "sp_dco", p + "sp_att"],
                     U(2 * npairs, 1, g), g)
        G2 = d["G2"]
        dev.dispatch(cp, "msg", [p + "sp_att", p + "z", G2["src"], G2["sd"],
                                 G2["ed"], p + "egrad"], U(m, L), m)
        self._scale(cp, p + "egrad", p + "dz", m * L, 1.0, 0.0)

    def _dec_fwd(self, cp, k):
        dev, d, p = self.dev, self.dim[k], f"k{k}_"
        F, nb, L = d["F"], self.batch, d["L"]
        g, _ = dev.grid(F)
        # one row per workgroup: the row stride is the workgroup count, not
        # grid()'s element stride (which would skip every row past the first)
        dev.dispatch(cp, "gath", [p + "idx", "gd_v", p + "vsub"], U(F, L, g), g)
        dev.gemm(cp, p + "vsub", p + "usamp", p + "gT", F, nb, L,
                 A=(L, 1), B=(1, L))
        g, s = dev.grid(F)
        dev.dispatch(cp, "sp", [p + "scale", p + "scl"], U(F, 0, s), g)
        g, s = dev.grid(F * nb)
        dev.dispatch(cp, "aff", [p + "scl", p + "bias", p + "gT", p + "lgT"],
                     U(F * nb, nb, s), g)
        dev.dispatch(cp, "smaxb", [p + "lgT", p + "pT"], U(F, nb), nb)
        dev.dispatch(cp, "nbdec", [p + "pT", p + "lth", p + "xT", p + "lv",
                                   p + "dmu", p + "nllp", p + "dlth"],
                     U(F, nb, fbits(self.lam_data * self.mw[k] / (F * nb))), F)

    def _guide_fwd(self, cp):
        dev, p, V, L = self.dev, "gd_", self.V, self.shape["vrepr"][1]
        dev.dispatch(cp, "msg", [p + "att", "vrepr", self.Ggf["src"],
                                 self.Ggf["sd"], self.Ggf["ed"], p + "ptr"],
                     U(V, L), V)
        g, s = dev.grid(V * L)
        dev.gemm(cp, p + "ptr", "gWl", p + "loc", V, L, L,
                 A=(L, 1), B=(L, 1))
        dev.dispatch(cp, "bias", ["gbl", p + "loc"], U(V * L, L, s), g)
        dev.gemm(cp, p + "ptr", "gWs", p + "pre", V, L, L,
                 A=(L, 1), B=(L, 1))
        dev.dispatch(cp, "bias", ["gbs", p + "pre"], U(V * L, L, s), g)
        dev.dispatch(cp, "sp", [p + "pre", p + "std"], U(V * L, 0, s), g)
        dev.dispatch(cp, "rep", [p + "loc", p + "std", p + "eps", p + "v"],
                     U(V * L), (V * L + 63) // 64)
        dev.dispatch(cp, "klg", [p + "loc", p + "std", p + "dloc", p + "dstd",
                                 p + "klp"], U(V * L, fbits(0.0), s),
                     (V * L + 63) // 64)
        # The graph loss reads the minibatch's edges when the caller supplied
        # them, and its own reverse graph carries the gradient back to `gd_v`;
        # without them the whole graph is both halves, as a one-step check
        # hands it in.
        if self.loss_edges is not None:
            self._edge_fwd(cp, "gl_", self.EL, self.lnpos, self.lnneg,
                           self.lng, self.Gg2l)
        else:
            self._edge_fwd(cp, "gd_", self.E, self.npos, self.nneg,
                           self.gng, self.Gg2)

    def _edge_fwd(self, cp, p, ne, npos, nneg, ng, G):
        """``GraphDecoder`` on ``p``'s edges and its VJP into ``gd_v``.

        ``edge`` scores ``sign * <v[src], v[dst]>`` against the target and
        writes the derivative of the scaled loss; ``gath`` puts it in the
        destination-sorted order of the 2``ne``-edge reverse graph, and ``msg``
        collects it per vertex.  The scale is ``lam_graph * K / avgc`` in both
        halves, with ``avgc`` from the edge set the loss reads.
        """
        dev, V, L = self.dev, self.V, self.shape["vrepr"][1]
        avgc = (npos > 0) + (nneg > 0)
        dev.dispatch(cp, "edge", [p + "src", p + "dst", "gd_v", p + "sg",
                                  p + "y", p + "dco", p + "part"],
                     U(ne, L, fbits(1.0 / max(npos, 1)),
                       fbits(1.0 / max(nneg, 1)),
                       fbits(self.lam_graph * self.K / max(avgc, 1)), ng), ng)
        g, _ = dev.grid(2 * ne)
        dev.dispatch(cp, "gath", [p + "perm2", p + "dco", p + "att2"],
                     U(2 * ne, 1, g), g)
        dev.dispatch(cp, "msg", [p + "att2", "gd_v", G["src"], G["sd"],
                                 G["ed"], p + "grad"], U(V, L), V)
        self._scale(cp, p + "grad", "gd_dv", V * L, 1.0, 0.0)

    def _cos_fwd(self, cp):
        dev, p = self.dev, "cs_"
        L = self.shape["vrepr"][1]
        # `cs_mean` is cleared by the caller before the pass opens: an
        # accumulate kernel cannot also be the zeroing write (WebGPU rejects
        # one buffer as both read and read_write in a dispatch)
        for k in range(self.K):
            self._rws(cp, p + f"w{k}", f"k{k}_z", p + "mean", L)
        for k in range(self.K):
            nsel = int(self.sel[k].size)
            if not nsel:
                continue
            g, _ = dev.grid(nsel)
            dev.dispatch(cp, "gath", [p + f"sel{k}", f"k{k}_z", p + f"xg{k}"],
                         U(nsel, L, g), g)
            dev.dispatch(cp, "gath", [p + f"sel{k}", p + "mean", p + f"yg{k}"],
                         U(nsel, L, g), g)
            dev.dispatch(cp, "cosg", [p + f"xg{k}", p + f"yg{k}",
                                      p + f"dxg{k}", p + f"part{k}"],
                         U(nsel, L, fbits(1.0 / nsel)), nsel)
            dev.dispatch(cp, "cosy", [p + f"xg{k}", p + f"yg{k}",
                                      p + f"dyg{k}"],
                         U(nsel, L, fbits(1.0 / nsel)), nsel)

    def _rws(self, cp, w, src, dst, cols):
        ln = self.batch * cols
        g, s = self.dev.grid(ln)
        self.dev.dispatch(cp, "rws", [w, src, dst], U(ln, cols, s), g)

    def _du_fwd(self, cp):
        dev, p, n, Hd = self.dev, "du_", self.du_n, self.Hd
        L, K = self.shape["vrepr"][1], self.K
        b = self.batch
        for k in range(self.K):
            dev.dispatch(cp, "srow", [p + f"blk{k}", f"k{k}_loc", p + "ucat"],
                         U(b, L, fbits(1.0)), b)
        if self.anneal and self.noise is not None:
            self._scale(cp, "du_noise", p + "ucat", n * L,
                        self.anneal * 1.5, 1.0)
        g, s = dev.grid(n * Hd)
        dev.gemm(cp, p + "ucat", "dW0", p + "pre0", n, Hd, L,
                 A=(L, 1), B=(Hd, 1))
        dev.dispatch(cp, "bias", ["db0", p + "pre0"], U(n * Hd, Hd, s), g)
        dev.dispatch(cp, "lky", [p + "pre0", p + "h0"], U(n * Hd, 0, s), g)
        self._mul(cp, p + "h0", p + "dm0", p + "d0", n * Hd)
        dev.gemm(cp, p + "d0", "dW1", p + "pre1", n, Hd, Hd,
                 A=(Hd, 1), B=(Hd, 1))
        dev.dispatch(cp, "bias", ["db1", p + "pre1"], U(n * Hd, Hd, s), g)
        dev.dispatch(cp, "lky", [p + "pre1", p + "h1"], U(n * Hd, 0, s), g)
        self._mul(cp, p + "h1", p + "dm1", p + "d1", n * Hd)
        dev.gemm(cp, p + "d1", "dW2", p + "logits", n, K, Hd,
                 A=(Hd, 1), B=(K, 1))
        dev.dispatch(cp, "bias", ["db2", p + "logits"], U(n * K, K, s), g)
        dev.dispatch(cp, "celoss", [p + "logits", p + "y", p + "dlog",
                                    p + "pl"], U(n, K, fbits(1.0 / n)), n)

    def forward_tensors(self):
        """The forward buffers a diff test reads (they survive ``step``)."""
        out = {}
        for k in range(self.K):
            p, d = f"k{k}_", self.dim[k]
            H, L, m, F, nb = d["H"], d["L"], d["m"], d["F"], self.batch
            out[f"h{k}"] = self.dev.read(p + "h", (m, H))
            out[f"loc{k}"] = self.dev.read(p + "loc", (m, L))
            out[f"std{k}"] = self.dev.read(p + "std", (m, L))
            out[f"z{k}"] = self.dev.read(p + "z", (m, L))
            out[f"usamp{k}"] = self.dev.read(p + "usamp", (nb, L))
            out[f"mu{k}"] = self.dev.read(p + "pT", (F, nb))
            out[f"att{k}"] = self.dev.read(p + "attl", (d["e"],))
        L = self.shape["vrepr"][1]
        out["v_loc"] = self.dev.read("gd_loc", (self.V, L))
        out["v_std"] = self.dev.read("gd_std", (self.V, L))
        out["v"] = self.dev.read("gd_v", (self.V, L))
        out["cos_mean"] = self.dev.read("cs_mean", (self.batch, L))
        out["du_logits"] = self.dev.read("du_logits", (self.du_n, self.K))
        return out
