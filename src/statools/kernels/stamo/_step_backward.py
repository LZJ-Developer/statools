"""`Step`'s backward half: the discriminator step, the generator backward, RMSprop."""

import numpy as np

from statools.kernels.core import U, fbits


class _StepBackward:
    """The two optimiser steps and the gradient passes that feed them."""

    def _attn_bwd(self, cp, L, dout, dxin=None):
        dev, G, p, t, m, nx, nk = (self.dev, L["G"], L["p"], L["tag"],
                                   L["m"], L["nx"], L["nk"])
        e = self.dim[int(p[1])]["e"]
        dev.dispatch(cp, "datt", [dout, f"{p}xp{t}", G["src"], G["dst"],
                                  f"{p}datt{t}"], U(e, nx), (e + 63) // 64)
        dev.dispatch(cp, "dxs", [f"{p}att{t}", dout, G["ss"], G["es"],
                                 G["idx"], G["dst_s"], f"{p}dxp{t}"],
                     U(m, nx), m)
        dev.dispatch(cp, "dden", [f"{p}datt{t}", f"{p}att{t}", f"{p}den{t}",
                                  G["dst"], G["sd"], G["ed"], f"{p}dden{t}"],
                     U(m), m)
        dev.dispatch(cp, "dukv", [f"{p}datt{t}", f"{p}den{t}", f"{p}dden{t}",
                                  f"{p}ex{t}", f"{p}s{t}", G["dst"],
                                  f"{p}duu{t}"], U(e, 0), (e + 63) // 64)
        dev.dispatch(cp, "gsum", [f"{p}duu{t}", G["sd"], G["ed"], G["idx"],
                                  f"{p}dud{t}"], U(m, 0, 0), m)
        dev.dispatch(cp, "gsum", [f"{p}duu{t}", G["ss"], G["es"], G["idx"],
                                  f"{p}dus{t}"], U(m, 1, 0), m)
        # the source side differentiates a2, the destination side a1
        dev.gemm(cp, f"{p}xp{t}", f"{p}dus{t}", "g_" + L["a2"], nx, 1, m,
                 A=(1, nx), B=(1, 1), acc=1)
        dev.gemm(cp, f"{p}xp{t}", f"{p}dud{t}", "g_" + L["a1"], nx, 1, m,
                 A=(1, nx), B=(1, 1), acc=1)
        dev.dispatch(cp, "rank1", [f"{p}dus{t}", L["a2"], f"{p}dxp{t}"],
                     U(m, nx), m)
        dev.dispatch(cp, "rank1", [f"{p}dud{t}", L["a1"], f"{p}dxp{t}"],
                     U(m, nx), m)
        dev.gemm(cp, L["xin"], f"{p}dxp{t}", L["gW"], nk, nx, m,
                 A=(1, nk), B=(nx, 1), acc=1)
        if dxin is not None:
            dev.gemm(cp, f"{p}dxp{t}", L["W"], dxin, m, nk, nx,
                     A=(nx, 1), B=(1, nx), acc=1)

    # ---- the discriminator's own step ------------------------------------
    def dsc_step(self):
        """``train_step``'s first half: the adversarial loss's backward and the
        discriminator's RMSprop update."""
        dev = self.dev
        enc = dev.create_command_encoder()
        for nm in self.du_names:
            enc.clear_buffer(self.g["g_" + nm], 0,
                             int(np.prod(self.shape[nm])) * 4)
        cp = dev.pass_(enc)
        # ``compute_losses(dsc_only=True)`` returns ``lam_align * dsc_loss``
        # (stamo.py:375-376), and ``train_step`` backwards *that* (:506-508)
        self._du_bwd(cp, self.lam_align)
        self._rms(cp, self.du_names)
        cp.end()
        dev.submit(enc)

    def _du_bwd(self, cp, w):
        """The discriminator backward, scaled by ``w``.

        ``w`` is ``+lam_align`` for the discriminator's own step and
        ``-lam_align`` for the generator's: ``gen_loss = vae_loss -
        lam_align * dsc_loss`` (stamo.py:476), so the same pass yields the
        generator's discriminator gradient with the opposite sign.
        """
        dev, p, n, Hd = self.dev, "du_", self.du_n, self.Hd
        L, K = self.shape["vrepr"][1], self.K
        g, s = dev.grid(n * Hd)
        self._scale(cp, p + "dlog", p + "dl2", n * K, w, 0.0)
        dev.gemm(cp, p + "d1", p + "dl2", "g_dW2", Hd, K, n,
                 A=(1, Hd), B=(K, 1), acc=1)
        dev.dispatch(cp, "colsum", [p + "dl2", "g_db2"], U(n, K), K)
        dev.gemm(cp, p + "dl2", "dW2", p + "dd1", n, Hd, K,
                 A=(K, 1), B=(1, K))
        self._mul(cp, p + "dd1", p + "dm1", p + "dh1", n * Hd)
        dev.dispatch(cp, "lkyg", [p + "pre1", p + "dh1"], U(n * Hd, 0, s), g)
        dev.gemm(cp, p + "d0", p + "dh1", "g_dW1", Hd, Hd, n,
                 A=(1, Hd), B=(Hd, 1), acc=1)
        dev.dispatch(cp, "colsum", [p + "dh1", "g_db1"], U(n, Hd), Hd)
        dev.gemm(cp, p + "dh1", "dW1", p + "dd0", n, Hd, Hd,
                 A=(Hd, 1), B=(1, Hd))
        self._mul(cp, p + "dd0", p + "dm0", p + "dh0", n * Hd)
        dev.dispatch(cp, "lkyg", [p + "pre0", p + "dh0"], U(n * Hd, 0, s), g)
        dev.gemm(cp, p + "ucat", p + "dh0", "g_dW0", L, Hd, n,
                 A=(1, L), B=(Hd, 1), acc=1)
        dev.dispatch(cp, "colsum", [p + "dh0", "g_db0"], U(n, Hd), Hd)
        dev.gemm(cp, p + "dh0", "dW0", p + "dloc", n, L, Hd,
                 A=(Hd, 1), B=(1, Hd))

    def _rms(self, cp, names):
        # ``self.lr`` is read here, at dispatch: ``fit`` lowers ``trainer.lr``
        # between epochs and the next step must pick it up
        for nm in names:
            ln = int(np.prod(self.shape[nm]))
            g, s = self.dev.grid(ln)
            self.dev.dispatch(cp, "rms", [nm, "sq_" + nm, "g_" + nm],
                              U(ln, fbits(self.lr), fbits(self.alpha),
                                fbits(self.rms_eps), s), g)

    # ---- the generator's backward ----------------------------------------
    def backward(self):
        """The second discriminator pass on its updated weights, the whole
        generator backward, and every other parameter's RMSprop update."""
        dev = self.dev
        enc = dev.create_command_encoder()
        for nm in self.p:
            enc.clear_buffer(self.g["g_" + nm], 0,
                             int(np.prod(self.shape[nm])) * 4)
        for k in range(self.K):
            p, d = f"k{k}_", self.dim[k]
            for nm in ("dloc", "dstd", "dh", "dvsub", "dusamp"):
                enc.clear_buffer(self.named[p + nm], 0,
                                 int(np.prod(self.bshape[p + nm])) * 4)
            for tag in ("0", "l", "s"):
                enc.clear_buffer(self.named[p + f"datt{tag}"], 0,
                                 d["e"] * 4)
        # `dv` is not cleared: the guidance graph's loss has already put its
        # gradient there during the forward, and the decoders add to it
        for nm in ("dloc", "dstd", "dpre", "dptr", "dvrepr"):
            enc.clear_buffer(self.named["gd_" + nm], 0,
                             self.V * self.shape["vrepr"][1] * 4)
        enc.clear_buffer(self.named["cs_dmean"], 0,
                         self.batch * self.shape["vrepr"][1] * 4)
        # `_du_fwd` scatters each modality's block into `ucat`; the backward's
        # second pass re-runs it, and without this the input doubles
        enc.clear_buffer(self.named["du_ucat"], 0,
                         self.du_n * self.shape["vrepr"][1] * 4)
        cp = dev.pass_(enc)
        # the discriminator as it now stands: its loss and its input gradient.
        # ``gen_loss`` subtracts ``lam_align * dsc_loss``, so this pass is the
        # negative of the one the discriminator took above.
        self._du_fwd(cp)
        self._du_bwd(cp, -self.lam_align)
        self._cos_bwd(cp)
        for k in range(self.K):
            self._dec_bwd(cp, k)
            self._du_grad(cp, k)
            self._enc_bwd(cp, k)
        self._guide_bwd(cp)
        self._rms(cp, self.vae_names)
        cp.end()
        dev.submit(enc)

    def _du_grad(self, cp, k):
        """Extract modality k's block of ``∂gen/∂u_cat`` into ``du_ducat``.

        ``compute_losses`` feeds the discriminator ``u[k].mean`` (stamo.py:364),
        i.e. the posterior's ``loc`` -- not the sample ``z`` -- so this term
        belongs on ``dloc`` for the first ``batch`` rows only and never on
        ``dstd``.  ``_enc_bwd`` adds the block after it copies ``dz`` into
        ``dloc``, before the loc attention's backward reads it.
        """
        dev, L, b = self.dev, self.shape["vrepr"][1], self.batch
        g, _ = dev.grid(b)
        dev.dispatch(cp, "gath", ["du_" + f"blk{k}", "du_dloc", "du_ducat"],
                     U(b, L, g), g)

    def _cos_bwd(self, cp):
        dev, p, L = self.dev, "cs_", self.shape["vrepr"][1]
        for k in range(self.K):
            nsel = int(self.sel[k].size)
            if not nsel:
                continue
            dev.dispatch(cp, "srow", [p + f"sel{k}", p + f"dxg{k}",
                                      f"k{k}_dz"],
                         U(nsel, L, fbits(self.lam_cos)), nsel)
            dev.dispatch(cp, "srow", [p + f"sel{k}", p + f"dyg{k}",
                                      p + "dmean"],
                         U(nsel, L, fbits(self.lam_cos)), nsel)
        for k in range(self.K):
            self._rws(cp, p + f"w{k}", p + "dmean", f"k{k}_dz", L)

    def _dec_bwd(self, cp, k):
        dev, d, p = self.dev, self.dim[k], f"k{k}_"
        F, nb, L = d["F"], self.batch, d["L"]
        dev.dispatch(cp, "smaxbb", [p + "pT", p + "dmu", p + "ds0"],
                     U(F, nb), nb)
        dev.dispatch(cp, "dscl", [p + "ds0", p + "lv", p + "gT", p + "ds",
                                  p + "dsc", p + "db", p + "scl"],
                     U(F, nb), F)
        # gt = usamp @ vsub.t(): the embedding's gradient goes through vsub,
        # the latent's through usamp
        # ds is stored (features, batch), so its batch stride is 1 and its
        # feature stride nb: A[m, k] = ds[k * nb + m]
        dev.gemm(cp, p + "ds", p + "vsub", p + "dusamp", nb, L, F,
                 A=(1, nb), B=(L, 1))
        dev.gemm(cp, p + "ds", p + "usamp", p + "dvsub", F, L, nb,
                 A=(nb, 1), B=(L, 1))
        dev.dispatch(cp, "srow", [p + "idx", p + "dvsub", "gd_dv"],
                     U(F, L, fbits(1.0)), F)
        # the parameter gradients: one value per feature.  scale_lin goes
        # through softplus at forward time (sc.py:622), so its gradient does
        # too.
        g, s = dev.grid(F)
        dev.dispatch(cp, "spg", [p + "scale", p + "dsc"], U(F, 0, s), g)
        self._scale(cp, p + "dsc", "g_" + p + "scale", F, 1.0, 0.0)
        self._scale(cp, p + "db", "g_" + p + "bias", F, 1.0, 0.0)
        self._scale(cp, p + "dlth", "g_" + p + "lth", F, 1.0, 0.0)
        self._scale(cp, p + "dusamp", p + "dz", nb * L, 1.0, 1.0)

    def _enc_bwd(self, cp, k):
        dev, d, p = self.dev, self.dim[k], f"k{k}_"
        m, F, H, L = d["m"], d["F"], d["H"], d["L"]
        self._scale(cp, p + "dz", p + "dloc", m * L, 1.0, 0.0)
        # the discriminator reads `loc` (stamo.py:364), not the sample z, so
        # its gradient joins dloc here -- after the sample-dependent terms are
        # copied across, and deliberately not through `eps` into dstd
        dev.dispatch(cp, "srow", ["du_row", "du_ducat", p + "dloc"],
                     U(self.batch, L, fbits(1.0)), self.batch)
        g, s = self.dev.grid(m * L)
        dev.dispatch(cp, "mul", [p + "dz", p + "eps", p + "dstd"], U(m * L, s), g)
        wkl = self.lam_data * self.mw[k] * self.lam_kl / (m * F)
        dev.dispatch(cp, "klg", [p + "loc", p + "std", p + "dloc", p + "dstd",
                                 p + "klp"], U(m * L, fbits(wkl), s),
                     (m * L + 63) // 64)
        # std layer: the gradient enters through softplus' (the std layer has
        # no other input), so `dstd` is what the attention sees.
        dev.dispatch(cp, "spg", [p + "pre", p + "dstd"], U(m * L, 0, s), g)
        self._attn_bwd(cp, self._layer(k, "s"), p + "dstd", p + "dh")
        self._attn_bwd(cp, self._layer(k, "l"), p + "dloc", p + "dh")
        # dropout, batch norm, leaky
        self._mul(cp, p + "dh", p + "dm", p + "dbn", m * H)
        g, s = self.dev.grid(m * H)
        dev.dispatch(cp, "bnback", [p + "dbn", p + "xh0", p + "bng",
                                    p + "bnstat", "g_" + p + "bng",
                                    "g_" + p + "bnb"], U(m, H), H)
        dev.dispatch(cp, "lkyg", [p + "lk0", p + "dbn"], U(m * H, 0, s), g)
        self._attn_bwd(cp, self._layer(k, "0"), p + "dbn")

    def _guide_bwd(self, cp):
        dev, p, V, L = self.dev, "gd_", self.V, self.shape["vrepr"][1]
        self._scale(cp, p + "dv", p + "dloc", V * L, 1.0, 1.0)
        g, s = dev.grid(V * L)
        wkl = self.lam_graph * self.K * self.lam_kl / (V * V)
        dev.dispatch(cp, "klg", [p + "loc", p + "std", p + "dloc", p + "dstd",
                                 p + "klp"], U(V * L, fbits(wkl), s),
                     (V * L + 63) // 64)
        # dpre = (dv + dKL/dstd) * softplus'(pre)
        dev.dispatch(cp, "mul", [p + "dv", p + "eps", p + "dpre"],
                     U(V * L, s), g)
        dev.dispatch(cp, "vadd", [p + "dpre", p + "dstd"],
                     U(V * L, 0, ((V * L + 63) // 64) * 64),
                     (V * L + 63) // 64)
        dev.dispatch(cp, "spg", [p + "pre", p + "dpre"], U(V * L, 0, s), g)
        dev.gemm(cp, p + "ptr", p + "dloc", "g_gWl", L, L, V,
                 A=(1, L), B=(L, 1), acc=1)
        dev.dispatch(cp, "colsum", [p + "dloc", "g_gbl"], U(V, L), L)
        dev.gemm(cp, p + "dloc", "gWl", p + "dptr", V, L, L,
                 A=(L, 1), B=(1, L))
        dev.gemm(cp, p + "ptr", p + "dpre", "g_gWs", L, L, V,
                 A=(1, L), B=(L, 1), acc=1)
        dev.dispatch(cp, "colsum", [p + "dpre", "g_gbs"], U(V, L), L)
        dev.gemm(cp, p + "dpre", "gWs", p + "dptr", V, L, L,
                 A=(L, 1), B=(1, L), acc=1)
        # dvrepr[src] += att[e] * dptr[dst]
        dev.dispatch(cp, "msg", [p + "att_rev", p + "dptr", self.Ggr["src"],
                                 self.Ggr["sd"], self.Ggr["ed"],
                                 p + "dvrepr"], U(V, L), V)
        self._scale(cp, p + "dvrepr", "g_vrepr", V * L, 1.0, 1.0)
