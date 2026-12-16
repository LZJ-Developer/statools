"""``JointStep``: one iteration of Model.train's integration phase."""
import numpy as np

from statools.kernels.core import Device, U, fbits
from statools.kernels.stalocator._discriminator import Discriminator
from statools.kernels.stalocator._mlp import MLP
from statools.kernels.stalocator._ot import OTPlan
from statools.kernels.stalocator._slicedw import SlicedW


class JointStep:
    """One iteration of ``Model.train``'s integration phase (model.py:194-263).

    Upstream's loop body, in its own order::

        z_A, z_B           = E_A(x_A), E_B(x_B)
        x_AtoB, x_BtoA     = G_B(z_A), G_A(z_B)
        x_Arecon, x_Brecon = G_A(z_A), G_B(z_B)
        z_AtoB, z_BtoA     = E_B(x_AtoB), E_A(x_BtoA)

        loss_D = loss_D_A + loss_D_B                  # two Ds, both regimes
        loss_D.backward(retain_graph=True); optimizer_D.step()

        loss_G = lamGAN*loss_GAN + lamcos*loss_cos + lamAE*loss_AE
                 + lamLA*loss_LA + lamSWD*loss_SWD
        optimizer_G.zero_grad(); loss_G.backward(); optimizer_G.step()

    ``loss_GAN`` reads the *post-step* discriminators (model.py:227-228 before
    252-258), which is ``Discriminator.gen_term``; its input gradient
    ``q_dx`` is the generator's GAN term and nothing else has to re-derive it.

    What the port has to state, because the text does not:

    * ``loss_cos`` is ``(1 - sum(F.normalize(x_out) * F.normalize(x_lin), 1))
      .mean()`` -- cosine *per row*, averaged over rows, not a mean over the
      flattened product. ``loss_AE`` and ``loss_LA`` are ``torch.mean`` over
      every element of an ``(n, d)`` tensor, so their gradients carry
      ``2/(n d)``.
    * The generator's backward passes through both discriminators, so D's
      parameter gradients would be non-zero in torch's graph -- but
      ``params_G`` (model.py:171) lists only E_A, E_B, G_A, G_B, and
      ``optimizer_G.zero_grad()`` runs first, so they are never applied. This
      port never forms them: ``gen_term`` writes only ``q_dx``.
    * ``loss_D`` is one backward over both discriminators and one
      ``optimizer_D.step``. Their parameter sets are disjoint and Adam's
      moment state is per-parameter, so two step calls -- each with its own
      identical step counter -- land the same parameters; the split is folded
      into the two ``Discriminator`` instances rather than a second path.
    * Each of E_A/E_B/G_A/G_B runs twice per iteration, and each run
      contributes to every one of that net's parameters, so the parameter
      gradients are cleared once per step and every backward accumulates.
    * The weights are applied where the gradients are summed (``wadd``), not
      inside the loss kernels, so each loss readout is the unweighted term and
      ``loss_G`` is the only weighted number.
    * ``z_A``/``z_B`` are shared with ``SlicedW`` and ``OTPlan`` by buffer, not
      by copy: ``self.b["zA"]`` is bound into their scopes. The transport plan
      is bookkeeping for ``Model.eval``, not part of any gradient (upstream's
      ``plan`` is detached numpy updated in place), so it can be switched off.

    ``preprocess`` (HVG, PCA, coordinate scaling) is out of scope: the step
    starts from the two embeddings.
    """

    def __init__(self, dev: Device, n, d=20, L=20, seed=0, H=512, lr=1e-3,
                 K=500, ot=True, reg=0.1, lamGAN=1.0, lamcos=20.0,
                 lamAE=10.0, lamLA=10.0, lamSWD=5.0):
        # attach is defined by the package; a module-level import would cycle.
        from statools.kernels.stalocator import attach
        attach(dev)
        self.dev = dev
        self.n, self.d, self.L, self.H = int(n), int(d), int(L), int(H)
        self.lr, self.K, self.ot = lr, int(K), bool(ot)
        self.lam = {"gan": lamGAN, "cos": lamcos, "ae": lamAE,
                    "la": lamLA, "swd": lamSWD}
        n, d, L = self.n, self.d, self.L
        self.g_nd, self.s_nd = dev.grid(n * d)
        self.g_nl, self.s_nl = dev.grid(n * L)
        b = {}
        for nm, shp in (("xA", (n, d)), ("xB", (n, d)),
                        ("zA", (n, L)), ("zB", (n, L)),
                        ("xAtoB", (n, d)), ("xBtoA", (n, d)),
                        ("xArecon", (n, d)), ("xBrecon", (n, d)),
                        ("zAtoB", (n, L)), ("zBtoA", (n, L)),
                        ("dxAtoB", (n, d)), ("dxBtoA", (n, d)),
                        ("dzA", (n, L)), ("dzB", (n, L)),
                        ("gAtoB", (n, L)), ("gBtoA", (n, L)),
                        ("grecA", (n, d)), ("grecB", (n, d)),
                        ("gcosA", (n, d)), ("gcosB", (n, d)),
                        ("mseA", (n, d)), ("mseB", (n, d)),
                        ("mseLA", (n, L)), ("mseLB", (n, L))):
            b[nm] = dev.buf(shp)
        for nm, ln in (("paeA", self.g_nd), ("paeB", self.g_nd),
                       ("plaA", self.g_nl), ("plaB", self.g_nl),
                       ("pcosA", n), ("pcosB", n)):
            b[nm] = dev.buf(ln)
        for nm in ("saeA", "saeB", "slaA", "slaB", "scosA", "scosB"):
            b[nm] = dev.buf(1)
        b["stat"] = dev.up(np.array([0.0, 0.0, 1.0], np.float32))
        self.b = b
        self.EA = MLP(dev, n, "EA", d, L, b, ("z", "bt"), seed=seed)
        self.EB = MLP(dev, n, "EB", d, L, b, ("z", "ab"), seed=seed + 1)
        self.GA = MLP(dev, n, "GA", L, d, b, ("bt", "rec"), seed=seed + 2)
        self.GB = MLP(dev, n, "GB", L, d, b, ("ab", "rec"), seed=seed + 3)
        self.mlps = (self.EA, self.EB, self.GA, self.GB)
        self.DA = Discriminator(dev, n, d, seed=seed + 4, H=H, lr=lr)
        self.DB = Discriminator(dev, n, d, seed=seed + 5, H=H, lr=lr)
        # D_A scores (x_A real, x_BtoA fake) and D_B (x_B, x_AtoB): the two
        # fakes are the generators' live outputs, bound rather than copied
        self.DA.b["xr"], self.DA.b["xf"] = b["xA"], b["xBtoA"]
        self.DB.b["xr"], self.DB.b["xf"] = b["xB"], b["xAtoB"]
        self.SW = SlicedW(dev, n, L, K=K)
        self.SW.b["za"], self.SW.b["zb"] = b["zA"], b["zB"]
        self.OT = OTPlan(dev, n, n, L, reg=reg) if self.ot else None
        if self.ot:
            self.OT.b["za"], self.OT.b["zb"] = b["zA"], b["zB"]
        # cross-scope aliases: one wadd/read can then name the source and the
        # accumulator in this module's own scope
        b["dA_qdx"], b["dB_qdx"] = self.DA.b["q_dx"], self.DB.b["q_dx"]
        b["sw_dza"], b["sw_dzb"] = self.SW.b["dza"], self.SW.b["dzb"]
        self.rng = np.random.RandomState(seed + 7)
        self.proj = None
        self.t = 0
        self.losses_ = {}

    # ---- the step ------------------------------------------------------
    def set_inputs(self, x_A, x_B):
        q = self.dev.queue
        q.write_buffer(self.b["xA"], 0,
                       np.ascontiguousarray(x_A, np.float32).tobytes())
        q.write_buffer(self.b["xB"], 0,
                       np.ascontiguousarray(x_B, np.float32).tobytes())

    def _wadd(self, cp, src, w, dst, length):
        """dst += w * src, both in this module's scope."""
        self.dev.dispatch(cp, "wadd", [src, dst], U(length, fbits(w)),
                          (length + 63) // 64, scope=self.b)

    def _mse(self, cp, r, x, d, part, spart, ln, groups, stride):
        """d = 2(R - X)/ln and spart = sum (R - X)^2, the mean's gradients."""
        self.dev.dispatch(cp, "mse", [r, x, d, part],
                          U(ln, fbits(2.0 / ln), stride), groups, scope=self.b)
        self.dev.dispatch(cp, "sumv", [part, spart], U(groups), 1,
                          scope=self.b)

    def step(self, reg="mg", proj=None, *, report=True):
        """Forward, both losses, both backwards, both Adam steps.

        ``reg`` is ``"wu"`` for model.py:213's warm-up (j <= 5, no +-5 margin)
        and ``"mg"`` after it. ``proj`` is the SWD projection matrix; left out,
        it is drawn here the way ``rand_projections`` draws it, and kept in
        ``self.proj`` so the caller can reproduce the term.
        """
        dev, b, n, d, L = self.dev, self.b, self.n, self.d, self.L
        lam = self.lam
        if proj is None:
            w = self.rng.normal(size=(self.K, L))
            proj = w / np.sqrt((w ** 2).sum(axis=1, keepdims=True))
        self.proj = np.ascontiguousarray(proj, np.float32)

        # -- generator-side forward, in model.py:196-209's order ----------
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        self.EA.forward(cp, "z", "xA", "zA")
        self.EB.forward(cp, "z", "xB", "zB")
        self.GB.forward(cp, "ab", "zA", "xAtoB")
        self.GA.forward(cp, "bt", "zB", "xBtoA")
        self.GA.forward(cp, "rec", "zA", "xArecon")
        self.GB.forward(cp, "rec", "zB", "xBrecon")
        self.EB.forward(cp, "ab", "xAtoB", "zAtoB")
        self.EA.forward(cp, "bt", "xBtoA", "zBtoA")
        cp.end()
        dev.submit(enc)

        # -- the SWD term and the plan read the pre-step latents ----------
        self.SW.run(self.proj)
        if self.ot:
            self.OT.run()

        # -- the discriminators move first (model.py:212-228) ------------
        for D in (self.DA, self.DB):
            D.run(reg)
            D.step_only()
            D.gen_term(reg)

        # -- loss_G's backward (model.py:230-263) ------------------------
        enc = dev.create_command_encoder()
        for nm in ("dxAtoB", "dxBtoA", "dzA", "dzB", "gAtoB", "gBtoA",
                   "grecA", "grecB"):
            enc.clear_buffer(b[nm], 0, b[nm].size)
        for m in self.mlps:
            for k in ("W1", "b1", "W2", "b2"):
                g = b[m.nm("g" + k)]
                enc.clear_buffer(g, 0, g.size)
        cp = dev.pass_(enc)
        # loss_GAN: d/d(fake) read off the post-step discriminators, and the
        # only contribution those two backward passes leave behind
        self._wadd(cp, "dA_qdx", lam["gan"], "dxBtoA", n * d)
        self._wadd(cp, "dB_qdx", lam["gan"], "dxAtoB", n * d)
        # loss_cos (model.py:234-236): per row, mean over rows
        for tag, xs, ys in (("A", "xAtoB", "xA"), ("B", "xBtoA", "xB")):
            dev.dispatch(cp, "cosg", [xs, ys, "gcos" + tag, "pcos" + tag],
                         U(n, d, fbits(1.0 / n)), n, scope=b)
            dev.dispatch(cp, "sumv", ["pcos" + tag, "scos" + tag], U(n), 1,
                         scope=b)
        self._wadd(cp, "gcosA", lam["cos"], "dxAtoB", n * d)
        self._wadd(cp, "gcosB", lam["cos"], "dxBtoA", n * d)
        # loss_AE (model.py:230-232) and loss_LA (model.py:238-240). LA's
        # identity path moves z_A (resp. z_B) the other way, which is the same
        # MSE buffer with the opposite weight
        self._mse(cp, "xArecon", "xA", "mseA", "paeA", "saeA", n * d,
                  self.g_nd, self.s_nd)
        self._mse(cp, "xBrecon", "xB", "mseB", "paeB", "saeB", n * d,
                  self.g_nd, self.s_nd)
        self._mse(cp, "zAtoB", "zA", "mseLA", "plaA", "slaA", n * L,
                  self.g_nl, self.s_nl)
        self._mse(cp, "zBtoA", "zB", "mseLB", "plaB", "slaB", n * L,
                  self.g_nl, self.s_nl)
        self._wadd(cp, "mseA", lam["ae"], "grecA", n * d)
        self._wadd(cp, "mseB", lam["ae"], "grecB", n * d)
        for src, g, dz in (("mseLA", "gAtoB", "dzA"),
                           ("mseLB", "gBtoA", "dzB")):
            self._wadd(cp, src, lam["la"], g, n * L)
            self._wadd(cp, src, -lam["la"], dz, n * L)
        # loss_SWD (model.py:242), from the buffers SlicedW left behind
        self._wadd(cp, "sw_dza", lam["swd"], "dzA", n * L)
        self._wadd(cp, "sw_dzb", lam["swd"], "dzB", n * L)
        # E_A/E_B on their x_AtoB / x_BtoA call: the latent-alignment gradient
        # enters here, and what leaves is one more term of the fakes' gradient
        self.EB.backward(cp, "ab", "gAtoB")
        self._wadd(cp, "EB_abdX", 1.0, "dxAtoB", n * d)
        self.EA.backward(cp, "bt", "gBtoA")
        self._wadd(cp, "EA_btdX", 1.0, "dxBtoA", n * d)
        # the generators, on the completed fake gradients
        self.GA.backward(cp, "rec", "grecA")
        self._wadd(cp, "GA_recdX", 1.0, "dzA", n * L)
        self.GA.backward(cp, "bt", "dxBtoA")
        self._wadd(cp, "GA_btdX", 1.0, "dzB", n * L)
        self.GB.backward(cp, "ab", "dxAtoB")
        self._wadd(cp, "GB_abdX", 1.0, "dzA", n * L)
        self.GB.backward(cp, "rec", "grecB")
        self._wadd(cp, "GB_recdX", 1.0, "dzB", n * L)
        # and the encoders on the summed latents
        self.EA.backward(cp, "z", "dzA")
        self.EB.backward(cp, "z", "dzB")
        self.t += 1
        for m in self.mlps:
            m.adam(cp, self.t, self.lr)
        cp.end()
        dev.submit(enc)

        # -- readouts ----------------------------------------------------
        if not report:
            return None

        def q(nm):
            return float(self.read(nm, (1,))[0])

        self.losses_ = {
            "D_A": self.DA.loss(reg), "D_B": self.DB.loss(reg),
            "GAN": self._gan_sum("DA") / n + self._gan_sum("DB") / n,
            # the MSE kernels leave the *sum* of squares in their partials;
            # torch.mean divides by the element count
            "AE": (q("saeA") + q("saeB")) / (n * d),
            "cos": q("scosA") + q("scosB"),
            "LA": (q("slaA") + q("slaB")) / (n * L),
            "SWD": self.SW.value()}
        self.losses_["D"] = self.losses_["D_A"] + self.losses_["D_B"]
        self.losses_["G"] = (lam["gan"] * self.losses_["GAN"]
                             + lam["cos"] * self.losses_["cos"]
                             + lam["ae"] * self.losses_["AE"]
                             + lam["la"] * self.losses_["LA"]
                             + lam["swd"] * self.losses_["SWD"])
        return dict(self.losses_)

    def _gan_sum(self, which):
        """The generator's half of loss_GAN, summed over rows (``q_sum``)."""
        D = self.DA if which == "DA" else self.DB
        return float(self.dev.read("q_sum", (1,), D.b)[0])

    # ---- readouts ------------------------------------------------------
    def read(self, name, shape):
        return self.dev.read(name, shape, self.b)

    def params(self):
        return {m.name: m.params() for m in self.mlps}

    def grads(self):
        return {m.name: m.grads() for m in self.mlps}

    def init(self):
        return {m.name: {k: v for k, v in m.init.items()} for m in self.mlps}

    def plan(self):
        return self.OT.plan() if self.ot else None

    def encode(self, x, chunk=200, which="A"):
        """``E_A(x)`` or ``E_B(x)`` for any number of rows, chunked.

        Neither encoder has batch norm, so a row's output does not depend on
        which other rows share its batch -- chunking is exact here, unlike
        ``E_s`` (see ``SiteStep.localize``). ``which`` is not cosmetic: the
        localization phase consumes ``z_B = E_B(x_B)``, and feeding it
        ``E_A``'s output trains the site network against the wrong latent.
        """
        dev, x = self.dev, np.ascontiguousarray(x, np.float32)
        net = self.EA if which == "A" else self.EB
        xin, zout = (("xA", "zA") if which == "A" else ("xB", "zB"))
        out = np.empty((x.shape[0], self.L), np.float32)
        step = min(int(chunk), self.n)
        for lo in range(0, x.shape[0], step):
            hi = min(lo + step, x.shape[0])
            dev.queue.write_buffer(self.b[xin], 0, x[lo:hi].tobytes())
            enc = dev.create_command_encoder()
            cp = dev.pass_(enc)
            net.forward(cp, "z", xin, zout)
            cp.end()
            dev.submit(enc)
            out[lo:hi] = dev.read(zout, (hi - lo, self.L), self.b)
        return out
