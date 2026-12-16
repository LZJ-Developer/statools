"""The resident training step: the three halves joined into one class."""

import numpy as np

from statools.kernels.core import Device
from statools.kernels.stamo._graph_host import attach
from statools.kernels.stamo._step_backward import _StepBackward
from statools.kernels.stamo._step_build import _StepBuild
from statools.kernels.stamo._step_forward import _StepForward


class Step(_StepBuild, _StepForward, _StepBackward):
    """One STAMO training step, resident on the GPU.

    ``x`` (counts, ``(batch, F_k)``), ``rep`` (the encoder's input,
    ``(m_k, R_k)`` with ``m_k >= batch`` -- upstream appends each anchor's
    1-hop neighbours to the minibatch, encodes the whole subgraph and keeps the
    first ``batch`` rows), ``adj`` (the ``(m_k, m_k)`` spatial subgraph),
    ``pmsk`` (``(batch, K)``, the paired mask), ``guidance``
    (``(src, dst, norm, sign, target)`` over ``V`` vertices) and ``idx``
    (each modality's feature -> guidance-vertex map) are the arrays the
    trainer's collate produces upstream.

    ``guidance`` is the graph ``set_graph`` installs upstream --
    ``self.eidx``/``self.enorm``/``self.esgn``, the *whole* graph, which only
    ``g2v`` reads.  ``loss_edges`` (``(src, dst, weight, sign)``) is the
    minibatch the graph loss scores: upstream's ``eidx``/``ewt``/``esgn``,
    where ``weight`` is the Bernoulli target (1 for a drawn edge, 0 for a
    negative).  ``target`` in ``guidance`` is only the fallback target when
    ``loss_edges`` is ``None`` -- a one-step check hands one edge set to both
    halves, which is correct when the minibatch is the whole graph.  A
    training loop hands the whole graph to ``guidance`` and every graph fetch
    to ``loss_edges`` (``compute_losses`` stamo.py 401 and 405).

    Parameters are stored ``(in, out)``.  ``init`` supplies them -- the check
    does, so the reference owns the weights -- otherwise upstream's
    initialisers are used.  ``opt_state`` seeds the RMSprop second moments
    (``{parameter name: sq}``) so a freshly built step continues the previous
    one's optimiser; ``optimizer_state()`` reads them back.

    ``resident`` (``{buffer name: buffer}``, with ``resident_shapes`` giving
    each one's element shape) is the trainer's path: the previous step's
    parameter and ``sq_`` buffers already hold the values this step starts
    from, so they are bound in place -- nothing is read back to the host or
    uploaded again.  A name in ``resident`` wins over both ``init`` and
    ``opt_state``, and its initialiser is never drawn.
    """

    def __init__(self, x, rep, adj, pmsk, guidance, idx, H=256, L=50, hd=256,
                 seed=0, dropout=0.2, lam_data=1.0, lam_kl=1.0,
                 lam_graph=0.02, lam_align=0.05, lam_cos=0.02,
                 lam_gate_rec=0.001, modality_weight=None, lr=2e-3,
                 rms_alpha=0.99, rms_eps=1e-8, anneal=0.0, noise=None,
                 sp_edges=None, init=None, loss_edges=None, opt_state=None,
                 resident=None, resident_shapes=None, dev=None,
                 guidance_cache=None, draws=None):
        self.dev = Device() if dev is None else dev
        attach(self.dev)
        self.K = len(x)
        self.batch = int(x[0].shape[0])
        self.F = [int(a.shape[1]) for a in x]
        self.R = [int(a.shape[1]) for a in rep]
        self.M = [int(a.shape[0]) for a in rep]
        for k in range(self.K):
            if int(x[k].shape[0]) != self.batch:
                raise ValueError("every modality shares the batch's anchors")
            if self.M[k] < self.batch:
                raise ValueError(f"modality {k}: rep has {self.M[k]} rows for "
                                 f"batch={self.batch}")
            if adj[k].shape != (self.M[k], self.M[k]):
                raise ValueError(f"modality {k}: adj is {adj[k].shape}, "
                                 f"expected ({self.M[k]}, {self.M[k]})")
        g_src, g_dst, g_norm, g_sign = (np.asarray(a) for a in guidance[:4])
        g_y = None if guidance[4] is None else np.asarray(guidance[4])
        self.V = int(max(g_src.max(), g_dst.max())) + 1
        self.E = int(g_src.size)
        self.alpha, self.rms_eps, self.lr = (float(rms_alpha), float(rms_eps),
                                             float(lr))
        self.lam_data, self.lam_kl = float(lam_data), float(lam_kl)
        self.lam_graph, self.lam_align = float(lam_graph), float(lam_align)
        self.lam_cos, self.lam_gate = float(lam_cos), float(lam_gate_rec)
        self.anneal = float(anneal)
        if modality_weight is None:
            modality_weight = [1.0] * self.K
        w = np.asarray(modality_weight, np.float64)
        self.mw = (w / (w.sum() / w.size)).tolist()
        self.pmsk = np.asarray(pmsk, np.float32).reshape(self.batch, self.K)
        self.idx = [np.asarray(a, np.uint32) for a in idx]
        self.seed = int(seed)
        self.named = {}          # buffer name -> buffer, for `dispatch`
        self.p = {}              # parameter tensors
        self.init = {}
        self.shape = {}
        self.g = {}              # gradients ("g_<name>")
        self.sq = {}             # RMSprop square averages ("sq_<name>")
        self.dim = {}
        self.bshape = {}         # buffer name -> element shape
        self.loss_edges = None
        # buffer name -> buffer this step starts from, for the parameters and
        # their RMSprop moments (see `_tensor`), and those buffers' shapes, so
        # a resident parameter is neither drawn nor uploaded
        self.resident = {} if resident is None else dict(resident)
        self.resident_shapes = {} if resident_shapes is None else \
            dict(resident_shapes)
        self.EL, self.lnpos, self.lnneg, self.lng = 0, 0, 0, 1
        self._mk_params(H, L, hd, init)
        self._mk_modalities(x, rep, adj, seed, dropout, sp_edges, draws)
        self._mk_guidance(g_src, g_dst, g_norm, g_sign, g_y, seed + 1,
                          guidance_cache, draws)
        if loss_edges is not None:
            self._mk_loss_edges(*loss_edges)
        self._mk_disc(L, hd, seed + 2, dropout, draws)
        self._mk_cos()
        self._mk_noise(noise)
        if opt_state is not None:
            self._seed_opt_state(opt_state)
        self.du_names = ["dW0", "db0", "dW1", "db1", "dW2", "db2"]
        self.vae_names = [n for n in self.p if n not in self.du_names]
        for d in (self.named, self.p, self.g, self.sq):
            self.dev.register(d)

    # ---- the whole thing --------------------------------------------------
    def step(self):
        self.forward()
        self.dsc_step()
        self.backward()

    # ---- readouts ---------------------------------------------------------
    def terms(self):
        """Every loss term ``compute_losses`` returns, plus the totals."""
        dev = self.dev
        out, xel = {}, 0.0
        for k in range(self.K):
            p, d = f"k{k}_", self.dim[k]
            F, nb, m = d["F"], self.batch, d["m"]
            nll = float(dev.read(p + "nllp", (F,)).sum()) / (F * nb)
            kl = float(dev.read(p + "klp", self.bshape[p + "klp"]).ravel().sum()) \
                / (m * F)
            out[f"x{k}_nll"], out[f"x{k}_kl"] = nll, kl
            out[f"x{k}_elbo"] = nll + self.lam_kl * kl
            xel += self.mw[k] * out[f"x{k}_elbo"]
            part = dev.read(p + "sp_part", (2 * d["ng"],))
            out[f"gate_rec{k}"] = (float(part[1::2].sum()) / max(d["ep"], 1)
                                   + float(part[0::2].sum()) / max(d["en"], 1))
        # the graph loss's own edge set: the minibatch when one was given,
        # otherwise the same set the encoder read
        if self.loss_edges is None:
            pg, ng, npos, nneg = "gd_", self.gng, self.npos, self.nneg
        else:
            pg, ng, npos, nneg = "gl_", self.lng, self.lnpos, self.lnneg
        part = dev.read(pg + "part", (2 * ng,))
        avgc = max((npos > 0) + (nneg > 0), 1)
        gnll = (float(part[1::2].sum()) / max(npos, 1)
                + float(part[0::2].sum()) / max(nneg, 1)) / avgc
        gkl = float(dev.read("gd_klp", self.bshape["gd_klp"]).ravel().sum()) \
            / (self.V * self.V)
        out["g_nll"], out["g_kl"] = gnll, gkl
        out["g_elbo"] = gnll + self.lam_kl * gkl
        cos = 0.0
        for k in range(self.K):
            nsel = int(self.sel[k].size)
            if nsel:
                cos += float(dev.read(f"cs_part{k}", (nsel,)).sum())
        out["cos_loss"] = cos
        out["vae_recon"] = self.lam_data * xel
        out["gate_rec_loss"] = sum(out[f"gate_rec{k}"] for k in range(self.K))
        out["dsc_loss"] = float(dev.read("du_pl", (self.du_n,)).sum())
        out["vae_loss"] = (out["vae_recon"]
                           + self.lam_graph * self.K * out["g_elbo"]
                           + self.lam_cos * cos
                           + self.lam_gate * out["gate_rec_loss"])
        out["gen_loss"] = out["vae_loss"] - self.lam_align * out["dsc_loss"]
        return out

    def params(self):
        return {k: self.dev.read(k, self.shape[k]) for k in self.p}

    def grads(self):
        return {k: self.dev.read("g_" + k, self.shape[k]) for k in self.p}

    def optimizer_state(self):
        """The RMSprop second moments, ``{parameter name: sq}``.

        torch.optim.RMSprop keeps one ``square_avg`` per parameter; seeding a
        fresh step with these arrays (``opt_state``) is what carries the
        optimiser across the per-minibatch step objects.
        """
        return {k: self.dev.read("sq_" + k, self.shape[k]) for k in self.p}

    def latent(self, k):
        return self.dev.read(f"k{k}_z", (self.M[k], self.shape["vrepr"][1]))

    def resample(self, seed):
        """Replace the resident noise and dropout masks with fresh draws."""
        rng = np.random.RandomState(seed)
        L = self.shape["vrepr"][1]
        for k in range(self.K):
            p, d = f"k{k}_", self.dim[k]
            eps = rng.randn(d["m"], L).astype(np.float32)
            dm = (rng.rand(d["m"], d["H"]) < 0.8).astype(np.float32) / 0.8
            for nm, arr in ((p + "eps", eps), (p + "dm", dm)):
                self.dev.queue.write_buffer(self.named[nm], 0,
                                            np.ascontiguousarray(arr).tobytes())
        self.dev.queue.write_buffer(
            self.named["gd_eps"], 0,
            np.ascontiguousarray(rng.randn(self.V, L).astype(np.float32)).tobytes())


class MeanEncoder(_StepBuild, _StepForward):
    """Read one full modality without constructing the training step.

    The mean uses the trained encoder and full-graph BN with dropout off.
    Neither counts, guidance, sigma, nor optimizer state contributes to it.
    """

    def __init__(self, dev):
        self.dev = dev
        attach(dev)

    def read(self, k, rep, adj, params):
        p = f"k{k}_"
        m, R = rep.shape
        H, L = params[p + "Wl"].shape
        self.named, self.bshape = {}, {}
        # Graph registers raw and prefixed names. Isolate both namespaces
        # so a readout cannot rebind the trainer's weights or graph.
        previous = self.dev.names
        self.dev.names = {}
        try:
            G, e = self._encoder_graph(adj, k)
            self.dim = {k: {"m": m, "R": R, "H": H, "L": L, "e": e, "G": G}}
            for name in ("W0", "a10", "a20", "bng", "bnb", "Wl", "a1l", "a2l"):
                self._up(p + name, np.asarray(params[p + name], np.float32))
            self._up(p + "rep", np.asarray(rep, np.float32))
            self._up(p + "dm", np.ones((m, H), np.float32))
            for name in ("out0", "lk0", "xh0", "bn0", "h"):
                self._buf(p + name, (m, H))
            self._buf(p + "loc", (m, L))
            self._buf(p + "bnstat", (2 * H,))
            for tag, width in (("0", H), ("l", L)):
                for name, shape in self._attention_shapes(tag, m, width, e).items():
                    self._buf(p + name, shape)
            self.dev.register(self.named)
            enc = self.dev.create_command_encoder()
            cp = self.dev.pass_(enc)
            self._encoder_mean(cp, k)
            cp.end()
            self.dev.submit(enc)
            return self.dev.read(p + "loc", (m, L))
        finally:
            self.dev.names = previous
            self.dev.forget(self.named.values())
            self.named.clear()
