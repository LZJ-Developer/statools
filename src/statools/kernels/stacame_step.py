"""stacame's joint step: two stagate autoencoders, one Adam, one clip.

``joint_train`` per epoch, from the vendored ``STACAME_trainer.py``::

    aux_z, aux_out = auxiliary_model(aux_x, edges)
    z, out = model(x, edges)
    loss = mse(x, out) + mse(aux_x, aux_out)                          # 1
         + 5  * (tri(mnn, z) + tri(mnn, aux_z))                       # tri_beta
         + 0.5 * tri(cross_species, z)                                # tri_beta * 0.1
         + 5  * sum_species [mmd(z[i1], z[i2]) + mmd(aux_z[i1], aux_z[i2])]
         + 5  * (-CE(D_Z(z), y) - CE(aux_D_Z(aux_z), y))
    loss.backward(); clip_grad_norm_(both models' params, 5.0); optimizer.step()

Three things in that paragraph decide the shape of this module:

* both models are the tied four-layer attention autoencoder, i.e. ``Epoch``;
  nothing differs but the input width (merge_X's 200 vs the auxiliary PCA) and
  the hidden width (256 vs 64), and both latents are 30-dimensional, so the
  classifier and the MMD blocks serve both;
* the classifier takes ``gan_epoch`` (3) steps of its own *before* the
  generator's GAN term is read, so the generator differentiates through the
  classifier it now faces. That is what upstream's ``retain_graph`` buys; here
  the two are simply ordered, and the classifier's input gradient is read
  after its last update;
* the clip is one norm over the concatenated parameter list, so this cannot be
  two independent ``Epoch.update`` calls: ``reduce`` gives each model its own
  gradient norm and core's ``jstat`` joins them.

Everything that lives on the embedding -- three triplet objectives, the MMD
blocks, the classifier's input gradient -- is summed into one ``dz`` per model
before that model's single backward, which is what ``Epoch.backward(
dz_extra=...)`` injects. Each of those gradients has to land on arbitrary
global rows, hence core's ``srow`` (weighted row scatter-add).

Not ported, and off by default upstream: ``structure_beta`` (the manifold
preserving term) and ``ot_beta`` (unbalanced OT, 0 in the joint defaults).
``README.md`` records both in the coverage table.
"""
import numpy as np

from statools.kernels import stacame
from statools.kernels.core import Device, U, fbits
from statools.kernels.stagate_epoch import Epoch
from statools.kernels.staligner import Triplets


class JointStep:
    """One stacame joint-training epoch, resident on the GPU.

    ``x``/``aux`` are the two models' **inputs** and ``tgt_x``/``tgt_aux``
    their reconstruction targets. Upstream's joint phase is asymmetric and the
    targets are what make it so (``STACAME_trainer.py:462-502``): the joint
    model is a ``STACAME_Decoder`` fed the 500-epoch **pretrain latent** whose
    reconstruction is ``merge_X``, so model A wants ``x`` = the 30-d latent and
    ``tgt_x`` = merge_X; the auxiliary model is a plain ``STACAME`` autoencoder
    over ``obsm['X_pca']``, so ``aux`` = ``tgt_aux`` = that PCA. Passing no
    target keeps both as tied autoencoders over their own input, which is what
    this step did before the two were told apart.

    ``labels`` the species code per row, ``src``/``dst`` the one edge list both
    models share. ``mnn`` and, optionally, ``cross``/``within`` are
    ``(anchor, positive, negative)`` index triples; ``mmd_pairs`` the
    ``(own, rest)`` row blocks the MMD term draws per species each epoch --
    passed in because upstream resamples them every epoch, and a step that
    silently fixed them would be a different optimiser.
    """

    def __init__(self, x, aux, src, dst, labels, mnn, cross=None, within=None,
                 mmd_pairs=None, H=256, Ha=64, L=30, seed=42, lr=1e-3,
                 wd=1e-4, max_norm=5.0, tri_beta=5.0, species_beta=0.5,
                 within_beta=1.0, mmd_beta=5.0, gan_beta=5.0, gan_epoch=3,
                 margin=1.0, margin_species=1.0, mmd_batch=1024, dev=None,
                 tgt_x=None, tgt_aux=None, resample_mmd=False):
        self.dev = Device() if dev is None else dev
        self.lr, self.wd, self.max_norm = lr, wd, max_norm
        self.tri_beta, self.species_beta = tri_beta, species_beta
        self.within_beta, self.mmd_beta = within_beta, mmd_beta
        self.gan_beta, self.gan_epoch = gan_beta, gan_epoch
        self.terms = {}
        # both models on one device: one name space, so each pass binds first.
        # With a target, that model's fourth layer is free and its
        # reconstruction has the target's width -- upstream's
        # `STACAME_Decoder`, which takes the pretrain latent in and gives
        # merge_X back. Without one it is the tied `STACAME` encoder.
        self.A = Epoch(x, src, dst, H=H, L=L, seed=seed, wd=wd, lr=lr,
                       max_norm=max_norm, activation="sigmoid", dev=self.dev,
                       target=tgt_x)
        self.B = Epoch(aux, src, dst, H=Ha, L=L, seed=seed + 1, wd=wd, lr=lr,
                       max_norm=max_norm, activation="sigmoid", dev=self.dev,
                       target=tgt_aux)
        n = self.A.n
        stacame.attach(self.dev)
        blank = np.zeros((n, L), np.float32)
        self.tri = {
            "z_mnn": Triplets(self.dev, blank, *mnn, margin=margin, tag="tzm",
                              z_buffer=self.A.b["z"]),
            "a_mnn": Triplets(self.dev, blank, *mnn, margin=margin, tag="tam",
                              z_buffer=self.B.b["z"]),
        }
        if cross is not None:
            self.tri["z_cross"] = Triplets(self.dev, blank, *cross,
                                           margin=margin_species, tag="tzc",
                                           z_buffer=self.A.b["z"])
        if within is not None:
            self.tri["z_within"] = Triplets(self.dev, blank, *within,
                                            margin=margin, tag="tzw",
                                           z_buffer=self.A.b["z"])
        self.Dz = stacame.Discriminator(self.dev, n, L, labels, seed=seed,
                                        lr=1e-3, wd=1e-3, xin="tzm_z")
        self.Da = stacame.Discriminator(self.dev, n, L, labels, seed=seed + 1,
                                        lr=1e-3, wd=1e-3, xin="tam_z")
        # Upstream redraws these blocks *inside* the epoch loop
        # (`random.sample` per species per epoch, `STACAME_trainer.py:626-634`);
        # drawing once makes the same 986x986 contrast run for all 1,500
        # epochs. `resample_mmd` restores the per-epoch draw, with a seeded
        # generator so a run stays reproducible. Checks that pin the blocks
        # pass `mmd_pairs` and leave it off.
        self.labels_mmd, self.mmd_batch, self.resample_mmd = labels, mmd_batch, resample_mmd
        self._mmd_rng = np.random.RandomState(seed + 7)
        if mmd_pairs is None:
            mmd_pairs = self.sample_blocks(labels, mmd_batch,
                                           np.random.RandomState(seed))
        self.mmd_pairs = [(np.asarray(i1, np.uint32), np.asarray(i2, np.uint32))
                          for i1, i2 in mmd_pairs]
        self.mmd = {}
        for k, (i1, i2) in enumerate(self.mmd_pairs):
            key = (len(i1), len(i2))
            if key not in self.mmd:
                self.mmd[key] = stacame.MMD(self.dev, key[0], key[1], L)
            self._set_rows(self.mmd[key], k, i1, i2)
        self.dzA = self.dev.buf((n, L))   # d(objective)/dz: what the epoch
        self.dzB = self.dev.buf((n, L))   # hands the backward, and what the
        self.dzCA = self.dev.buf((n, L))  # torch diff compares
        self.dzCB = self.dev.buf((n, L))
        self.dzTA = self.dev.buf((n, L))
        self.dzTB = self.dev.buf((n, L))
        self.jstat = self.dev.buf(4)
        self.dev.register({"dzA": self.dzA, "dzB": self.dzB,
                           "dzCA": self.dzCA, "dzCB": self.dzCB,
                           "dzTA": self.dzTA, "dzTB": self.dzTB,
                           "statA": self.A.b["stat"], "statB": self.B.b["stat"],
                           "jstat": self.jstat})

    @staticmethod
    def sample_blocks(labels, batch, rng):
        """Per species: ``batch`` rows of it and ``batch`` rows outside it.

        Upstream draws these with ``random.sample`` inside the epoch loop, so
        the caller resamples when it wants the same behaviour; the blocks are
        arguments, not state.
        """
        labels = np.asarray(labels)
        out = []
        for c in np.unique(labels):
            own = np.flatnonzero(labels == c)
            rest = np.flatnonzero(labels != c)
            if rest.size == 0:
                continue
            out.append((rng.choice(own, min(batch, own.size), replace=False),
                        rng.choice(rest, min(batch, rest.size), replace=False)))
        return out

    # ---- the step ------------------------------------------------------
    def step(self, update=True, *, report=True):
        dev, A, B = self.dev, self.A, self.B
        n, L = A.n, A.L
        A.bind()
        A.forward()
        B.bind()
        B.forward()
        z = dev.read("z", (n, L), A.b)
        az = dev.read("z", (n, L), B.b)
        self._clear(self.dzA, n * L * 4)
        self._clear(self.dzB, n * L * 4)
        self._clear(self.dzCA, n * L * 4)
        self._clear(self.dzCB, n * L * 4)
        self.terms = {}
        # -- the classifiers move first, then the generator is handed their
        # input gradient as it now stands
        # Discriminators and triplets read A/B through the fixed aliases
        # registered by Triplets. Only the MMD row draws need host arrays.
        for _ in range(self.gan_epoch):
            self.Dz.step()
            # Upstream backwards the discriminator's cross-entropy through the
            # live `z` with retain_graph (STACAME_trainer.py:721-733), so that
            # gradient also lands on the generators and the epoch's single
            # `optimizer.step()` applies it. Weight 1.0 -- loss_D is a plain
            # cross-entropy, not scaled by gan_beta.
            self._wadd("dz", "dzCA", 1.0, self.Dz.b)
            self.Da.step()
            self._wadd("dz", "dzCB", 1.0, self.Da.b)
        self.Dz.step(update=False)
        self.Da.step(update=False)
        if report:
            self.terms["gan"] = -(self.Dz.loss() + self.Da.loss())
        self._wadd("dz", "dzA", -self.gan_beta, self.Dz.b)
        self._wadd("dz", "dzB", -self.gan_beta, self.Da.b)
        # -- the triplet objectives
        for key, dst, w in (("z_mnn", "dzA", self.tri_beta),
                            ("a_mnn", "dzB", self.tri_beta),
                            ("z_cross", "dzA", self.species_beta),
                            ("z_within", "dzA", self.within_beta)):
            if key not in self.tri:
                continue
            t = self.tri[key]
            value = t.grad_resident(report=report)
            if report:
                self.terms[key] = value
            self._wadd(f"{t.tag}_dz", dst, w, t._scope)
        # -- MMD blocks: one object per block shape, used for both latents
        if self.resample_mmd:
            self.mmd_pairs = [
                (np.asarray(i1, np.uint32), np.asarray(i2, np.uint32))
                for i1, i2 in self.sample_blocks(self.labels_mmd, self.mmd_batch,
                                                 self._mmd_rng)]
            # The value is computed on these rows, so the gradient must be
            # scattered to these rows: the buffers the scatter reads are the
            # same ones the loss does not. Uploading them once at construction
            # sent every epoch after the first to the *first* draw's rows.
            for k, (i1, i2) in enumerate(self.mmd_pairs):
                self._set_rows(self.mmd[(len(i1), len(i2))], k, i1, i2)
        self.terms["mmd"] = 0.0
        for k, (i1, i2) in enumerate(self.mmd_pairs):
            m = self.mmd[(len(i1), len(i2))]
            for v, dst in ((z, "dzA"), (az, "dzB")):
                m.set_inputs(v[i1], v[i2])
                m.run()
                if report:
                    self.terms["mmd"] += m.value()
                self._srow(m.b, f"i1_{k}", "dx", dst, self.mmd_beta, len(i1))
                self._srow(m.b, f"i2_{k}", "dy", dst, self.mmd_beta, len(i2))
        # -- one backward per model, with the summed objective on its embedding.
        # dzT is dzA plus the discriminator steps' contribution: in torch those
        # are separate backwards whose gradients accumulate on the parameters,
        # so the parameter gradient is the one of the sum while the objective's
        # own dz -- what the tool compares -- stays dzA.
        self._clear(self.dzTA, n * L * 4)
        self._clear(self.dzTB, n * L * 4)
        self._wadd("dzA", "dzTA", 1.0, None)
        self._wadd("dzCA", "dzTA", 1.0, None)
        self._wadd("dzB", "dzTB", 1.0, None)
        self._wadd("dzCB", "dzTB", 1.0, None)
        A.bind()
        A.backward(dz_extra="dzTA")
        B.bind()
        B.backward(dz_extra="dzTB")
        if not update:
            return
        A.reduce("statA")
        B.reduce("statB")
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        dev.dispatch(cp, "jstat", ["statA", "statB", "jstat"],
                     U(fbits(self.max_norm)), 1)
        cp.end()
        dev.submit(enc)
        A.apply("jstat")
        B.apply("jstat")

    # ---- device plumbing -----------------------------------------------
    def _set_rows(self, m, k, i1, i2):
        """Put this epoch's row indices where the scatter reads them.

        The pair sizes are fixed by ``mmd_batch``, so the buffers are reused
        and overwritten; allocating a new one per epoch would leak one pair of
        ``uint32`` buffers into wgpu's cache every step.
        """
        for tag, idx in ((f"i1_{k}", i1), (f"i2_{k}", i2)):
            buf = m.b.get(tag)
            if buf is not None and getattr(buf, "size", 0) >= idx.nbytes:
                self.dev.queue.write_buffer(buf, 0, idx.tobytes())
            else:
                m.b[tag] = self.dev.up(idx)

    def _clear(self, buf, nbytes):
        enc = self.dev.create_command_encoder()
        enc.clear_buffer(buf, 0, nbytes)
        self.dev.submit(enc)

    def _wadd(self, src, dst, w, scope):
        """dst += w * src, resolved with ``scope`` for the source."""
        length = self.A.n * self.A.L
        enc = self.dev.create_command_encoder()
        cp = self.dev.pass_(enc)
        self.dev.dispatch(cp, "wadd", [src, dst], U(length, fbits(w)),
                          (length + 63) // 64, scope=scope)
        cp.end()
        self.dev.submit(enc)

    def _srow(self, scope, idx, src, dst, w, rows):
        """dst[idx[i], :] += w * src[i, :]."""
        enc = self.dev.create_command_encoder()
        cp = self.dev.pass_(enc)
        self.dev.dispatch(cp, "srow", [idx, src, dst],
                          U(rows, self.A.L, fbits(w)), (rows + 63) // 64,
                          scope=scope)
        cp.end()
        self.dev.submit(enc)

    # ---- readouts ------------------------------------------------------
    def total(self):
        """The weighted objective, as upstream's ``loss`` reads it."""
        if "gan" not in self.terms:
            raise RuntimeError("step(report=True) required for objective readout")
        t = self.terms
        return (t.get("gan", 0.0) * self.gan_beta
                + t.get("mmd", 0.0) * self.mmd_beta
                + t.get("z_mnn", 0.0) * self.tri_beta
                + t.get("a_mnn", 0.0) * self.tri_beta
                + t.get("z_cross", 0.0) * self.species_beta
                + t.get("z_within", 0.0) * self.within_beta)

    def loss(self):
        """Reconstruction mean plus the terms above, as ``final`` left it."""
        a = self.dev.read("statA", (4,))
        b = self.dev.read("statB", (4,))
        return float(a[0] + b[0]) + self.total()

    def clip(self):
        """The joint clip factor, its norm, and the summed reconstruction."""
        s = self.dev.read("jstat", (4,))
        return float(s[2]), float(s[1]), float(s[0])

    def stats(self):
        """Reconstruction means and per-model gradient norms, without stepping.

        ``reduce`` only writes three floats; calling it on its own is how a
        caller reads what the last backward produced.
        """
        self.A.bind()
        self.A.reduce("statA")
        self.B.bind()
        self.B.reduce("statB")
        a = self.dev.read("statA", (4,))
        b = self.dev.read("statB", (4,))
        return float(a[0] + b[0]), float(a[1]), float(b[1])

    def grads(self, which="A"):
        ep = self.A if which == "A" else self.B
        shape = ep.grad_shape()
        return {k: self.dev.read(k, shape[k], ep.grad) for k in ep.grad}

    def params(self, which="A"):
        ep = self.A if which == "A" else self.B
        return {k: self.dev.read(k, ep.shape[k], ep.p) for k in ep.p}

    def latent(self, which="A"):
        ep = self.A if which == "A" else self.B
        return self.dev.read("z", (ep.n, ep.L), ep.b)
