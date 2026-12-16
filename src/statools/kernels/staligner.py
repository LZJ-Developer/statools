"""staligner: the stagate autoencoder plus a cross-section triplet term.

The reconstruction step is ``Epoch`` unchanged; what is added is one objective
that lives on the embedding:

    loss = mse(rec, x) + TripletMarginLoss(margin, p=2, mean)(z[a], z[p], z[n])

Its gradient joins the reconstruction's at ``z`` before the encoder is
differentiated, so the epoch still has a single backward pass -- that is what
``Epoch.backward(dz_extra=...)`` is for.

Two details that change the number, kept on purpose:

* torch's ``pairwise_distance`` adds ``eps`` (1e-6) **inside** the norm, so the
  distance is ``||a - p + eps||_2``, not ``||a - p||_2 + eps``;
* ``TripletMarginLoss`` clamps at zero, so a triplet already further apart than
  ``margin`` sends no gradient at all.

The triplets are data, not model: the caller supplies the three index arrays.
Evaluate every triplet once in stable anchor order. Three permutations let
each spot gather its gradients in the original role-specific summation order,
without float atomics or three copies of the gradient matrices.
"""
import numpy as np

from statools.kernels.core import U, fbits


class Triplets:
    def __init__(self, dev, z, anchor, positive, negative, margin=1.0, eps=1e-6,
                 tag="tri", *, z_buffer=None):
        self.dev = dev
        self.n, self.L = z.shape
        self.T = len(anchor)
        self._owns_z = z_buffer is None
        self.margin, self.eps = margin, eps
        self.b = {"z": (dev.up(np.ascontiguousarray(z, np.float32))
                        if z_buffer is None else z_buffer),
                  "dz": dev.buf((self.n, self.L)),
                  "loss": dev.buf(1)}
        idx = {"a": np.asarray(anchor), "p": np.asarray(positive),
               "n": np.asarray(negative)}
        # Keep the loss reduction in its historical stable anchor order.
        anchor_order = np.argsort(idx["a"], kind="stable")
        inverse = np.empty(self.T, np.uint32)
        inverse[anchor_order] = np.arange(self.T, dtype=np.uint32)
        for role, ids in idx.items():
            order = anchor_order if role == "a" else np.argsort(ids, kind="stable")
            self.b[f"{role}_o"] = dev.up(inverse[order])
            self.b[f"i{role}"] = dev.up(ids[anchor_order].astype(np.uint32))
            counts = np.bincount(ids, minlength=self.n)
            hi = np.concatenate([[0], np.cumsum(counts)]).astype(np.uint32)
            self.b[f"{role}_r0"] = dev.up(hi[:-1])
            self.b[f"{role}_r1"] = dev.up(hi[1:])
            self.b[f"g{role}"] = dev.buf((self.T, self.L))
        self.b["part"] = dev.buf(self.T)
        self._scope = dict(self.b)
        # a prefixed alias in the global space, so the epoch can be handed
        # the buffer by name: Epoch.backward(dz_extra="tri_dz"). ``tag`` keeps
        # several triplet sets on one device apart (stacame runs four).
        self.tag = tag
        dev.register({f"{tag}_{k}": v for k, v in self.b.items()})

    def release(self):
        """Drop an old MNN set without unbinding its encoder's embedding."""
        self.dev.forget([v for k, v in self.b.items() if k != "z" or self._owns_z])
        for key, buf in self.b.items():
            name = f"{self.tag}_{key}"
            if self.dev.names.get(name) is buf:
                del self.dev.names[name]
        self.b.clear()
        self._scope.clear()

    def grad(self, z):
        """Accumulates d(triplet term)/dz into ``dz`` and returns its value.

        Owns its encoder and submits before reading the loss: handing the caller
        a pass to fill in invites reading a buffer the GPU has not written yet.
        """
        if not self._owns_z:
            raise ValueError("use grad_resident() with a bound embedding")
        dev = self.dev
        dev.queue.write_buffer(self.b["z"], 0,
                               np.ascontiguousarray(z, np.float32).tobytes())
        return self.grad_resident()

    def grad_resident(self, *, report=True):
        """Differentiate the bound embedding in place on the device."""
        dev = self.dev
        enc = dev.create_command_encoder()
        enc.clear_buffer(self.b["dz"], 0, self.n * self.L * 4)
        cp = dev.pass_(enc)
        # one workgroup per triplet, and the grid caps at 65,535 workgroups:
        # the shader's own loop steps by the group count (p.e), so a triplet
        # set above the cap (twelve sections at k=100 give ~470k) is swept in
        # passes instead of failing the dispatch
        grp = min(65535, self.T)
        uni = U(self.T, self.L, fbits(self.margin), fbits(self.eps), grp)
        dev.dispatch(cp, "tri", ["z", "ia", "ip", "in", "ga", "gp", "gn", "part"],
                     uni, grp, scope=self._scope)
        for role in ("a", "p", "n"):
            dev.dispatch(cp, "rsum",
                         [f"g{role}", f"{role}_r0", f"{role}_r1", "dz", f"{role}_o"],
                         U(self.n, self.L), self.n, scope=self._scope)
        if report:
            dev.dispatch(cp, "sumv", ["part", "loss"],
                         U(self.T), 1, scope=self._scope)
        cp.end()
        dev.submit(enc)
        if not report:
            return None
        return float(self.dev.read("loss", (1,), self._scope)[0])

    def dz(self):
        return self.dev.read("dz", (self.n, self.L), self._scope)


def reference(z, anchor, positive, negative, margin=1.0, eps=1e-6):
    """float64, straight from torch.nn.TripletMarginLoss(p=2, reduction='mean')."""
    z = np.asarray(z, np.float64)
    a, p, n = z[anchor], z[positive], z[negative]
    dap = np.sqrt(((a - p + eps) ** 2).sum(1))
    dan = np.sqrt(((a - n + eps) ** 2).sum(1))
    act = np.maximum(0.0, margin + dap - dan)
    loss = act.mean()
    T = a.shape[0]
    w = (act > 0).astype(np.float64) / T
    ea = (a - p + eps) / dap[:, None]
    en = (a - n + eps) / dan[:, None]
    dz = np.zeros_like(z)
    # the anchor's gradient has both distances in it: it is pushed away from
    # the positive *and* pulled towards the negative
    np.add.at(dz, anchor, w[:, None] * (ea - en))
    np.add.at(dz, positive, -w[:, None] * ea)
    np.add.at(dz, negative, w[:, None] * en)
    return loss, dz
