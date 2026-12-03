"""``Discriminator``: the multi-class head and the cross-entropy that trains it."""
import numpy as np

from statools.kernels.core import Device, U, fbits


class Discriminator:
    """``MultiClassDiscriminator`` plus the cross-entropy that trains it."""

    HIDDEN = 256

    def __init__(self, dev: Device, n, n_in, labels, n_class=None, seed=0,
                 lr=1e-3, wd=1e-3, xin=None):
        self.dev = dev
        self.n, self.n_in = int(n), int(n_in)
        y = np.asarray(labels, np.uint32)
        self.n_class = int(n_class if n_class is not None else y.max() + 1)
        assert y.shape == (self.n,), y.shape
        assert y.max() < self.n_class, (y.max(), self.n_class)
        self.lr, self.wd, self.t = lr, wd, 0
        H, C, d = self.HIDDEN, self.n_class, self.n_in
        self.H = H
        rng = np.random.RandomState(seed)
        # MultiClassDiscriminator.__init__: normal_(0, 0.1) for W_1/b_1 then
        # W_3/b_3, in that order, shapes (out, in) as torch holds them
        self.init = {"W1": rng.normal(0.0, 0.1, (H, d)).astype(np.float32),
                     "b1": rng.normal(0.0, 0.1, H).astype(np.float32),
                     "W3": rng.normal(0.0, 0.1, (C, H)).astype(np.float32),
                     "b3": rng.normal(0.0, 0.1, C).astype(np.float32)}
        b = {"y": dev.up(y),
             "stat": dev.up(np.array([0.0, 0.0, 1.0], np.float32)),
             "pre1": dev.buf((self.n, H)), "h": dev.buf((self.n, H)),
             "logits": dev.buf((self.n, C)), "dlogits": dev.buf((self.n, C)),
             "rowloss": dev.buf(self.n), "loss": dev.buf(1),
             "dh": dev.buf((self.n, H)), "dz": dev.buf((self.n, d))}
        for k, v in self.init.items():
            b[k] = dev.up(v)
            for tag in ("g", "m_", "v_"):
                b[tag + k] = dev.buf(v.shape)
        self.b = b
        if xin is None:
            b["disc_x"] = dev.buf((self.n, d))
            self.xin = "disc_x"
        else:
            # a name the caller registered: the generator's live z, so the
            # discriminator reads the embedding where it already is
            self.xin = xin

    def set_input(self, z):
        self.dev.queue.write_buffer(self.b["disc_x"], 0,
                                    np.ascontiguousarray(z, np.float32).tobytes())

    def step(self, update=True, stop="all"):
        """Forward, backward and (by default) one Adam step, in one encoder."""
        dev, b = self.dev, self.b
        n, H, C, d = self.n, self.H, self.n_class, self.n_in
        gh, sh = dev.grid(n * H)
        gc, sc = dev.grid(n * C)
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        dev.gemm(cp, self.xin, "W1", "pre1", n, H, d, A=(d, 1), B=(1, d),
                 scope=b)
        dev.dispatch(cp, "bias", ["b1", "pre1"], U(n * H, H, sh), gh, scope=b)
        dev.dispatch(cp, "act", ["pre1", "h"], U(n * H, 0, sh), gh, scope=b)
        dev.gemm(cp, "h", "W3", "logits", n, C, H, A=(H, 1), B=(1, H),
                 scope=b)
        dev.dispatch(cp, "bias", ["b3", "logits"], U(n * C, C, sc), gc,
                     scope=b)
        # F.cross_entropy(mean): the gradient falls out of the same pass as
        # the per-row loss, and `sumv` over the rows is the mean
        dev.dispatch(cp, "celoss", ["logits", "y", "dlogits", "rowloss"],
                     U(n, C, fbits(1.0 / n)), n, scope=b)
        dev.dispatch(cp, "sumv", ["rowloss", "loss"], U(n), 1, scope=b)
        if stop == "forward":
            cp.end()
            dev.submit(enc)
            return
        dev.gemm(cp, "dlogits", "h", "gW3", C, H, n, A=(1, C), B=(H, 1),
                 scope=b)
        dev.dispatch(cp, "colsum", ["dlogits", "gb3"], U(n, C), C, scope=b)
        dev.gemm(cp, "dlogits", "W3", "dh", n, H, C, A=(C, 1), B=(H, 1),
                 scope=b)
        dev.dispatch(cp, "actg", ["pre1", "h", "dh"], U(n * H, 0, sh), gh,
                     scope=b)
        dev.gemm(cp, "dh", self.xin, "gW1", H, d, n, A=(1, H), B=(d, 1),
                 scope=b)
        dev.dispatch(cp, "colsum", ["dh", "gb1"], U(n, H), H, scope=b)
        # dL/dz, left resident for the generator's backward
        dev.gemm(cp, "dh", "W1", "dz", n, d, H, A=(H, 1), B=(d, 1), scope=b)
        if update:
            self.t += 1
            c1, c2 = 1 - 0.9 ** self.t, 1 - 0.999 ** self.t
            for k in ("W1", "b1", "W3", "b3"):
                ln = int(np.prod(self.init[k].shape))
                dev.dispatch(cp, "adam", [k, "m_" + k, "v_" + k, "g" + k,
                                          "stat"],
                             U(ln, fbits(self.lr), fbits(self.wd), fbits(c1),
                               fbits(c2)), (ln + 63) // 64, scope=b)
        cp.end()
        dev.submit(enc)

    # ---- readouts -----------------------------------------------------
    def logits(self):
        return self.dev.read("logits", (self.n, self.n_class), self.b)

    def loss(self):
        return float(self.dev.read("loss", (1,), self.b)[0])

    def grads(self):
        """{W1, b1, W3, b3} in the layout of the parameters they belong to."""
        return {k: self.dev.read("g" + k, self.init[k].shape, self.b)
                for k in self.init}

    def params(self):
        """The live weights, as the optimiser left them."""
        return {k: self.dev.read(k, self.init[k].shape, self.b)
                for k in self.init}

    def input_grad(self):
        """dL/dz, the buffer the generator's backward consumes."""
        return self.dev.read("dz", (self.n, self.n_in), self.b)


__all__ = ["Discriminator"]
