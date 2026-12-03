"""``MLP``: the encoder/generator shape shared by E_A, E_B, G_A and G_B."""
import numpy as np

from statools.kernels.core import Device, U, fbits


# ---------------------------------------------------------------- E and G
class MLP:
    """``encoder`` (networks.py:10-26) and ``generator`` (networks.py:28-44).

    The two classes differ only in which way round their layers are: both are
    ``relu(x @ W1.T + b1) @ W2.T + b2`` with ``W1`` (512, d_in) and ``W2``
    (d_out, 512), every W and b drawn N(0, 0.1) in upstream's order (W then b,
    layer 1 then layer 2), and ReLU on the hidden layer only -- the output
    layer is linear, so the generator's output is a reconstruction with no
    sigmoid and the encoder's is the latent. The encoder is (npcs -> n_latent)
    and the generator is (n_latent -> n_input); with n_latent == npcs == 20
    they are the same shape, which is why one class serves all four.

    The backward accumulates into the parameter gradients (the caller clears
    them once per step) and leaves ``dX`` -- this net's input gradient -- in a
    per-call buffer, because every one of the four is differentiated several
    times per iteration and its input gradient is another net's output
    gradient.
    """

    def __init__(self, dev: Device, n, name, d_in, d_out, scope, tags,
                 seed=0, H=512):
        self.dev = dev
        self.n, self.name = int(n), name
        self.d_in, self.d_out, self.H = int(d_in), int(d_out), int(H)
        self.s = scope
        rng = np.random.RandomState(seed)
        self.init = {
            "W1": rng.normal(0.0, 0.1, (self.H, self.d_in)).astype(np.float32),
            "b1": rng.normal(0.0, 0.1, self.H).astype(np.float32),
            "W2": rng.normal(0.0, 0.1, (self.d_out, self.H)).astype(np.float32),
            "b2": rng.normal(0.0, 0.1, self.d_out).astype(np.float32)}
        self.shape = {k: v.shape for k, v in self.init.items()}
        for k, v in self.init.items():
            scope[self.nm(k)] = dev.up(v)
            for pre in ("g", "m_", "v_"):
                scope[self.nm(pre + k)] = dev.buf(v.shape)
        scope[self.nm("tmpb1")] = dev.buf(self.H)
        scope[self.nm("tmpb2")] = dev.buf(self.d_out)
        self.xin = {}
        for t in tags:
            for suf, shp in (("pre1", (self.n, self.H)),
                             ("h1", (self.n, self.H)),
                             ("dh", (self.n, self.H)),
                             ("dX", (self.n, self.d_in))):
                scope[self.nm(t + suf)] = dev.buf(shp)

    def nm(self, k):
        return f"{self.name}_{k}"

    def forward(self, cp, tag, xname, oname):
        """``oname`` (in the shared scope) = relu(x @ W1.T + b1) @ W2.T + b2."""
        dev, n, H, d_in, d_out = self.dev, self.n, self.H, self.d_in, self.d_out
        gh, sh = dev.grid(n * H)
        go, so = dev.grid(n * d_out)
        pre, h = self.nm(tag + "pre1"), self.nm(tag + "h1")
        self.xin[tag] = xname
        dev.gemm(cp, xname, self.nm("W1"), pre, n, H, d_in, A=(d_in, 1),
                 B=(1, d_in), scope=self.s)
        dev.dispatch(cp, "bias", [self.nm("b1"), pre], U(n * H, H, sh), gh,
                     scope=self.s)
        dev.dispatch(cp, "act", [pre, h], U(n * H, 0, sh), gh, scope=self.s)
        dev.gemm(cp, h, self.nm("W2"), oname, n, d_out, H, A=(H, 1), B=(1, H),
                 scope=self.s)
        dev.dispatch(cp, "bias", [self.nm("b2"), oname],
                     U(n * d_out, d_out, so), go, scope=self.s)

    def backward(self, cp, tag, gname):
        """Accumulate dL/dparam and leave dL/dx in ``<name>_<tag>_dX``."""
        dev, n, H, d_in, d_out = self.dev, self.n, self.H, self.d_in, self.d_out
        gh, sh = dev.grid(n * H)
        pre, h, dh = (self.nm(tag + "pre1"), self.nm(tag + "h1"),
                      self.nm(tag + "dh"))
        xname = self.xin[tag]
        # dW2 += g^T h1, db2 += sum_rows g          (torch: (n, d_out) -> (d_out,))
        # A is g as stored (n, d_out) read transposed: M is d_out, K is n
        dev.gemm(cp, gname, h, self.nm("gW2"), d_out, H, n, A=(1, d_out),
                 B=(H, 1), acc=1, scope=self.s)
        dev.dispatch(cp, "colsum", [gname, self.nm("tmpb2")], U(n, d_out),
                     d_out, scope=self.s)
        dev.dispatch(cp, "vadd", [self.nm("gb2"), self.nm("tmpb2")],
                     U(d_out, 0, ((d_out + 63) // 64) * 64),
                     (d_out + 63) // 64, scope=self.s)
        # dh1 = g @ W2, then the relu mask applied in place
        dev.gemm(cp, gname, self.nm("W2"), dh, n, H, d_out, A=(d_out, 1),
                 B=(H, 1), scope=self.s)
        dev.dispatch(cp, "actg", [pre, h, dh], U(n * H, 0, sh), gh,
                     scope=self.s)
        dev.gemm(cp, dh, xname, self.nm("gW1"), H, d_in, n, A=(1, H),
                 B=(d_in, 1), acc=1, scope=self.s)
        dev.dispatch(cp, "colsum", [dh, self.nm("tmpb1")], U(n, H), H,
                     scope=self.s)
        dev.dispatch(cp, "vadd", [self.nm("gb1"), self.nm("tmpb1")],
                     U(H, 0, ((H + 63) // 64) * 64), (H + 63) // 64,
                     scope=self.s)
        dev.gemm(cp, dh, self.nm("W1"), self.nm(tag + "dX"), n, d_in, H,
                 A=(H, 1), B=(d_in, 1), scope=self.s)

    def adam(self, cp, t, lr):
        """One torch.optim.Adam(lr, weight_decay=0) step, bias-corrected at t."""
        c1, c2 = 1 - 0.9 ** t, 1 - 0.999 ** t
        for k in ("W1", "b1", "W2", "b2"):
            ln = int(np.prod(self.shape[k]))
            self.dev.dispatch(
                cp, "adam", [self.nm(k), self.nm("m_" + k),
                             self.nm("v_" + k), self.nm("g" + k), "stat"],
                U(ln, fbits(lr), 0, fbits(c1), fbits(c2)),
                (ln + 63) // 64, scope=self.s)

    def params(self):
        return {k: self.dev.read(self.nm(k), self.shape[k], self.s)
                for k in self.shape}

    def grads(self):
        return {k: self.dev.read(self.nm("g" + k), self.shape[k], self.s)
                for k in self.shape}
