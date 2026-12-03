"""``Discriminator``: one D on two inputs, both GAN regimes."""
import numpy as np

from statools.kernels.core import Device, U, fbits


# ---------------------------------------------------------------- D_A
class Discriminator:
    """``discriminator`` applied to two inputs, plus both GAN regimes.

    One instance is ``D_A`` in ``loss_D_A``: it scores ``x_A`` and ``x_BtoA``,
    sums the two rows, and its parameter gradients accumulate from both
    inputs. The weights are torch-layout ``(out, in)`` and every GEMM below
    reads them through the strides that layout implies.
    """

    def __init__(self, dev: Device, n, n_in=20, seed=0, H=512, lr=1e-3):
        # attach is defined by the package; a module-level import would cycle.
        from statools.kernels.stalocator import attach
        attach(dev)
        self.dev = dev
        self.n, self.n_in, self.H, self.lr = int(n), int(n_in), int(H), lr
        self.t = 0
        rng = np.random.RandomState(seed)
        # networks.py:52-59: W then b, each N(0, 0.1), shapes (out, in)
        shapes = {"W1": (H, self.n_in), "b1": (H,), "W2": (H, H), "b2": (H,),
                  "W3": (1, H), "b3": (1,)}
        self.init = {}
        for k in ("W1", "b1", "W2", "b2", "W3", "b3"):
            self.init[k] = rng.normal(0.0, 0.1, shapes[k]).astype(np.float32)
        self.shape = shapes

        n, d, H = self.n, self.n_in, self.H
        b = {"xr": dev.buf((n, d)), "xf": dev.buf((n, d)),
             "stat": dev.up(np.array([0.0, 0.0, 1.0], np.float32))}
        for k, sh in shapes.items():
            b[k] = dev.up(self.init[k])
            b["g" + k] = dev.buf(sh)
            b["m_" + k] = dev.buf(sh)
            b["v_" + k] = dev.buf(sh)
        for p in ("r", "f"):
            for nm, sh in (("pre1", (n, H)), ("h1", (n, H)),
                           ("pre2", (n, H)), ("h2", (n, H)),
                           ("s", (n, 1)), ("z", (n, 1))):
                b[p + nm] = dev.buf(sh)
            b["dh2_" + p] = dev.buf((n, H))
            b["dpre2_" + p] = dev.buf((n, H))
            b["dh1_" + p] = dev.buf((n, H))
            b["dpre1_" + p] = dev.buf((n, H))
            b["dx" + p] = dev.buf((n, d))
        for reg in ("wu", "mg"):
            for p in ("r", "f"):
                b[f"rl_{reg}_{p}"] = dev.buf((n,))
                b[f"dz_{reg}_{p}"] = dev.buf((n, 1))
                b[f"ds_{reg}_{p}"] = dev.buf((n, 1))
                b[f"sum_{reg}_{p}"] = dev.buf(1)
        b.update({"gb3": dev.buf(1), "gb3f": dev.buf(1),
                  "gb2": dev.buf(H), "gb2f": dev.buf(H),
                  "gb1": dev.buf(H), "gb1f": dev.buf(H)})
        # the generator's re-forward after D's step, kept apart from the
        # pre-step tensors so the ordering witness has both
        for nm, sh in (("q_pre1", (n, H)), ("q_h1", (n, H)),
                       ("q_pre2", (n, H)), ("q_h2", (n, H)),
                       ("q_s", (n, 1)), ("q_z", (n, 1)),
                       ("q_dh2", (n, H)), ("q_dpre2", (n, H)),
                       ("q_dh1", (n, H)), ("q_dpre1", (n, H))):
            b[nm] = dev.buf(sh)
        b.update({"q_rl": dev.buf(n), "q_dz": dev.buf((n, 1)),
                  "q_ds": dev.buf((n, 1)), "q_sum": dev.buf(1),
                  "q_dx": dev.buf((n, d))})
        self.b = b

    # ---- one encoder: forward, both regimes, backward -----------------
    def _fwd(self, cp, p, x):
        dev, b, n, H, d = self.dev, self.b, self.n, self.H, self.n_in
        gh, sh = dev.grid(n * H)
        gs, ss = dev.grid(n)
        dev.gemm(cp, x, "W1", p + "pre1", n, H, d, A=(d, 1), B=(1, d),
                 scope=b)
        dev.dispatch(cp, "bias", ["b1", p + "pre1"], U(n * H, H, sh), gh,
                     scope=b)
        dev.dispatch(cp, "act", [p + "pre1", p + "h1"], U(n * H, 0, sh), gh,
                     scope=b)
        dev.gemm(cp, p + "h1", "W2", p + "pre2", n, H, H, A=(H, 1), B=(1, H),
                 scope=b)
        dev.dispatch(cp, "bias", ["b2", p + "pre2"], U(n * H, H, sh), gh,
                     scope=b)
        dev.dispatch(cp, "act", [p + "pre2", p + "h2"], U(n * H, 0, sh), gh,
                     scope=b)
        dev.gemm(cp, p + "h2", "W3", p + "s", n, 1, H, A=(H, 1), B=(1, 1),
                 scope=b)
        dev.dispatch(cp, "bias", ["b3", p + "s"], U(n, 1, ss), gs, scope=b)
        # networks.py:65: the clamp is in the forward, so everything downstream
        # (loss, generator term, D_score) sees the clamped tensor
        dev.dispatch(cp, "stal_clamp", [p + "s", p + "z"],
                     U(n, fbits(-50.0), fbits(50.0), ss), gs, scope=b)

    def _gan(self, cp, z, rl, dz, sign, margin, p):
        dev, n = self.dev, self.n
        g, s = dev.grid(n)
        dev.dispatch(cp, "stal_gan", [z, rl, dz],
                     U(n, sign, s, 1 if margin else 0,
                       fbits(-5.0), fbits(5.0), fbits(1.0 / n)), g,
                     scope=self.b)
        dev.dispatch(cp, "sumv", [rl, "sum_" + p], U(n), 1, scope=self.b)

    def losses(self, cp):
        """Both regimes on both inputs, and the +-50 mask into ds_*."""
        dev, n = self.dev, self.n
        b = self.b
        for reg, margin in (("wu", False), ("mg", True)):
            self._gan(cp, "rz", f"rl_{reg}_r", f"dz_{reg}_r", 0, margin,
                      f"{reg}_r")
            self._gan(cp, "fz", f"rl_{reg}_f", f"dz_{reg}_f", 1, margin,
                      f"{reg}_f")
            g, s = dev.grid(n)
            for p in ("r", "f"):
                dev.dispatch(cp, "stal_clampg", [p + "s", f"dz_{reg}_{p}",
                                                 f"ds_{reg}_{p}"],
                             U(n, fbits(-50.0), fbits(50.0), s), g, scope=b)

    def backward(self, cp, reg):
        """d(loss_D_A)/d(params, inputs) for one regime. Weights are shared,
        so each GEMM accumulates both inputs' contributions."""
        dev, b, n, H, d = self.dev, self.b, self.n, self.H, self.n_in
        gh, sh = dev.grid(n * H)
        sr, sf = f"ds_{reg}_r", f"ds_{reg}_f"
        # score layer: s = h2 @ W3^T + b3
        dev.gemm(cp, sr, "rh2", "gW3", 1, H, n, A=(1, 1), B=(H, 1), acc=0,
                 scope=b)
        dev.gemm(cp, sf, "fh2", "gW3", 1, H, n, A=(1, 1), B=(H, 1), acc=1,
                 scope=b)
        dev.dispatch(cp, "colsum", [sr, "gb3"], U(n, 1), 1, scope=b)
        dev.dispatch(cp, "colsum", [sf, "gb3f"], U(n, 1), 1, scope=b)
        dev.dispatch(cp, "vadd", ["gb3", "gb3f"], U(1, 0, 64), 1, scope=b)
        dev.gemm(cp, sr, "W3", "dh2_r", n, H, 1, A=(1, 1), B=(H, 1), acc=0,
                 scope=b)
        dev.gemm(cp, sf, "W3", "dh2_f", n, H, 1, A=(1, 1), B=(H, 1), acc=0,
                 scope=b)
        for p in ("r", "f"):
            dev.dispatch(cp, "scale", [f"dh2_{p}", f"dpre2_{p}"],
                         U(n * H, fbits(1.0), fbits(0.0), sh), gh, scope=b)
            dev.dispatch(cp, "actg", [p + "pre2", p + "h2", f"dpre2_{p}"],
                         U(n * H, 0, sh), gh, scope=b)
        # hidden layer 2: dW2 = dpre2^T @ h1
        dev.gemm(cp, "dpre2_r", "rh1", "gW2", H, H, n, A=(1, H), B=(H, 1),
                 acc=0, scope=b)
        dev.gemm(cp, "dpre2_f", "fh1", "gW2", H, H, n, A=(1, H), B=(H, 1),
                 acc=1, scope=b)
        dev.dispatch(cp, "colsum", ["dpre2_r", "gb2"], U(n, H), H, scope=b)
        dev.dispatch(cp, "colsum", ["dpre2_f", "gb2f"], U(n, H), H, scope=b)
        dev.dispatch(cp, "vadd", ["gb2", "gb2f"],
                     U(H, 0, ((H + 63) // 64) * 64), (H + 63) // 64,
                     scope=b)
        dev.gemm(cp, "dpre2_r", "W2", "dh1_r", n, H, H, A=(H, 1), B=(H, 1),
                 acc=0, scope=b)
        dev.gemm(cp, "dpre2_f", "W2", "dh1_f", n, H, H, A=(H, 1), B=(H, 1),
                 acc=0, scope=b)
        for p in ("r", "f"):
            dev.dispatch(cp, "scale", [f"dh1_{p}", f"dpre1_{p}"],
                         U(n * H, fbits(1.0), fbits(0.0), sh), gh, scope=b)
            dev.dispatch(cp, "actg", [p + "pre1", p + "h1", f"dpre1_{p}"],
                         U(n * H, 0, sh), gh, scope=b)
        # input layer: dW1 = dpre1^T @ x
        dev.gemm(cp, "dpre1_r", "xr", "gW1", H, d, n, A=(1, H), B=(d, 1),
                 acc=0, scope=b)
        dev.gemm(cp, "dpre1_f", "xf", "gW1", H, d, n, A=(1, H), B=(d, 1),
                 acc=1, scope=b)
        dev.dispatch(cp, "colsum", ["dpre1_r", "gb1"], U(n, H), H, scope=b)
        dev.dispatch(cp, "colsum", ["dpre1_f", "gb1f"], U(n, H), H, scope=b)
        dev.dispatch(cp, "vadd", ["gb1", "gb1f"],
                     U(H, 0, ((H + 63) // 64) * 64), (H + 63) // 64,
                     scope=b)
        dev.gemm(cp, "dpre1_r", "W1", "dxr", n, d, H, A=(H, 1), B=(d, 1),
                 acc=0, scope=b)
        dev.gemm(cp, "dpre1_f", "W1", "dxf", n, d, H, A=(H, 1), B=(d, 1),
                 acc=0, scope=b)

    def run(self, reg="mg"):
        """Forward + both losses + backward. No optimiser step."""
        dev = self.dev
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        self._fwd(cp, "r", "xr")
        self._fwd(cp, "f", "xf")
        self.losses(cp)
        self.backward(cp, reg)
        cp.end()
        dev.submit(enc)

    def step_only(self):
        """One torch.optim.Adam(lr, weight_decay=0) step from the last grads."""
        dev, b = self.dev, self.b
        self.t += 1
        c1, c2 = 1 - 0.9 ** self.t, 1 - 0.999 ** self.t
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        for k in self.shape:
            ln = int(np.prod(self.shape[k]))
            dev.dispatch(cp, "adam", [k, "m_" + k, "v_" + k, "g" + k, "stat"],
                         U(ln, fbits(self.lr), 0, fbits(c1), fbits(c2)),
                         (ln + 63) // 64, scope=b)
        cp.end()
        dev.submit(enc)

    def gen_term(self, reg="mg"):
        """The generator's half of the GAN term, read *after* D's step.

        ``loss_GAN`` for D_A is ``mean(log(1 + exp(-D_A(x_BtoA))))`` with the
        same +-5 margin after warm-up (model.py:252-258), re-forwarding the D
        that ``optimizer_D.step()`` already moved.
        """
        dev, b, n, H, d = self.dev, self.b, self.n, self.H, self.n_in
        margin = reg == "mg"
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        self._fwd(cp, "q_", "xf")
        g, s = dev.grid(n)
        dev.dispatch(cp, "stal_gan", ["q_z", "q_rl", "q_dz"],
                     U(n, 0, s, 1 if margin else 0,
                       fbits(-5.0), fbits(5.0), fbits(1.0 / n)), g, scope=b)
        dev.dispatch(cp, "sumv", ["q_rl", "q_sum"], U(n), 1, scope=b)
        dev.dispatch(cp, "stal_clampg", ["q_s", "q_dz", "q_ds"],
                     U(n, fbits(-50.0), fbits(50.0), s), g, scope=b)
        gh, sh = dev.grid(n * H)
        dev.gemm(cp, "q_ds", "W3", "q_dh2", n, H, 1, A=(1, 1), B=(H, 1),
                 acc=0, scope=b)
        dev.dispatch(cp, "scale", ["q_dh2", "q_dpre2"],
                     U(n * H, fbits(1.0), fbits(0.0), sh), gh, scope=b)
        dev.dispatch(cp, "actg", ["q_pre2", "q_h2", "q_dpre2"],
                     U(n * H, 0, sh), gh, scope=b)
        dev.gemm(cp, "q_dpre2", "W2", "q_dh1", n, H, H, A=(H, 1), B=(H, 1),
                 acc=0, scope=b)
        dev.dispatch(cp, "scale", ["q_dh1", "q_dpre1"],
                     U(n * H, fbits(1.0), fbits(0.0), sh), gh, scope=b)
        dev.dispatch(cp, "actg", ["q_pre1", "q_h1", "q_dpre1"],
                     U(n * H, 0, sh), gh, scope=b)
        dev.gemm(cp, "q_dpre1", "W1", "q_dx", n, d, H, A=(H, 1), B=(d, 1),
                 acc=0, scope=b)
        cp.end()
        dev.submit(enc)

    # ---- IO and readouts ---------------------------------------------
    def set_inputs(self, x_real, x_fake):
        q = self.dev.queue
        q.write_buffer(self.b["xr"], 0,
                       np.ascontiguousarray(x_real, np.float32).tobytes())
        q.write_buffer(self.b["xf"], 0,
                       np.ascontiguousarray(x_fake, np.float32).tobytes())

    def read(self, name, shape):
        return self.dev.read(name, shape, self.b)

    def loss(self, reg):
        """(sum_real + sum_fake) / n for one regime."""
        s = (float(self.read(f"sum_{reg}_r", (1,))[0])
             + float(self.read(f"sum_{reg}_f", (1,))[0]))
        return s / self.n

    def params(self):
        return {k: self.read(k, self.shape[k]) for k in self.shape}

    def grads(self):
        return {k: self.read("g" + k, self.shape[k]) for k in self.shape}
