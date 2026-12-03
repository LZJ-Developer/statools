"""``pipeline.train_denoiser``'s batch loop: one training step at a time."""

import math

import numpy as np

from statools.kernels.core import U, fbits
from statools.kernels.stadiffuser._notes import LAT
from statools.kernels.stadiffuser._simulate import Simulate


# --------------------------------------------------------------- the trainer
class Train(Simulate):
    """``pipeline.train_denoiser``'s batch loop, one step at a time.

    The forward is ``Simulate``'s -- inherited, not copied, so the sampled
    network and the trained one cannot drift. What is added is the q-sample in
    front of it (``add_noise`` with one timestep per spot), the mean-squared
    noise-prediction loss behind it, the backward pass through every block, and
    one AdamW step with the gradient clipped against the norm of all the
    parameters, in the order ``pipeline.py:477-482`` writes it.

    The timesteps and the noise are arguments: torch's global RNG is not
    reproducible across implementations, so the only contract a diff test can
    state is that the caller made the draw. The parameters stay in the ``w:``
    buffers the forward already reads; ``t:`` (their transposed gemm operands)
    is rebuilt after every update.

    Gradients live one buffer per tensor (``g:<name>``), in the parameter's
    own layout, so a caller reads them back one at a time and so does the
    check. The optimiser's per-tensor moments are ``m:``/``v:``.
    """

    FROZEN = ("pos_enc", "time_proj.weight")   # buffers / requires_grad=False
    PLOSS = 512                                # loss reduction partials

    def __init__(self, dev, n, w, coords, lr=1e-4, wd=1e-6, max_norm=5.0,
                 shared=None):
        self.lr, self.wd, self.max_norm = float(lr), float(wd), float(max_norm)
        self.params = {k: np.asarray(v, np.float32) for k, v in w.items()
                       if k not in self.FROZEN}
        super().__init__(dev, n, w, coords, shared=shared)
        if LAT > 32:
            raise ValueError("sd_attnb holds an L*L score matrix in 1024 floats")
        self.shape = {k: v.shape for k, v in self.params.items()}
        self.size = {k: int(v.size) for k, v in self.params.items()}
        self.keys = sorted(self.params)
        # the parameters whose gemm operand is a transposed copy
        self.tpose = [k for k, v in self.params.items()
                      if (v.ndim == 2 and k.endswith(".weight"))
                      or (v.ndim == 3 and v.shape[2] == 1)]
        b, nl = self.b, self.n * LAT
        for k in self.keys:
            b["g:" + k] = dev.buf(self.size[k])
            if shared is None:
                b["m:" + k] = dev.buf(self.size[k])
                b["v:" + k] = dev.buf(self.size[k])
            else:
                b["m:" + k] = shared["m"][k]
                b["v:" + k] = shared["v"][k]
        b["gpart"] = dev.buf(len(self.keys))
        b["ploss"] = dev.buf(self.PLOSS)
        b["stat"] = dev.buf(3)
        b["x0"] = dev.buf(nl)
        b["nt"] = dev.buf(nl)          # the caller's noise draw
        b["dn"] = dev.buf(nl)          # d loss / d eps_pred
        b["ca"] = dev.buf(self.n)
        b["cb"] = dev.buf(self.n)
        b["ang"] = dev.buf((self.n, 8))
        b["fbrows"] = dev.buf((self.n, 16))
        b["gnstat"] = dev.buf((self.n, 2))
        b["gnp1"] = dev.buf((self.n, 128))
        b["gnp2"] = dev.buf((self.n, 128))
        self.step_no = 0 if shared is None else int(shared["step"])

    # -- buffers ---------------------------------------------------------
    def _bb(self, tag, l, c):
        key = "b" + tag
        if key not in self.b:
            self.b[key] = self.dev.buf(self.n * l * c)
        return key

    def shared_buffers(self):
        """The weight and moment buffers a per-batch rebuild may carry."""
        return {"w": {k[2:]: v for k, v in self.b.items() if k.startswith("w:")},
                "t": {k[2:]: v for k, v in self.b.items() if k.startswith("t:")},
                "m": {k: self.b["m:" + k] for k in self.keys},
                "v": {k: self.b["v:" + k] for k in self.keys},
                "step": int(self.step_no)}

    def release(self, keep_buffers=None):
        """Destroy this model's buffers; ``keep_buffers`` survives.

        Same contract as the autoencoder's: the callers that rebuild a model
        per batch hand their weight and moment buffers forward and must not
        have them destroyed with the rest.
        """
        keep = set()
        for tag in ("w", "m", "v", "t"):
            keep |= {id(x) for x in (keep_buffers or {}).get(tag, {}).values()}
        if self.shared is not None:
            keep |= {id(x) for tag in ("w", "m", "v", "t")
                     for x in self.shared[tag].values()}
        for b in self.b.values():
            if id(b) not in keep:
                b.destroy()
        self.b.clear()

    def grads(self):
        return {k: self.read("g:" + k, self.shape[k]) for k in self.keys}

    def params_now(self):
        return {k: self.read("w:" + k, self.shape[k]) for k in self.keys}

    def optimizer_state(self):
        """AdamW's moments and the global step, for a per-batch rebuild.

        A mini-batch model is constructed over its own nodes, so its
        ``m:``/``v:`` buffers start at zero. Reading them back and writing
        them into the next batch's model is what makes the sequence of steps
        one optimiser's state -- bias correction depends on the step count,
        not on the number of models built.
        """
        return {"m": {k: self.read("m:" + k, self.shape[k])
                      for k in self.keys},
                "v": {k: self.read("v:" + k, self.shape[k])
                      for k in self.keys},
                "step": int(self.step_no)}

    def set_optimizer(self, state):
        for k in self.keys:
            for tag in ("m", "v"):
                self.dev.queue.write_buffer(
                    self.b[f"{tag}:{k}"], 0,
                    np.ascontiguousarray(state[tag][k], np.float32).tobytes())
        self.step_no = int(state["step"])

    def stats(self):
        return self.read("stat", (3,))

    # -- host-side draw ------------------------------------------------
    def set_batch(self, x0, noise, ts):
        """The caller's draw: clean latent, noise, one timestep per spot."""
        ts = np.asarray(ts, np.int64)
        ac = self.ac[ts]
        self.dev.queue.write_buffer(
            self.b["x0"], 0, np.ascontiguousarray(x0, np.float32).tobytes())
        self.dev.queue.write_buffer(
            self.b["nt"], 0, np.ascontiguousarray(noise, np.float32).tobytes())
        self.dev.queue.write_buffer(
            self.b["ca"], 0, np.sqrt(ac).astype(np.float32).tobytes())
        self.dev.queue.write_buffer(
            self.b["cb"], 0, np.sqrt(1.0 - ac).astype(np.float32).tobytes())
        arg = np.mod(np.asarray(self.time_w)[None, :] * ts[:, None] * 2 * math.pi,
                     2 * math.pi)
        arg = np.where(arg > math.pi, arg - 2 * math.pi, arg)
        self.dev.queue.write_buffer(
            self.b["ang"], 0, arg.astype(np.float32).tobytes())

    # -- forward ---------------------------------------------------------
    def forward_step(self, x0, noise, ts):
        """add_noise -> SpaUNet1DModel.forward -> F.mse_loss, one submit."""
        self.set_batch(x0, noise, ts)
        dev, nl = self.dev, self.n * LAT
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        g, _ = dev.grid(nl)
        dev.dispatch(cp, "sd_qsamp", ["x0", "nt", "ca", "cb", "x"],
                     U(nl, LAT), g, scope=self.b)
        dev.dispatch(cp, "sd_fourrows", ["ang", "fbrows"], U(self.n * 8),
                     (self.n * 8 + 63) // 64, scope=self.b)
        tot = self.n * LAT * 16
        g2, s2 = dev.grid(tot)
        dev.dispatch(cp, "sd_embrows", ["spat", "fbrows", "emb"], U(tot, LAT, s2),
                     g2, scope=self.b)
        self.denoise_layers(cp)
        dev.dispatch(cp, "mse", ["eps", "nt", "dn", "ploss"],
                     U(nl, fbits(2.0 / nl), self.PLOSS * 64), self.PLOSS,
                     scope=self.b)
        cp.end()
        dev.submit(enc)

    # -- backward --------------------------------------------------------
    def _gelub(self, cp, x, dy, out, l, c):
        tot = self.n * l * c
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "sd_gelub", [x, dy, out], U(tot, s), g,
                          scope=self.b)

    def _gnb(self, cp, x, dy, pre, out, l, c):
        """GroupNorm backward: dx, dgamma (colsum over spots), dbeta."""
        dev = self.dev
        dev.dispatch(cp, "sd_gnbdx",
                     [x, dy, f"w:{pre}.weight", "gnstat", out], U(self.n, l, c),
                     self.n, scope=self.b)
        dev.dispatch(cp, "sd_gnbp", [x, dy, "gnstat", "gnp1", "gnp2"],
                     U(self.n, l, c), (self.n * c + 63) // 64, scope=self.b)
        dev.dispatch(cp, "colsum", ["gnp1", f"g:{pre}.weight"], U(self.n, c), c,
                     scope=self.b)
        dev.dispatch(cp, "colsum", ["gnp2", f"g:{pre}.bias"], U(self.n, c), c,
                     scope=self.b)

    def _conv_dw(self, cp, x, dy, gout, l, cin, cout):
        self.dev.dispatch(cp, "sd_convdw", [x, dy, gout], U(self.n, l, cin, cout),
                          (cout * cin * 5 + 63) // 64, scope=self.b)

    def _conv_db(self, cp, dy, gout, l, cout):
        self.dev.dispatch(cp, "sd_convdb", [dy, gout], U(cout, self.n * l),
                          (cout + 63) // 64, scope=self.b)

    def _conv_dx(self, cp, dy, w, out, l, cin, cout):
        tot = self.n * l * cin
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "sd_convdX", [dy, w, out],
                          U(tot, l, cin, cout, s), g, scope=self.b)

    def _slice(self, cp, src, tag, l, oc, ic, base):
        key = self._bb(tag, l, oc)
        tot = self.n * l * oc
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "sd_slice", [src, key], U(tot, oc, ic, base, s),
                          g, scope=self.b)
        return key

    def _up_dx(self, cp, dy, tag, l, c):
        """Backward of ``_up``: dy is at 2l, the result at l."""
        key = self._bb(tag, l, c)
        tot = self.n * l * c
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "sd_upb", [dy, "kern2", key], U(tot, l, c, s), g,
                          scope=self.b)
        return key

    def _down_dx(self, cp, dy, tag, l, c):
        """Backward of ``_down``: dy is at l/2, the result at l."""
        key = self._bb(tag, l, c)
        tot = self.n * l * c
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "sd_downb", [dy, "kern", key], U(tot, l, c, s), g,
                          scope=self.b)
        return key

    def _vadd(self, cp, dst, src, tot):
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "vadd", [dst, src], U(tot, 0, s), g,
                          scope=self.b)

    def _b_res(self, cp, dout, pre, l, cin, cmid, cout, x, last=False,
               need_dx=True):
        """ResConvBlock backward. Returns the block's dX (None if not needed)."""
        if not last:
            d5 = self._bb(pre + ".d5", l, cout)
            self._gelub(cp, f"f{pre}.5", dout, d5, l, cout)
            d4 = self._bb(pre + ".d4", l, cout)
            self._gnb(cp, f"f{pre}.4", d5, pre + ".group_norm_2", d4, l, cout)
        else:
            d4 = dout
        d3 = self._bb(pre + ".d3", l, cmid)
        self._conv_dx(cp, d4, f"w:{pre}.conv_2.weight", d3, l, cmid, cout)
        self._conv_dw(cp, f"f{pre}.3", d4, f"g:{pre}.conv_2.weight", l, cmid, cout)
        self._conv_db(cp, d4, f"g:{pre}.conv_2.bias", l, cout)
        d2 = self._bb(pre + ".d2b", l, cmid)
        self._gelub(cp, f"f{pre}.2", d3, d2, l, cmid)
        d1 = self._bb(pre + ".d1b", l, cmid)
        self._gnb(cp, f"f{pre}.1", d2, pre + ".group_norm_1", d1, l, cmid)
        if need_dx:
            dx = self._bb(pre + ".dx", l, cin)
            self._conv_dx(cp, d1, f"w:{pre}.conv_1.weight", dx, l, cin, cmid)
        self._conv_dw(cp, x, d1, f"g:{pre}.conv_1.weight", l, cin, cmid)
        self._conv_db(cp, d1, f"g:{pre}.conv_1.bias", l, cmid)
        if not need_dx:
            if f"w:{pre}.conv_skip.weight" in self.b:
                # the skip's weight still needs its gradient even when the
                # block's dX has no consumer
                self.dev.gemm(cp, dout, x, f"g:{pre}.conv_skip.weight", cout, cin,
                              self.n * l, A=(1, cout), B=(cin, 1), scope=self.b)
            return None
        if f"w:{pre}.conv_skip.weight" in self.b:
            dev = self.dev
            dev.gemm(cp, dout, x, f"g:{pre}.conv_skip.weight", cout, cin,
                     self.n * l, A=(1, cout), B=(cin, 1), scope=self.b)
            sk = self._bb(pre + ".sk", l, cin)
            dev.gemm(cp, dout, f"w:{pre}.conv_skip.weight", sk, self.n * l, cin,
                     cout, A=(cout, 1), B=(cin, 1), scope=self.b)
            self._vadd(cp, dx, sk, self.n * l * cin)
        else:
            self._vadd(cp, dx, dout, self.n * l * cin)
        return dx

    def _b_attn(self, cp, dout, pre, l, c, heads, x):
        """SelfAttention1d backward: proj, q/k/v, then the pre-norm residual."""
        dev, m = self.dev, self.n * l
        d = c // heads
        y, h1 = f"f{pre}.y", f"f{pre}.g"
        dev.gemm(cp, dout, y, f"g:{pre}.proj_attn.weight", c, c, m,
                 A=(1, c), B=(c, 1), scope=self.b)
        dev.dispatch(cp, "colsum", [dout, f"g:{pre}.proj_attn.bias"], U(m, c), c,
                     scope=self.b)
        dy = self._bb(pre + ".ady", l, c)
        dev.gemm(cp, dout, f"w:{pre}.proj_attn.weight", dy, m, c, c,
                 A=(c, 1), B=(c, 1), scope=self.b)
        dq = self._bb(pre + ".dq", l, c)
        dk = self._bb(pre + ".dk", l, c)
        dv = self._bb(pre + ".dv", l, c)
        scale = 1.0 / math.sqrt(math.sqrt(d))
        dev.dispatch(cp, "sd_attnb",
                     [f"f{pre}.q", f"f{pre}.k", f"f{pre}.v", dy, dq, dk, dv],
                     U(l, c, d, heads, fbits(scale * scale)), self.n * heads,
                     scope=self.b)
        dh = self._bb(pre + ".adh", l, c)
        for i, (nm, src) in enumerate((("query", dq), ("key", dk), ("value", dv))):
            dev.gemm(cp, src, h1, f"g:{pre}.{nm}.weight", c, c, m,
                     A=(1, c), B=(c, 1), scope=self.b)
            dev.dispatch(cp, "colsum", [src, f"g:{pre}.{nm}.bias"], U(m, c), c,
                         scope=self.b)
            dev.gemm(cp, src, f"w:{pre}.{nm}.weight", dh, m, c, c,
                     A=(c, 1), B=(c, 1), acc=(0 if i == 0 else 1), scope=self.b)
        dx = self._bb(pre + ".adx", l, c)
        self._gnb(cp, x, dh, pre + ".group_norm", dx, l, c)
        self._vadd(cp, dx, dout, self.n * l * c)
        return dx

    def backward(self):
        """Every parameter gradient, in one compute pass, from ``dn``."""
        L = LAT
        enc = self.dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        d = "dn"
        # up_blocks.2 (the last resnet is is_last: no trailing GN/GELU)
        d = self._b_res(cp, d, "up_blocks.2.resnets.2", L, 32, 32, 1,
                        "fup_blocks.2.resnets.1.6", last=True)
        d = self._b_res(cp, d, "up_blocks.2.resnets.1", L, 32, 32, 32,
                        "fup_blocks.2.resnets.0.6")
        d = self._b_res(cp, d, "up_blocks.2.resnets.0", L, 64, 32, 32, "fu2c")
        du2 = self._slice(cp, d, "u2s", L, 32, 64, 0)
        dd0 = self._slice(cp, d, "d0s", L, 32, 64, 32)
        # up 1
        d = self._up_dx(cp, du2, "u2b", L // 2, 32)
        d = self._b_res(cp, d, "up_blocks.1.resnets.2", L // 2, 32, 32, 32,
                        "fup_blocks.1.resnets.1.6")
        d = self._b_res(cp, d, "up_blocks.1.resnets.1", L // 2, 32, 32, 32,
                        "fup_blocks.1.resnets.0.6")
        d = self._b_res(cp, d, "up_blocks.1.resnets.0", L // 2, 64, 32, 32,
                        "fu1c")
        du1 = self._slice(cp, d, "u1s", L // 2, 32, 64, 0)
        dd1 = self._slice(cp, d, "d1s", L // 2, 32, 64, 32)
        # up_blocks.0: resnet then attention, so attention is differentiated first
        d = self._up_dx(cp, du1, "u1b", L // 4, 32)
        for i in (2, 1, 0):
            d = self._b_attn(cp, d, f"up_blocks.0.attentions.{i}", L // 4, 32, 1,
                             f"fup_blocks.0.resnets.{i}.6")
            x = "fu0" if i == 0 else f"fup_blocks.0.attentions.{i - 1}.o"
            d = self._b_res(cp, d, f"up_blocks.0.resnets.{i}", L // 4,
                            128 if i == 0 else 32, 32, 32, x)
        dmid = self._slice(cp, d, "mids", L // 4, 64, 128, 0)
        dd2 = self._slice(cp, d, "d2s", L // 4, 64, 128, 64)
        # mid block
        d = self._up_dx(cp, dmid, "m1b", L // 8, 64)
        for i in (5, 4, 3, 2, 1, 0):
            d = self._b_attn(cp, d, f"mid_block.attentions.{i}", L // 8, 64, 2,
                             f"fmid_block.resnets.{i}.6")
            x = "fm0" if i == 0 else f"fmid_block.attentions.{i - 1}.o"
            d = self._b_res(cp, d, f"mid_block.resnets.{i}", L // 8, 64, 64, 64, x)
        dm = self._down_dx(cp, d, "m0b", L // 4, 64)
        self._vadd(cp, dd2, dm, self.n * (L // 4) * 64)
        # down 2
        d = dd2
        for i in (2, 1, 0):
            d = self._b_attn(cp, d, f"down_blocks.2.attentions.{i}", L // 4, 64,
                             2, f"fdown_blocks.2.resnets.{i}.6")
            x = "fd2" if i == 0 else f"fdown_blocks.2.attentions.{i - 1}.o"
            d = self._b_res(cp, d, f"down_blocks.2.resnets.{i}", L // 4,
                            32 if i == 0 else 64, 64, 64, x)
        dd = self._down_dx(cp, d, "d2b", L // 2, 32)
        self._vadd(cp, dd1, dd, self.n * (L // 2) * 32)
        # down 1
        d = dd1
        for i in (2, 1, 0):
            x = "fd1" if i == 0 else f"fdown_blocks.1.resnets.{i - 1}.6"
            d = self._b_res(cp, d, f"down_blocks.1.resnets.{i}", L // 2, 32, 32,
                            32, x)
        dd = self._down_dx(cp, d, "d1b", L, 32)
        self._vadd(cp, dd0, dd, self.n * L * 32)
        # down 0: the first block's dX has no consumer (x and emb are inputs)
        d = dd0
        for i in (2, 1, 0):
            x = "fc0" if i == 0 else f"fdown_blocks.0.resnets.{i - 1}.6"
            d = self._b_res(cp, d, f"down_blocks.0.resnets.{i}", L,
                            17 if i == 0 else 32, 32, 32, x, need_dx=(i != 0))
        cp.end()
        self.dev.submit(enc)

    # -- optimiser -------------------------------------------------------
    def reduce(self):
        """Loss mean, gradient norm and clip scale into ``stat``."""
        dev = self.dev
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        for i, k in enumerate(self.keys):
            dev.dispatch(cp, "sd_sq1", [f"g:{k}", "gpart"], U(self.size[k], i), 1,
                         scope=self.b)
        dev.dispatch(cp, "sd_final", ["ploss", "gpart", "stat"],
                     U(self.PLOSS, fbits(self.max_norm), len(self.keys),
                       self.n * LAT), 1, scope=self.b)
        cp.end()
        dev.submit(enc)

    def apply(self):
        """One AdamW step over every trainable tensor, then rebuild ``t:``."""
        dev = self.dev
        self.step_no += 1
        c1 = 1.0 - 0.9 ** self.step_no
        c2 = 1.0 - 0.999 ** self.step_no
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        for k in self.keys:
            ln = self.size[k]
            dev.dispatch(cp, "sd_adamw",
                         [f"w:{k}", f"m:{k}", f"v:{k}", f"g:{k}", "stat"],
                         U(ln, fbits(self.lr), fbits(self.wd), fbits(c1), fbits(c2)),
                         (ln + 63) // 64, scope=self.b)
        for k in self.tpose:
            s = self.shape[k]
            g, st = dev.grid(s[0] * s[1])
            dev.dispatch(cp, "sd_tr", [f"w:{k}", f"t:{k}"],
                         U(s[0] * s[1], s[0], s[1], st), g, scope=self.b)
        cp.end()
        dev.submit(enc)

    def train_step(self, x0, noise, ts):
        """One batch: forward, backward, clip, AdamW. Returns (loss, norm, clip)."""
        self.forward_step(x0, noise, ts)
        self.backward()
        self.reduce()
        out = self.stats()
        self.apply()
        return out
