"""``pipeline.simulate``'s loop and the U-Net forward it runs inside it."""

import math

import numpy as np

from statools.kernels.core import U, fbits
from statools.kernels.stadiffuser._notes import CUBIC, LAT
from statools.kernels.stadiffuser._schedule import ddim_coeffs, schedule, step_coeffs
from statools.kernels.stadiffuser._shaders import attach


# ---------------------------------------------------------------- the model
class Simulate:
    """``pipeline.simulate``: one latent plane per spot, sampled once.

    ``step`` is one ``DDPMScheduler.step``; ``run`` is the loop over the
    scheduler's timesteps, calling the denoiser once per step exactly as
    ``simulate`` does -- one command encoder and one compute pass per step, so
    the latent never leaves the device between steps. ``z`` is the step's noise,
    handed in rather than drawn here: torch's global RNG is not reproducible
    across implementations, so an injected draw is the only reproducibility a
    diff test can state.
    """

    def __init__(self, dev, n, w, coords, shared=None):
        attach(dev)
        self.dev = dev
        self.n = int(n)
        self.L = LAT
        self.ac = schedule()
        self.time_w = np.asarray(w["time_proj.weight"], np.float64)
        self.shared = shared
        if shared is None:
            self.b = {"w:" + k: dev.up(np.ascontiguousarray(v, np.float32))
                      for k, v in w.items()}
        else:
            # The weights do not depend on the spot count or on which batch is
            # in flight; a mini-batch loop carries them from one model to the
            # next instead of uploading them every step (ADR 0010's resident
            # parameters, the same fix the autoencoder path takes).
            self.b = {"w:" + k: shared["w"][k] for k in w}
        # gemm operands: Linear weights (Cout, Cin) and the 1x1 conv_skip
        # (Cout, Cin, 1) both become the (K, N) = (Cin, Cout) operand.
        for k, v in w.items():
            if not k.endswith(".weight"):
                continue
            if v.ndim not in (2, 3) or (v.ndim == 3 and v.shape[2] != 1):
                continue
            if shared is not None:
                self.b["t:" + k] = shared["t"][k]
                continue
            if v.ndim == 2:
                self.b["t:" + k] = dev.up(np.ascontiguousarray(v.T, np.float32))
            elif v.ndim == 3 and v.shape[2] == 1:
                self.b["t:" + k] = dev.up(
                    np.ascontiguousarray(v[:, :, 0].T, np.float32))
        self.b["kern"] = dev.up(np.array(CUBIC, np.float32))
        self.b["kern2"] = dev.up(np.array(2 * np.array(CUBIC), np.float32))
        self.b["emb"] = dev.buf(self.n * LAT * 16)
        self.b["fb"] = dev.buf(16)
        self.b["arg"] = dev.buf(8)
        self.b["x"] = dev.buf(self.n * LAT)
        self.b["z"] = dev.buf(self.n * LAT)
        self.b["eps"] = dev.buf(self.n * LAT)
        self.b["px0"] = dev.buf(self.n * LAT)
        self.b["px0c"] = dev.buf(self.n * LAT)
        self.b["prev"] = dev.buf(self.n * LAT)
        self._position(coords)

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
        self.dev.forget([b for b in self.b.values() if id(b) not in keep])
        for b in self.b.values():
            if id(b) not in keep:
                b.destroy()
        self.b.clear()

    def _position(self, coords):
        dev = self.dev
        coords = np.asarray(coords, np.int64)
        if coords.ndim != 2 or coords.shape[1] not in (2, 3):
            raise ValueError(f"coords must be (n, 2) or (n, 3), got {coords.shape}")
        if coords.shape[0] != self.n:
            raise ValueError(
                f"coords has {coords.shape[0]} rows for {self.n} spots")
        if coords.shape[1] == 3 and LAT != 32:
            # SPAT3 hard-codes the 10/10/12 split of ``SpatialEncoding3D`` at
            # channels=32 (upstream's fixed width); another width has another
            # split, and silently reusing this one would misplace the axes.
            raise ValueError(
                "3-D coordinates need LAT=32 (the upstream 10/10/12 split)")
        self.b["idx"] = dev.up(np.ascontiguousarray(coords).astype(np.uint32))
        self.b["spat"] = dev.buf(self.n * LAT)
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        tot = self.n * LAT
        g, s = dev.grid(tot)
        dev.dispatch(cp, "sd_spat3" if coords.shape[1] == 3 else "sd_spat",
                     ["idx", "w:pos_enc", "spat"],
                     U(tot, LAT, s), g, scope=self.b)
        cp.end()
        dev.submit(enc)

    # -- buffers ---------------------------------------------------------
    def _buf(self, tag, l, c):
        key = f"f{tag}"
        if key not in self.b:
            self.b[key] = self.dev.buf(self.n * l * c)
        return key

    def read(self, name, shape):
        return self.dev.read(name, shape, scope=self.b)

    def set_x(self, x):
        self.dev.queue.write_buffer(
            self.b["x"], 0, np.ascontiguousarray(x, np.float32).tobytes())

    def set_emb(self, emb):
        self.dev.queue.write_buffer(
            self.b["emb"], 0, np.ascontiguousarray(emb, np.float32).tobytes())

    # -- the pieces ------------------------------------------------------
    def _conv(self, cp, x, wpre, out, l, ci, co):
        tot = self.n * l * co
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "sd_conv1d",
                          [x, f"w:{wpre}.weight", f"w:{wpre}.bias", out],
                          U(tot, l, ci, co, s), g, scope=self.b)

    def _gn(self, cp, x, wpre, out, l, c):
        self.dev.dispatch(cp, "sd_gn1d",
                          [x, f"w:{wpre}.weight", f"w:{wpre}.bias", out],
                          U(self.n, l, c), self.n, scope=self.b)

    def _gelu(self, cp, x, out, l, c):
        tot = self.n * l * c
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "sd_gelu", [x, out], U(tot, 0, s), g, scope=self.b)

    def _add(self, cp, dst, src, l, c):
        tot = self.n * l * c
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "sd_add", [dst, src], U(tot, s), g, scope=self.b)

    def _gemm_bias(self, cp, x, wpre, out, m, c):
        self.dev.gemm(cp, x, f"t:{wpre}.weight", out, m, c, c,
                      A=(c, 1), B=(c, 1), scope=self.b)
        g, s = self.dev.grid(m * c)
        self.dev.dispatch(cp, "bias", [f"w:{wpre}.bias", out],
                          U(m * c, c, s), g, scope=self.b)

    def _down(self, cp, x, out, l, c):
        tot = self.n * (l // 2) * c
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "sd_down1d", [x, "kern", out], U(tot, l, c, s), g,
                          scope=self.b)
        return out

    def _up(self, cp, x, out, l, c):
        tot = self.n * 2 * l * c
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "sd_up1d", [x, "kern2", out], U(tot, l, c, s), g,
                          scope=self.b)
        return out

    def _cat(self, cp, a, b, out, l, ca, cb):
        tot = self.n * l * (ca + cb)
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "sd_cat2", [a, b, out], U(tot, 0, ca, cb, s), g,
                          scope=self.b)
        return out

    def _res(self, cp, x, pre, l, cin, cmid, cout, last=False):
        """ResConvBlock: conv-gn-gelu-conv[-gn-gelu] + residual. Returns out."""
        t1 = self._buf(pre + ".1", l, cmid)
        t2 = self._buf(pre + ".2", l, cmid)
        t3 = self._buf(pre + ".3", l, cmid)
        t4 = self._buf(pre + ".4", l, cout)
        self._conv(cp, x, pre + ".conv_1", t1, l, cin, cmid)
        self._gn(cp, t1, pre + ".group_norm_1", t2, l, cmid)
        self._gelu(cp, t2, t3, l, cmid)
        self._conv(cp, t3, pre + ".conv_2", t4, l, cmid, cout)
        if last:
            h = t4
        else:
            t5 = self._buf(pre + ".5", l, cout)
            h = self._buf(pre + ".6", l, cout)
            self._gn(cp, t4, pre + ".group_norm_2", t5, l, cout)
            self._gelu(cp, t5, h, l, cout)
        if f"w:{pre}.conv_skip.weight" in self.b:
            sk = self._buf(pre + ".s", l, cout)
            self.dev.gemm(cp, x, f"t:{pre}.conv_skip.weight", sk,
                          self.n * l, cout, cin, A=(cin, 1), B=(cout, 1),
                          scope=self.b)
            self._add(cp, h, sk, l, cout)
        else:
            self._add(cp, h, x, l, cout)
        return h

    def _attn(self, cp, x, pre, l, c, heads):
        """SelfAttention1d + its pre-norm residual. Returns out."""
        d = c // heads
        m = self.n * l
        a1 = self._buf(pre + ".g", l, c)
        self._gn(cp, x, pre + ".group_norm", a1, l, c)
        for nm, tag in (("query", ".q"), ("key", ".k"), ("value", ".v")):
            self._gemm_bias(cp, a1, f"{pre}.{nm}", self._buf(pre + tag, l, c),
                            m, c)
        y = self._buf(pre + ".y", l, c)
        out = self._buf(pre + ".o", l, c)
        scale = 1.0 / math.sqrt(math.sqrt(d))
        tot = self.n * heads * l
        self.dev.dispatch(cp, "sd_att1d",
                          [self._buf(pre + ".q", l, c), self._buf(pre + ".k", l, c),
                           self._buf(pre + ".v", l, c), y],
                          U(l, c, d, heads, fbits(scale)), tot, scope=self.b)
        self._gemm_bias(cp, y, pre + ".proj_attn", out, m, c)
        self._add(cp, out, x, l, c)
        return out

    # -- the two halves --------------------------------------------------
    def emb_layers(self, cp, t):
        """GaussianFourierProjection + SpatialEncoding -> (n, L, 16) plane."""
        arg = np.mod(np.asarray(self.time_w) * float(t) * 2 * math.pi, 2 * math.pi)
        arg = np.where(arg > math.pi, arg - 2 * math.pi, arg)
        self.dev.queue.write_buffer(self.b["arg"], 0,
                                    arg.astype(np.float32).tobytes())
        self.dev.dispatch(cp, "sd_four", ["arg", "fb"], U(16), 1, scope=self.b)
        self._condition(cp, False)

    def _condition(self, cp, rows):
        tot = self.n * LAT * 16
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "sd_embrows" if rows else "sd_emb",
                          ["spat", "fbrows" if rows else "fb", "emb"], U(tot, LAT, s), g,
                          scope=self.b)

    def denoise_layers(self, cp, eps_out="eps"):
        """SpaUNet1DModel.forward at (17 in, 1 out, sample_size 32)."""
        cat = self._buf("c0", LAT, 17)
        self._cat(cp, "x", "emb", cat, LAT, 1, 16)
        # down 0: no downsample, the timestep embedding is a channel
        h, cin = cat, 17
        for i in range(3):
            h = self._res(cp, h, f"down_blocks.0.resnets.{i}", LAT, cin, 32, 32)
            cin = 32
        d0 = h
        # down 1
        h = self._down(cp, d0, self._buf("d1", LAT // 2, 32), LAT, 32)
        for i in range(3):
            h = self._res(cp, h, f"down_blocks.1.resnets.{i}", LAT // 2, 32, 32, 32)
        d1 = h
        # down 2 (attention, 2 heads at C=64)
        h = self._down(cp, d1, self._buf("d2", LAT // 4, 32), LAT // 2, 32)
        for i, (cin, _) in enumerate([(32, 64), (64, 64), (64, 64)]):
            h = self._res(cp, h, f"down_blocks.2.resnets.{i}", LAT // 4, cin, 64, 64)
            h = self._attn(cp, h, f"down_blocks.2.attentions.{i}", LAT // 4, 64, 2)
        d2 = h
        # mid: one more downsample level, six (res, attn), one upsample
        h = self._down(cp, d2, self._buf("m0", LAT // 8, 64), LAT // 4, 64)
        for i in range(6):
            h = self._res(cp, h, f"mid_block.resnets.{i}", LAT // 8, 64, 64, 64)
            h = self._attn(cp, h, f"mid_block.attentions.{i}", LAT // 8, 64, 2)
        h = self._up(cp, h, self._buf("m1", LAT // 4, 64), LAT // 8, 64)
        # up 0: cat with d2 (64), the first resnet drops 128 -> 32
        h = self._cat(cp, h, d2, self._buf("u0", LAT // 4, 128), LAT // 4, 64, 64)
        for i, (cin, _) in enumerate([(128, 32), (32, 32), (32, 32)]):
            h = self._res(cp, h, f"up_blocks.0.resnets.{i}", LAT // 4, cin, 32, 32)
            h = self._attn(cp, h, f"up_blocks.0.attentions.{i}", LAT // 4, 32, 1)
        h = self._up(cp, h, self._buf("u1", LAT // 2, 32), LAT // 4, 32)
        # up 1
        h = self._cat(cp, h, d1, self._buf("u1c", LAT // 2, 64), LAT // 2, 32, 32)
        for i, (cin, _) in enumerate([(64, 32), (32, 32), (32, 32)]):
            h = self._res(cp, h, f"up_blocks.1.resnets.{i}", LAT // 2, cin, 32, 32)
        h = self._up(cp, h, self._buf("u2", LAT, 32), LAT // 2, 32)
        # up 2: the last resnet is is_last=True, so no trailing GroupNorm/GELU
        h = self._cat(cp, h, d0, self._buf("u2c", LAT, 64), LAT, 32, 32)
        for i, (cin, cout) in enumerate([(64, 32), (32, 32), (32, 1)]):
            h = self._res(cp, h, f"up_blocks.2.resnets.{i}", LAT, cin, 32, cout,
                          last=(i == 2))
        self.b[eps_out] = self.b[h]
        return eps_out

    def step_layers(self, cp, t, prev, sampler="ddpm"):
        co = (ddim_coeffs if sampler == "ddim" else step_coeffs)(self.ac, t, prev)
        tot = self.n * LAT
        g, s = self.dev.grid(tot)
        self.dev.dispatch(
            cp, "sd_ddpm", ["x", "eps", "z", "px0", "px0c", "prev"],
            U(tot, s, 1 if co["noise"] else 0, fbits(co["s1"]), fbits(co["inv"]),
              fbits(co["c0"]), fbits(co["c1"]), fbits(co["s2"])), g,
            scope=self.b)

    # -- the entry points ------------------------------------------------
    def emb(self, t):
        dev = self.dev
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        self.emb_layers(cp, t)
        cp.end()
        dev.submit(enc)

    def denoise(self):
        dev = self.dev
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        self.denoise_layers(cp)
        cp.end()
        dev.submit(enc)

    def step(self, t, prev, z):
        """One scheduler step; ``z`` is the (n, L) noise draw for t > 0."""
        dev = self.dev
        if z is not None:
            dev.queue.write_buffer(self.b["z"], 0,
                                   np.ascontiguousarray(z, np.float32).tobytes())
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        self.step_layers(cp, t, prev)
        cp.end()
        dev.submit(enc)

    def run(self, ts, prevs, zs, record=True, *, sampler="ddpm"):
        """``simulate``'s loop: one pass per step, everything on the device.

        x_{t-1} becomes x_t by swapping the two buffer objects between steps, so
        no copy dispatch exists and the latent never leaves the device. Returns
        per-step readbacks (emb, eps and the three step outputs) when
        ``record``, which is what the check compares; the loop itself reads
        nothing back.
        """
        dev = self.dev
        rec = []
        for index, (t, prev, z) in enumerate(zip(ts, prevs, zs, strict=True)):
            # Streaming removes the Python noise list, but a fast host can
            # still enqueue hundreds of full U-Net command buffers on Metal.
            # Bound outstanding submissions without reading back the latent.
            if not record and index and index % 128 == 0:
                dev.queue.on_submitted_work_done_sync()
            if z is not None:
                dev.queue.write_buffer(self.b["z"], 0,
                                       np.ascontiguousarray(z, np.float32).tobytes())
            enc = dev.create_command_encoder()
            cp = enc.begin_compute_pass()
            self.emb_layers(cp, t)
            self.denoise_layers(cp)
            self.step_layers(cp, t, prev, sampler)
            cp.end()
            dev.submit(enc)
            if record:
                sh = (self.n, LAT, 1)
                row = {
                    "t": t, "prev_t": prev,
                    "emb": self.read("emb", (self.n, LAT, 16)),
                    "eps": self.read("eps", sh),
                    "px0": self.read("px0", sh),
                    "px0c": self.read("px0c", sh),
                }
            self.b["x"], self.b["prev"] = self.b["prev"], self.b["x"]
            if record:
                row["prev"] = self.read("x", sh)   # the swap made x the output
                rec.append(row)
        return rec

