"""stage: a symmetric MLP autoencoder whose latent *is* the spatial coordinate.

Vendored model (``STAGE/model.py``, ``loss.py``), float32, one batch of spots::

    encoder   G -> 1000 -> 500 -> 50 -> 10 -> X_dim     (BN + relu between)
    decoder   X_dim -> 10 -> 50 -> 500 -> 1000 -> G     (BN + relu between)

    latent_loss = L1(z, coord) + w_w * SWD(z, coord, 1000 projections)
    recon_loss  = MSE(rec, x)  + w_l1 * L1(rec, x)
    total       = 0.1 * latent_loss + 0.1 * w_recon * recon_loss

Three details decide whether the port reproduces the model at all:

* the latent term is a *sliced Wasserstein distance*: 1000 random projections,
  each sorted, then the difference of the two sorted arrays. The sort carries
  its permutation, because that permutation is the only thing that routes the
  gradient back to the sample it came from (``bsort`` + ``scat``);
* ``total`` weights the two halves with the hardcoded 0.1 factors; ``w_recon``
  scales only the reconstruction half, and ``w_l1``/``w_w`` only their own term;
* batch norm sits between every pair of layers and its statistics are the
  batch's -- there are no running estimates on the training path.

The projections are redrawn every step from numpy's ambient RNG, exactly as
``rand_projections`` does, so a step is not resident end to end: 1000 x X_dim
floats (4 KB) are the whole host traffic.
"""
import numpy as np

from statools.kernels.core import Device, U, fbits

ENC = (1000, 500, 50, 10)
DEC = (10, 50, 500, 1000)


class Stage:
    def __init__(self, batch, genes, xd=2, seed=1234, lr=1e-3, w_recon=0.1,
                 w_w=0.1, w_l1=0.1, relu=True, n_proj=1000):
        self.dev = Device()
        self.B, self.G, self.XD = int(batch), int(genes), int(xd)
        self.nb = self.B
        self.lr, self.w_recon, self.w_w, self.w_l1 = lr, w_recon, w_w, w_l1
        # 0 = relu, 4 = identity: stage's `relu` flag on the two head layers
        self.head_act = 0 if relu else 4
        self.K = int(n_proj)
        self.S = 1 << int(np.ceil(np.log2(self.B)))    # padded sort width
        if self.S > 1024:
            raise ValueError("bsort carries 1024 slots per row; batch must be <= 1024")
        self.W = 4096
        self.t = 0
        rng = np.random.RandomState(seed)
        self.layers, self.grads = {}, {}
        self.named, self.shape, self.init = {}, {}, {}

        dims = list(ENC) + [self.XD]
        prev, k = "x", self.G
        self.enc = []
        for i, out in enumerate(dims):
            tag = f"e{i}"
            self._mk(tag, prev, k, out, "a" if i == len(dims) - 1 else "h", rng)
            self.enc.append(tag)
            prev, k = tag, out
        dims = list(DEC) + [self.G]
        prev, k = "z", self.XD
        self.dec = []
        for i, out in enumerate(dims):
            tag = f"d{i}"
            self._mk(tag, prev, k, out, "a" if i == len(dims) - 1 else "h", rng)
            self.dec.append(tag)
            prev, k = tag, out

        B, G, XD, K, S = self.B, self.G, self.XD, self.K, self.S
        self.b = {
            "x": self.dev.buf((B, G)), "co": self.dev.buf((B, XD)),
            "dzdec": self.dev.buf((B, XD)), "dx": self.dev.buf((B, G)),
            "dl": self.dev.buf((B, XD)), "drec": self.dev.buf((B, G)),
            "dxin": self.dev.buf((B, G)),
            "proj": self.dev.buf((K, XD)),
            "pz": self.dev.buf((K, B)), "pc": self.dev.buf((K, B)),
            "sz": self.dev.buf((K, S)), "sc": self.dev.buf((K, S)),
            "ix": self.dev.buf((K, S), np.uint32),
            "ixc": self.dev.buf((K, S), np.uint32),
            "ds": self.dev.buf((K, S)), "dproj": self.dev.buf((K, B)),
            "dzswd": self.dev.buf((B, XD)),
            "pl_mse": self.dev.buf(self.W), "pl_l1r": self.dev.buf(self.W),
            "pl_l1z": self.dev.buf(self.W), "pl_swd": self.dev.buf(K),
            "stat": self.dev.up(np.array([0.0, 0.0, 1.0, 0.0], np.float32)),
        }
        # the two chains meet at z; the last layers' outputs are the model's
        self.named["z"] = self.layers[self.enc[-1]]["h"]
        self.named["rec"] = self.layers[self.dec[-1]]["h"]
        self.named.update({f"comb{i}": self.dev.buf(self.W) for i in range(6)})
        self.dev.register(self.b, self.named)
        self.parts = [f"{t}_part_{p}" for t in self.layers
                      for p in ("W", "b", "gamma", "beta")]

    # ---- construction -------------------------------------------------
    def _mk(self, tag, xin, k, out, kind, rng):
        dev, B = self.dev, self.B
        # nn.Linear's default init: U(-1/sqrt(fan_in), 1/sqrt(fan_in))
        r = 1.0 / np.sqrt(k)
        W = rng.uniform(-r, r, size=(k, out)).astype(np.float32)
        bias = rng.uniform(-r, r, size=out).astype(np.float32)
        gamma, beta = np.ones(out, np.float32), np.zeros(out, np.float32)
        L = {"W": dev.up(W), "b": dev.up(bias), "gamma": dev.up(gamma),
             "beta": dev.up(beta), "xp": dev.buf((B, out)), "y": dev.buf((B, out)),
             "h": dev.buf((B, out)), "g": dev.buf((B, out)),
             "dh": dev.buf((B, out)), "xh": dev.buf((B, out)),
             "bnstat": dev.buf(2 * out), "xin": xin, "k": k, "w": out,
             "kind": kind}
        G = {"g_W": dev.buf((k, out)), "g_b": dev.buf(out),
             "g_gamma": dev.buf(out), "g_beta": dev.buf(out),
             "m_W": dev.buf((k, out)), "v_W": dev.buf((k, out)),
             "m_b": dev.buf(out), "v_b": dev.buf(out),
             "m_gamma": dev.buf(out), "v_gamma": dev.buf(out),
             "m_beta": dev.buf(out), "v_beta": dev.buf(out)}
        G.update({f"part_{p}": dev.buf(self.W)
                  for p in ("W", "b", "gamma", "beta")})
        self.layers[tag], self.grads[tag] = L, G
        for kk, v in L.items():
            if not isinstance(v, (str, int)):
                self.named[f"{tag}_{kk}"] = v
        for kk, v in G.items():
            self.named[f"{tag}_{kk}"] = v
        self.shape.update({f"{tag}_W": (k, out), f"{tag}_b": (out,),
                           f"{tag}_gamma": (out,), f"{tag}_beta": (out,)})
        self.init.update({f"{tag}_W": W, f"{tag}_b": bias,
                          f"{tag}_gamma": gamma, f"{tag}_beta": beta})

    # ---- one layer ----------------------------------------------------
    def _src(self, tag):
        """The buffer a layer reads: another layer's output, or x / z."""
        xin = self.layers[tag]["xin"]
        return f"{xin}_h" if xin in self.layers else xin

    def _fwd(self, cp, tag):
        dev, L, nb = self.dev, self.layers[tag], self.nb
        k, w, kind = L["k"], L["w"], L["kind"]
        dev.gemm(cp, self._src(tag), f"{tag}_W", f"{tag}_xp", nb, w, k,
                 A=(k, 1), B=(w, 1))
        gb, sb = dev.grid(nb * w)
        dev.dispatch(cp, "bias", [f"{tag}_b", f"{tag}_xp"], U(nb * w, w, sb), gb)
        if kind == "h":
            dev.dispatch(cp, "bnstats", [f"{tag}_xp", f"{tag}_gamma", f"{tag}_beta",
                                         f"{tag}_xh", f"{tag}_y", f"{tag}_bnstat"],
                         U(nb, w), w)
            src, act = f"{tag}_y", 0
        else:
            src, act = f"{tag}_xp", self.head_act
        dev.dispatch(cp, "act", [src, f"{tag}_h"], U(nb * w, act, sb), gb)

    def _bwd(self, cp, tag, dh, dxin):
        """Backward of one layer: writes g_* and the input gradient into ``dxin``."""
        dev, L, nb = self.dev, self.layers[tag], self.nb
        k, w, kind = L["k"], L["w"], L["kind"]
        gb, sb = dev.grid(nb * w)
        dev.dispatch(cp, "scale", [dh, f"{tag}_g"],
                     U(nb * w, fbits(1.0), fbits(0.0), sb), gb)
        if kind == "h":
            dev.dispatch(cp, "actg", [f"{tag}_y", f"{tag}_h", f"{tag}_g"],
                         U(nb * w, 0, sb), gb)
            dev.dispatch(cp, "bnback", [f"{tag}_g", f"{tag}_xh", f"{tag}_gamma",
                                        f"{tag}_bnstat", f"{tag}_g_gamma",
                                        f"{tag}_g_beta"], U(nb, w), w)
        else:
            dev.dispatch(cp, "actg", [f"{tag}_xp", f"{tag}_h", f"{tag}_g"],
                         U(nb * w, self.head_act, sb), gb)
        dev.gemm(cp, self._src(tag), f"{tag}_g", f"{tag}_g_W", k, w, nb,
                 A=(1, k), B=(w, 1), acc=0)
        dev.dispatch(cp, "colsum", [f"{tag}_g", f"{tag}_g_b"], U(nb, w), w)
        dev.gemm(cp, f"{tag}_g", f"{tag}_W", dxin, nb, k, w,
                 A=(w, 1), B=(1, w), acc=0)

    # ---- the step -----------------------------------------------------
    def set_batch(self, x, coords):
        x = np.ascontiguousarray(x, np.float32)
        co = np.ascontiguousarray(coords, np.float32)
        self.nb = int(x.shape[0])
        self.dev.queue.write_buffer(self.b["x"], 0, x.tobytes())
        self.dev.queue.write_buffer(self.b["co"], 0, co.tobytes())

    def proj(self, rng=None):
        """rand_projections: unit vectors on the latent sphere, drawn per step."""
        w = (rng or np.random).normal(size=(self.K, self.XD))
        return (w / np.sqrt((w ** 2).sum(axis=1, keepdims=True))).astype(np.float32)

    def decode(self, coords):
        """``decoder(normed_coords)``, the tutorial's recovery path (model.py:270).

        Upstream's recovery score never runs the encoder: the coordinates *are*
        the latent, so the reconstruction at a spot is ``decoder(coord)`` alone.
        Feeding the coordinates in as ``z`` and running the decoder chain is
        that forward exactly. The batch norm here uses the batch's statistics,
        as it does on every training step; upstream calls ``decoder.eval()``
        first and therefore uses running estimates the training loop
        accumulated, which this kernel does not keep.

        ``coords`` must have at most ``batch`` rows -- the decoder's buffers
        are sized for the training batch.
        """
        co = np.ascontiguousarray(coords, np.float32)
        if co.shape[0] > self.B:
            raise ValueError(f"{co.shape[0]} rows > the {self.B}-row batch")
        self.nb = int(co.shape[0])
        self.dev.queue.write_buffer(self.named["z"], 0, co.tobytes())
        enc = self.dev.create_command_encoder()
        cp = self.dev.pass_(enc)
        for tag in self.dec:
            self._fwd(cp, tag)
        cp.end()
        self.dev.submit(enc)
        return np.asarray(self.dev.read("rec", (self.nb, self.G)))

    def step(self, proj=None, update=True, stop="all"):
        dev, nb, K, S = self.dev, self.nb, self.K, self.S
        G, XD, W = self.G, self.XD, self.W
        proj = self.proj() if proj is None else np.ascontiguousarray(proj, np.float32)
        dev.queue.write_buffer(self.b["proj"], 0, proj.tobytes())

        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        for tag in self.enc + self.dec:
            self._fwd(cp, tag)
        # latent terms: d(0.1*L1_mean)/dz = 0.1*sign/(B*XD); the partial stays a
        # raw sum and loss() divides it, matching nn.L1Loss's mean
        dev.dispatch(cp, "l1", ["z", "co", "dl", "pl_l1z"],
                     U(nb * XD, fbits(0.1 / (nb * XD)), 64), 1)
        dev.gemm(cp, "proj", "z", "pz", K, nb, XD, A=(XD, 1), B=(1, XD))
        dev.gemm(cp, "proj", "co", "pc", K, nb, XD, A=(XD, 1), B=(1, XD))
        dev.dispatch(cp, "bsort", ["pz", "sz", "ix"], U(S, K, nb, nb), K)
        dev.dispatch(cp, "bsort", ["pc", "sc", "ixc"], U(S, K, nb, nb), K)
        dev.dispatch(cp, "swd", ["sz", "sc", "ds", "pl_swd"], U(K, S, nb), K)
        # reconstruction terms
        dev.dispatch(cp, "mse", ["rec", "x", "drec", "pl_mse"],
                     U(nb * G, fbits(2.0 * 0.1 * self.w_recon / (nb * G)),
                       W * 64), W)
        dev.dispatch(cp, "l1", ["rec", "x", "dx", "pl_l1r"],
                     U(nb * G, fbits(0.1 * self.w_recon * self.w_l1 / (nb * G)),
                       W * 64), W)
        cp.end()
        dev.submit(enc)
        if stop == "forward":
            return

        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        gb, sb = dev.grid(nb * G)
        dev.dispatch(cp, "scale", ["dx", "drec"],
                     U(nb * G, fbits(1.0), fbits(1.0), sb), gb)
        for i in reversed(range(len(self.dec))):
            tag = self.dec[i]
            # layer i's output gradient is what layer i+1 wrote into its own dh
            dh = "drec" if i == len(self.dec) - 1 else f"{tag}_dh"
            dxin = "dzdec" if i == 0 else f"{self.dec[i - 1]}_dh"
            self._bwd(cp, tag, dh, dxin)
        # the sliced-Wasserstein gradient goes back through the sort
        dev.dispatch(cp, "scat", ["ix", "ds", "dproj"],
                     U(K, nb, fbits(2.0 * 0.1 * self.w_w / (K * nb)), S),
                     (K * nb + 63) // 64)
        dev.gemm(cp, "dproj", "proj", "dzswd", nb, XD, K,
                 A=(1, nb), B=(XD, 1), acc=0)
        gl, sl = dev.grid(nb * XD)
        # d(total)/dz = the decoder's pull + 0.1*L1 + 0.1*w_w*SWD, all into dl
        dev.dispatch(cp, "scale", ["dzdec", "dl"],
                     U(nb * XD, fbits(1.0), fbits(1.0), sl), gl)
        dev.dispatch(cp, "scale", ["dzswd", "dl"],
                     U(nb * XD, fbits(1.0), fbits(1.0), sl), gl)
        for i in reversed(range(len(self.enc))):
            tag = self.enc[i]
            dh = "dl" if i == len(self.enc) - 1 else f"{tag}_dh"
            dxin = "dxin" if i == 0 else f"{self.enc[i - 1]}_dh"
            self._bwd(cp, tag, dh, dxin)
        cp.end()
        dev.submit(enc)
        if stop == "backward" or not update:
            return
        self.update()

    def update(self):
        dev = self.dev
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        for tag in self.grads:
            for name in ("W", "b", "gamma", "beta"):
                ln = int(np.prod(self.shape[f"{tag}_{name}"]))
                dev.dispatch(cp, "sq", [f"{tag}_g_{name}", f"{tag}_part_{name}"],
                             U(ln, 0, self.W * 64), self.W)
        cp.end()
        dev.submit(enc)
        self.t += 1
        c1, c2 = 1 - 0.9 ** self.t, 1 - 0.999 ** self.t
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        for tag in self.grads:
            for name in ("W", "b", "gamma", "beta"):
                ln = int(np.prod(self.shape[f"{tag}_{name}"]))
                dev.dispatch(cp, "adam", [f"{tag}_{name}", f"{tag}_m_{name}",
                                          f"{tag}_v_{name}", f"{tag}_g_{name}",
                                          "stat"],
                             U(ln, fbits(self.lr), 0, fbits(c1), fbits(c2)),
                             (ln + 63) // 64)
        cp.end()
        dev.submit(enc)

    # ---- readouts -----------------------------------------------------
    def loss(self):
        """(total, latent_loss, recon_loss) read back from the partials."""
        nb, G, XD, K = self.nb, self.G, self.XD, self.K
        l1z = float(self.dev.read("pl_l1z", (self.W,))[0]) / (nb * XD)
        swd = float(self.dev.read("pl_swd", (K,)).sum()) / (K * nb)
        mse = float(self.dev.read("pl_mse", (self.W,)).sum()) / (nb * G)
        l1r = float(self.dev.read("pl_l1r", (self.W,)).sum()) / (nb * G)
        lat = l1z + self.w_w * swd
        rec = mse + self.w_l1 * l1r
        return 0.1 * lat + 0.1 * self.w_recon * rec, lat, rec

    def grads_np(self):
        out = {}
        for tag in self.layers:
            for name in ("W", "b", "gamma", "beta"):
                out[f"{tag}_{name}"] = self.dev.read(f"{tag}_g_{name}",
                                                    self.shape[f"{tag}_{name}"])
        return out
