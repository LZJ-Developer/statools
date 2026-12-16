"""stavelo: the same four-layer pass, ending in a velocity field.

    xp1  = x @ w1                     (x is [s | u], so w1 is (2F, H1))
    h1   = elu(attention pass over xp1)
    h2   = plain pass over h1 @ w2    -- conv2 carries no attention
    h3   = elu(tied-attention pass over h2 @ w3)
    raw  = plain pass over h3 @ w4    -- conv4 carries no attention
    a,b,g = softplus(raw) + 1e-6, three blocks of F
    ds   = b*u - g*s ;  du = a - b*u
    loss = w1*(1 - cos(ds, ds_obs)).mean() + w2*(1 - cos(du, du_obs)).mean()

Two things differ from stagate and both matter: conv2 and conv4 are **not**
attention-weighted -- the message pass is a plain sum -- and stavelo has no
weight tying (stagate's conv3/conv4 are views of conv1/conv2; stavelo's are
independent parameters).

The plain passes reuse the attention kernels with an all-ones weight, so the
message pass, its backward and the attention path exist once.
"""
import numpy as np

from statools.kernels.core import Device, Graph, U, fbits


class Veloc:
    def __init__(self, x, src, dst, obs, dims, seed=0, lr=1e-3, wd=1e-4,
                 max_norm=5.0, term_w=(1.0, 1.0)):
        """``obs`` is a dict with the observed rates: s, u, ds, du, each (n, F)."""
        self.dev = Device()
        self.n, self.e = x.shape[0], int(np.asarray(src).size)
        self.graph = Graph(self.dev, src, dst, self.n)
        self.F, self.H1, self.H2, self.H3 = dims
        self.lr, self.wd, self.max_norm, self.W = lr, wd, max_norm, 4096
        self.term_w = term_w
        n, F = self.n, self.F
        z = self.dev.buf
        self.b = {
            "x": self.dev.up(x.astype(np.float32)),
            "u": self.dev.up(obs["u"].astype(np.float32)),
            "s": self.dev.up(obs["s"].astype(np.float32)),
            "ds_obs": self.dev.up(obs["ds"].astype(np.float32)),
            "du_obs": self.dev.up(obs["du"].astype(np.float32)),
            "xp1": z((n, self.H1)), "out1": z((n, self.H1)), "h1": z((n, self.H1)),
            "xp2": z((n, self.H2)), "h2": z((n, self.H2)),
            "xp3": z((n, self.H3)), "out3": z((n, self.H3)), "h3": z((n, self.H3)),
            "xp4": z((n, 3 * F)), "raw": z((n, 3 * F)), "out": z((n, 3 * F)),
            "ds": z((n, F)), "du": z((n, F)),
            "dds": z((n, F)), "ddu": z((n, F)), "draw": z((n, 3 * F)),
            "dxp1": z((n, self.H1)), "dxp2": z((n, self.H2)),
            "dxp3": z((n, self.H3)), "dxp4": z((n, 3 * F)),
            "dh1": z((n, self.H1)), "dh2": z((n, self.H2)), "dh3": z((n, self.H3)),
            "du_s": z(n), "du_d": z(n), "sc": z(self.e), "ex": z(self.e),
            "den": z(n), "mx": z(n), "att": z(self.e), "datt": z(self.e),
            "dden": z(n), "dug": z(self.e), "dus": z(n), "dud": z(n),
            "pds": z(n), "pdu": z(n), "loss": z(1), "stat": z(4),
        }
        rng = np.random.RandomState(seed)

        def xav(i, j):
            return (rng.randn(i, j) * (1.414 * np.sqrt(2.0 / (i + j)))
                    ).astype(np.float32)
        init = {"w1": xav(2 * F, self.H1),
                "a1s": (rng.randn(self.H1) * 1.414).astype(np.float32),
                "a1d": (rng.randn(self.H1) * 1.414).astype(np.float32),
                "w2": xav(self.H1, self.H2), "w3": xav(self.H2, self.H3),
                "w4": xav(self.H3, 3 * F)}
        self.init = init
        self.shape = {k: v.shape for k, v in init.items()}
        self.g, self.mom = {}, {}
        for k, v in init.items():
            self.b[k] = self.dev.up(v)
            self.g[k] = z(v.shape)
            self.mom[k] = (z(v.shape), z(v.shape))
            self.b[f"g_{k}"] = self.g[k]
            self.b[f"m_{k}"], self.b[f"v_{k}"] = self.mom[k]
            self.b[f"part_{k}"] = z(self.W)
        self.dev.register(self.b, self.graph.b)
        self.t = 0

    # ---- passes -------------------------------------------------------
    def _copy(self, cp, src, dst, ln):
        """``dst = src``, and its own transpose is the same copy.

        conv2 and conv4 are called with ``attention=False``, which returns the
        linear projection *before* the message pass (``gat_conv.py:155-156``).
        stagate's port has the same two layers and computes ``z = h1 @ w2``
        with no aggregation; this module summed the neighbours instead, which
        puts h2 at the array's own scale (4.7x off the vendored model)."""
        g, stride = self.dev.grid(ln)
        self.dev.dispatch(cp, "scale", [src, dst],
                          U(ln, fbits(1.0), fbits(0.0), stride), g)

    def forward(self):
        dev, n, e = self.dev, self.n, self.e
        F = self.F
        H1, H2, H3 = self.H1, self.H2, self.H3
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        dev.gemm(cp, "x", "w1", "xp1", n, H1, 2 * F, A=(2 * F, 1), B=(H1, 1))
        dev.gemm(cp, "xp1", "a1s", "du_s", n, 1, H1, A=(H1, 1), B=(1, 1))
        dev.gemm(cp, "xp1", "a1d", "du_d", n, 1, H1, A=(H1, 1), B=(1, 1))
        dev.dispatch(cp, "score", ["du_s", "du_d", "src", "dst", "sc"], U(e, 0),
                     (e + 63) // 64)
        dev.dispatch(cp, "mx", ["sc", "sd", "ed", "mx"], U(n), n)
        dev.dispatch(cp, "exp", ["sc", "mx", "dst", "ex"], U(e), (e + 63) // 64)
        dev.dispatch(cp, "gsum", ["ex", "sd", "ed", "idx", "den"], U(n, 0, 0), n)
        dev.dispatch(cp, "att", ["ex", "den", "dst", "att"], U(e), (e + 63) // 64)
        dev.dispatch(cp, "msg", ["att", "xp1", "src", "sd", "ed", "out1"], U(n, H1), n)
        g1, s1 = dev.grid(n * H1)
        dev.dispatch(cp, "elu", ["out1", "h1"], U(n * H1, 0, s1), g1)
        dev.gemm(cp, "h1", "w2", "xp2", n, H2, H1, A=(H1, 1), B=(H2, 1))
        self._copy(cp, "xp2", "h2", n * H2)
        dev.gemm(cp, "h2", "w3", "xp3", n, H3, H2, A=(H2, 1), B=(H3, 1))
        dev.dispatch(cp, "msg", ["att", "xp3", "src", "sd", "ed", "out3"], U(n, H3), n)
        g3, s3 = dev.grid(n * H3)
        dev.dispatch(cp, "elu", ["out3", "h3"], U(n * H3, 0, s3), g3)
        dev.gemm(cp, "h3", "w4", "xp4", n, 3 * F, H3, A=(H3, 1), B=(3 * F, 1))
        self._copy(cp, "xp4", "raw", n * 3 * F)
        g, st = dev.grid(n * 3 * F)
        dev.dispatch(cp, "splus", ["raw", "out"], U(n * 3 * F, 0, st), g)
        g, st = dev.grid(n * F)
        dev.dispatch(cp, "head", ["out", "u", "s", "ds", "du"],
                     U(n, F, st), g)
        cp.end()
        dev.submit(enc)

    def step(self, *, report=True):
        """Forward, both cosine terms, the backward, the clip and Adam."""
        dev, n, e, F = self.dev, self.n, self.e, self.F
        H1, H2, H3 = self.H1, self.H2, self.H3
        g1, s1 = dev.grid(n * H1)
        g3, s3 = dev.grid(n * H3)
        b = self.b
        self.forward()
        self.t += 1
        enc = dev.create_command_encoder()
        for k in self.g:
            enc.clear_buffer(self.g[k], 0, int(np.prod(self.shape[k])) * 4)
        enc.clear_buffer(b["datt"], 0, e * 4)
        cp = dev.pass_(enc)
        w1s, w2s = self.term_w[0] / n, self.term_w[1] / n
        dev.dispatch(cp, "cosg", ["du", "du_obs", "ddu", "pdu"], U(n, F, fbits(w2s)), n)
        dev.dispatch(cp, "cosg", ["ds", "ds_obs", "dds", "pds"], U(n, F, fbits(w1s)), n)
        dev.dispatch(cp, "split", ["raw", "dds", "ddu", "u", "s", "draw"],
                     U(n, F), (n * F + 63) // 64)
        self._copy(cp, "draw", "dxp4", n * 3 * F)
        dev.gemm(cp, "h3", "dxp4", "g_w4", H3, 3 * F, n, A=(1, H3), B=(3 * F, 1), acc=1)
        dev.gemm(cp, "dxp4", "w4", "dh3", n, H3, 3 * F, A=(3 * F, 1), B=(1, 3 * F))
        dev.dispatch(cp, "elug", ["out3", "h3", "dh3"], U(n * H3, 0, s3), g3)
        dev.dispatch(cp, "datt", ["dh3", "xp3", "src", "dst", "datt"], U(e, H3),
                     (e + 63) // 64)
        dev.dispatch(cp, "dxs", ["att", "dh3", "ss", "es", "idx", "dst_s", "dxp3"],
                     U(n, H3), n)
        dev.gemm(cp, "h2", "dxp3", "g_w3", H2, H3, n, A=(1, H2), B=(H3, 1), acc=1)
        dev.gemm(cp, "dxp3", "w3", "dh2", n, H2, H3, A=(H3, 1), B=(1, H3))
        self._copy(cp, "dh2", "dxp2", n * H2)
        dev.gemm(cp, "h1", "dxp2", "g_w2", H1, H2, n, A=(1, H1), B=(H2, 1), acc=1)
        dev.gemm(cp, "dxp2", "w2", "dh1", n, H1, H2, A=(H2, 1), B=(1, H2))
        dev.dispatch(cp, "elug", ["out1", "h1", "dh1"], U(n * H1, 0, s1), g1)
        dev.dispatch(cp, "datt", ["dh1", "xp1", "src", "dst", "datt"], U(e, H1),
                     (e + 63) // 64)
        dev.dispatch(cp, "dxs", ["att", "dh1", "ss", "es", "idx", "dst_s", "dxp1"],
                     U(n, H1), n)
        dev.dispatch(cp, "dden", ["datt", "att", "den", "dst", "sd", "ed", "dden"],
                     U(n), n)
        dev.dispatch(cp, "dukv", ["datt", "den", "dden", "ex", "sc", "dst", "dug"],
                     U(e, 0), (e + 63) // 64)
        dev.dispatch(cp, "gsum", ["dug", "sd", "ed", "idx", "dud"], U(n, 0, 0), n)
        dev.dispatch(cp, "gsum", ["dug", "ss", "es", "idx", "dus"], U(n, 1, 0), n)
        dev.gemm(cp, "xp1", "dus", "g_a1s", H1, 1, n, A=(1, H1), B=(1, 1), acc=1)
        dev.gemm(cp, "xp1", "dud", "g_a1d", H1, 1, n, A=(1, H1), B=(1, 1), acc=1)
        dev.dispatch(cp, "rank1", ["dus", "a1s", "dxp1"], U(n, H1), n)
        dev.dispatch(cp, "rank1", ["dud", "a1d", "dxp1"], U(n, H1), n)
        dev.gemm(cp, "x", "dxp1", "g_w1", 2 * F, H1, n, A=(1, 2 * F), B=(H1, 1), acc=1)
        for k in self.g:
            dev.dispatch(cp, "sq", [f"g_{k}", f"part_{k}"],
                         U(int(np.prod(self.shape[k])), 0, self.W * 64), self.W)
        cp.end()
        dev.submit(enc)

        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        dev.dispatch(cp, "final",
                     ["pds", "part_w1", "part_a1s", "part_a1d", "part_w2",
                      "part_w3", "part_w4", "stat"],
                     U(1, fbits(self.max_norm), self.W), 1)
        cp.end()
        dev.submit(enc)
        c1, c2 = 1 - 0.9 ** self.t, 1 - 0.999 ** self.t
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        for k in self.g:
            ln = int(np.prod(self.shape[k]))
            dev.dispatch(cp, "adam", [k, f"m_{k}", f"v_{k}", f"g_{k}", "stat"],
                         U(ln, fbits(self.lr), fbits(self.wd), fbits(c1), fbits(c2)),
                         (ln + 63) // 64)
        cp.end()
        dev.submit(enc)
        if not report:
            return None
        return float(self.dev.read("pds", (n,)).sum() + self.dev.read("pdu", (n,)).sum())

    def grads(self):
        return {k: self.dev.read(f"g_{k}", sh) for k, sh in self.shape.items()}
