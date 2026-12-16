"""Single-GAT negative-binomial VAE and graph-free expression decoder (E5)."""

import numpy as np

from statools.kernels.core import Graph, U, fbits
from statools.kernels.stadiffuser import _opt
from statools.kernels.stadiffuser._ae_build import _AEBuild
from statools.kernels.stadiffuser._autoencoder import Autoencoder
from statools.kernels.stadiffuser._count_shaders import SHADERS
from statools.kernels.stadiffuser._mlp_shaders import SHADERS as MLP
from statools.kernels.stadiffuser._shaders import attach


def init_count(rng, genes=2000, h=512, l=32):
    w = {}

    def linear(key, a, b):
        w[key + ".weight"] = rng.uniform(-1, 1, (b, a)).astype("f") / float(a**0.5)
        w[key + ".bias"] = rng.uniform(-1, 1, b).astype("f") / float(a**0.5)

    for name, width in (("sn", h), ("act", l), ("tn", h)):
        w[name + ".weight"] = np.ones(width, "f")
        w[name + ".bias"] = np.zeros(width, "f")
    linear("stem", genes, h)
    linear("mean", l, l)
    linear("logvar", l, l)
    w["logvar.bias"].fill(-2)
    linear("up", l, h)
    linear("tail", h, genes)
    w["logtheta"] = np.zeros(genes, "f")
    w["gat.bias"] = np.zeros(l, "f")
    w["gat.lin.weight"] = rng.uniform(-1, 1, (l, h)).astype("f") * float((6 / (h + l)) ** 0.5)
    for k in ("src", "dst"):
        w["gat.att_" + k] = rng.uniform(-1, 1, l).astype("f") * float((6 / (1 + l)) ** 0.5)
    return w


class PointDecoder(_AEBuild):
    """Decode posterior coordinates with no graph, section or depth input."""

    def __init__(self, dev, n, w, *, train=False, shared=None):
        attach(dev)
        for name, code in (SHADERS | {k: MLP[k] for k in ("sd_silu", "sd_silub")}).items():
            if name not in dev.pipe:
                dev.pipe[name] = dev.dev.create_compute_pipeline(
                    layout="auto",
                    compute={
                        "module": dev.dev.create_shader_module(code=code),
                        "entry_point": "main",
                    },
                )
        self.dev, self.n = dev, int(n)
        self.H, self.L = w["up.weight"].shape
        self.G = w["tail.weight"].shape[0]
        if not 1 <= self.n <= 65535:
            raise ValueError("decoder batch outside dispatch range")
        self.shared = shared
        self.keys = sorted(k for k in w if train or k.startswith(("up.", "tn.", "tail.")))
        self.shape = {k: w[k].shape for k in self.keys}
        self.size = {k: w[k].size for k in self.keys}
        self.tpose = [k for k in self.keys if w[k].ndim == 2]
        b = self.b = {}
        for k in self.keys:
            if train or k not in self.tpose:
                b["w:" + k] = (
                    dev.up(np.ascontiguousarray(w[k], "f")) if shared is None else shared["w"][k]
                )
            if k in self.tpose:
                b["t:" + k] = (
                    dev.up(np.ascontiguousarray(w[k].T, "f")) if shared is None else shared["t"][k]
                )
            if train:
                b["g:" + k] = dev.buf(self.size[k])
                for tag in ("m", "v"):
                    b[tag + ":" + k] = dev.buf(self.size[k]) if shared is None else shared[tag][k]
        for names, width in [("z", self.L), ("up tn th", self.H), ("logits prob expr", self.G)]:
            for key in names.split():
                b[key] = dev.buf((n, width))

    def point(self, cp, key, names, width, *values):
        size = self.n * width
        g, s = self.dev.grid(size)
        self.dev.dispatch(cp, key, names.split(), U(size, s, *values), g, scope=self.b)

    def decode_layers(self, cp):
        self._lin(cp, "z", "up", "up", self.n, self.L, self.H)
        self._gn(cp, "up", "tn", "tn", self.H)
        self.point(cp, "sd_silu", "tn th", self.H)
        self._lin(cp, "th", "tail", "logits", self.n, self.H, self.G)
        self.dev.dispatch(
            cp, "nb_soft", ["logits", "prob", "expr"], U(self.G), self.n, scope=self.b
        )

    def decode(self, z):
        if z.shape != (self.n, self.L) or not np.isfinite(z).all():
            raise ValueError("expected finite (spots, latent width) array")
        self.dev.queue.write_buffer(self.b["z"], 0, np.ascontiguousarray(z, "f"))
        enc = self.dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        self.decode_layers(cp)
        cp.end()
        self.dev.submit(enc)
        return self.dev.read("expr", (self.n, self.G), scope=self.b)

    def release(self):
        self.dev.forget_buffers({id(buf) for buf in self.b.values()})
        for buf in self.b.values():
            buf.destroy()
        self.b.clear()


class CountVAE(PointDecoder, Autoencoder):
    """Use the resident GAT, optimizer and pair protocol of the section AE."""

    def __init__(self, dev, n, w, src, dst, shared=None):
        PointDecoder.__init__(self, dev, n, w, train=True, shared=shared)
        self.graph = Graph(dev, src, dst, n)
        self.e = self.graph.e
        self.gats = [("gat", self.H, self.L, 0.0)]
        self.gat_in = ["drop"]
        self.step_no = 0 if shared is None else shared["step"]
        self.lr, self.wd, self.max_norm = 1e-4, 1e-6, 5.0
        b = self.b
        b.update(self.graph.b)
        self._chunks = _opt.chunks(dev, b, self.keys, self.size)
        self.PLOSS = n
        for key, size in (("stat", 3), ("gpart", len(self.keys)), ("lnstat", 2 * n)):
            b[key] = dev.buf(size)
        for names, width in [
            ("x raw dlogits nll score dt", self.G),
            ("stem sn sh mask drop dx0 lnp1 lnp2 dth dtn dup ddrop dsn dstem", self.H),
            ("xp0 out0 dxp0 act feat n2E lv noise dz dm dlv df da dg", self.L),
            ("depth ploss us0 ud0 mx0 den0 dus0 dud0 dden0", 1),
        ]:
            for key in names.split():
                b[key] = dev.buf((n, width))
        for name in ["s", "ex", "att", "batt", "du", "datt", "dattm"]:
            b[name + "0"] = dev.buf(self.e)
        b["mu0"] = dev.up(np.ones(self.e, "f"))

    def put(self, key, x):
        self.dev.queue.write_buffer(self.b[key], 0, np.ascontiguousarray(x, "f"))

    def counts(self, c):
        if (
            c.shape != (self.n, self.G)
            or not np.isfinite(c).all()
            or c.min() < 0
            or not np.equal(c, np.floor(c)).all()
            or c.max() > 2**24 - 1
        ):
            raise ValueError("expected raw nonnegative integer counts")
        self.put("raw", c)
        self.put("depth", c.sum(1))
        self.put("x", np.log1p(c.astype("f")))

    def forward_count(self, mask, noise):
        n, h, l = self.n, self.H, self.L
        self.put("mask", mask)
        self.put("noise", noise)
        enc = self.dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        self._lin(cp, "x", "stem", "stem", n, self.G, h)
        self._gn(cp, "stem", "sn", "sn", h)
        self.point(cp, "sd_silu", "sn sh", h)
        g, s = self.dev.grid(n * h)
        self.dev.dispatch(cp, "mul", ["sh", "mask", "drop"], U(n * h, s), g, scope=self.b)
        self._gat_fwd(cp, "drop", 0)
        self.point(cp, "nb_bias", "w:gat.bias out0", l, l)
        self._gn(cp, "out0", "act", "act", l)
        self.point(cp, "sd_silu", "act feat", l)
        self._lin(cp, "feat", "mean", "n2E", n, l, l)
        self._lin(cp, "feat", "logvar", "lv", n, l, l)
        self.point(cp, "nb_sample", "n2E lv noise z", l)
        self.decode_layers(cp)
        self.point(cp, "nb_loss", "raw prob depth w:logtheta nll score dt", self.G, self.G)
        self.dev.dispatch(
            cp,
            "nb_center",
            ["score", "prob", "nll", "dlogits", "ploss"],
            U(self.G, n * self.G),
            n,
            scope=self.b,
        )
        cp.end()
        self.dev.submit(enc)

    def run_counts(self, c):
        self.counts(c)
        self.forward_count(np.ones((self.n, self.H), "f"), np.zeros((self.n, self.L), "f"))
        return self.latent(), self.read("expr", (self.n, self.G))

    def backward_count(self, beta, paired=False):
        d, n, h, l = self.dev, self.n, self.H, self.L
        enc = d.create_command_encoder()
        enc.clear_buffer(self.b["datt0"])
        cp = enc.begin_compute_pass()
        d.dispatch(cp, "colsum", ["dt", "g:logtheta"], U(n, self.G), self.G, scope=self.b)
        self._linb(cp, "th", "dlogits", "tail", "dth", n, h, self.G)
        self.point(cp, "sd_silub", "tn dth", h)
        self._gnb(cp, "up", "dth", "tn", "dup", h)
        self._linb(cp, "z", "dup", "up", "dz", n, l, h)
        self.point(cp, "nb_path", "n2E lv noise dz dm dlv", l, fbits(beta / (n * self.G)))
        if paired:
            self._flat(cp, "dm", "triplet", n * l)
        self._linb(cp, "feat", "dm", "mean", "df", n, l, l)
        self._linb(cp, "feat", "dlv", "logvar", "df", n, l, l, acc=1)
        self.point(cp, "sd_silub", "act df", l)
        self._gnb(cp, "out0", "df", "act", "dg", l)
        d.dispatch(cp, "colsum", ["dg", "g:gat.bias"], U(n, l), l, scope=self.b)
        self._gat_bwd(cp, "dg", 0)
        g, s = d.grid(n * h)
        d.dispatch(cp, "mul", ["dx0", "mask", "dsn"], U(n * h, s), g, scope=self.b)
        self.point(cp, "sd_silub", "sn dsn", h)
        self._gnb(cp, "stem", "dsn", "sn", "dstem", h)
        self._linb(cp, "x", "dstem", "stem", None, n, self.G, h)
        cp.end()
        d.submit(enc)

    def release(self):
        Autoencoder.release(self)
