"""Conditional four-block epsilon MLP. Same scheduler and optimizer as Train."""

import numpy as np

from statools.kernels.core import U
from statools.kernels.stadiffuser._ae_build import _AEBuild
from statools.kernels.stadiffuser._mlp_shaders import SHADERS
from statools.kernels.stadiffuser._simulate import Simulate
from statools.kernels.stadiffuser._train import Train
from statools.kernels.stadiffuser._weights import condition_weights

W = 256


def init_mlp(rng):
    w = condition_weights(rng)

    def linear(name, ci, co):
        for tag, shape in ((".weight", (co, ci)), (".bias", (co,))):
            w[name + tag] = (rng.uniform(-1, 1, shape) / np.sqrt(ci)).astype("f")

    def norm(name):
        w[name + ".weight"] = np.ones(W, "f")
        w[name + ".bias"] = np.zeros(W, "f")

    linear("c0", 80, W)
    linear("c1", W, W)
    linear("inp", 32, W)
    for i in range(4):
        norm(f"n{i}")
        linear(f"a{i}", W, 2 * W)
        linear(f"f{i}", W, 2 * W)
        linear(f"h{i}", 2 * W, W)
    norm("last")
    linear("out", W, 32)
    return w


class _Residual(_AEBuild):
    def _position(self, coords):
        for name, code in SHADERS.items():
            if name not in self.dev.pipe:
                self.dev.pipe[name] = self.dev.dev.create_compute_pipeline(
                    layout="auto",
                    compute={
                        "module": self.dev.dev.create_shader_module(code=code),
                        "entry_point": "main",
                    },
                )
        if coords.shape == (self.n, 64):
            self.width = 64
            self.b["spat"] = self.dev.up(np.asarray(coords, np.float32))
        else:
            self.width = 32
            super()._position(coords)

    def _tmp(self, name, width=W):
        if name not in self.b:
            self.b[name] = self.dev.buf((self.n, width))
        return name

    def _point(self, cp, name, buffers, width=W, *extra):
        total = self.n * width
        g, stride = self.dev.grid(total)
        self.dev.dispatch(cp, name, buffers, U(total, stride, *extra), g, scope=self.b)

    def _condition(self, cp, rows):
        self._point(
            cp,
            "sd_cond",
            ["spat", "fbrows" if rows else "fb", "emb"],
            80,
            self.width,
            16 if rows else 0,
        )

    def denoise_layers(self, cp, eps_out="eps"):
        n, tmp = self.n, self._tmp
        for i in range(2):
            self._lin(
                cp, "emb" if i == 0 else "c0", f"c{i}", tmp(f"u{i}"), n, 80 if i == 0 else W, W
            )
            self._point(cp, "sd_silu", [f"u{i}", tmp(f"c{i}")])
        self._lin(cp, "x", "inp", tmp("y0"), n, 32, W)
        for i in range(4):
            self._gn(cp, f"y{i}", f"n{i}", tmp(f"n{i}"), W)
            self._lin(cp, "c1", f"a{i}", tmp(f"a{i}", 2 * W), n, W, 2 * W)
            self._point(cp, "sd_mod", [f"n{i}", f"a{i}", tmp(f"m{i}")], W, W)
            self._lin(cp, f"m{i}", f"f{i}", tmp(f"f{i}", 2 * W), n, W, 2 * W)
            self._point(cp, "sd_silu", [f"f{i}", tmp(f"s{i}", 2 * W)], 2 * W)
            self._lin(cp, f"s{i}", f"h{i}", tmp(f"y{i + 1}"), n, 2 * W, W)
            self._flat(cp, f"y{i + 1}", f"y{i}", n * W)
        self._gn(cp, "y4", "last", tmp("last"), W)
        self._lin(cp, "last", "out", eps_out, n, W, 32)


class MLPSample(_Residual, Simulate):
    """Inference with resident weights and query-specific conditioning."""


class MLPTrain(_Residual, Train):
    def backward(self):
        n, tmp = self.n, self._tmp
        tmp("lnstat", 2)
        tmp("lnp1")
        tmp("lnp2")
        enc = self.dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        self._linb(cp, "last", "dn", "out", tmp("dl"), n, W, 32)
        self._gnb(cp, "y4", "dl", "last", tmp("dy"), W)
        for i in reversed(range(4)):
            self._linb(cp, f"s{i}", "dy", f"h{i}", tmp("df", 2 * W), n, 2 * W, W)
            self._point(cp, "sd_silub", [f"f{i}", "df"], 2 * W)
            self._linb(cp, f"m{i}", "df", f"f{i}", tmp("dm"), n, W, 2 * W)
            self._point(
                cp, "sd_modb", [f"n{i}", f"a{i}", "dm", tmp("da", 2 * W), tmp("dnorm")], W, W
            )
            self._linb(cp, "c1", "da", f"a{i}", tmp("dc"), n, W, 2 * W, acc=int(i < 3))
            self._gnb(cp, f"y{i}", "dnorm", f"n{i}", tmp("dx"), W)
            self._flat(cp, "dy", "dx", n * W)
        self._linb(cp, "x", "dy", "inp", None, n, 32, W)
        self._point(cp, "sd_silub", ["u1", "dc"])
        self._linb(cp, "c0", "dc", "c1", tmp("dc0"), n, W, W)
        self._point(cp, "sd_silub", ["u0", "dc0"])
        self._linb(cp, "emb", "dc0", "c0", None, n, 80, W)
        cp.end()
        self.dev.submit(enc)
