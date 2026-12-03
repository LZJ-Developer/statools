"""``BNStack``: encoder_site / decoder_site (networks.py:67-130)."""
import numpy as np

from statools.kernels.core import Device, U, fbits


class BNStack:
    """``encoder_site`` / ``decoder_site`` (networks.py:67-130).

    Four ``Linear -> BatchNorm1d -> ReLU`` layers and then a linear head -- the
    heads are linear in both nets (``return self.fc5(h4)``, ``return
    self.fc10(h9)``): the coordinate is not squashed and the reconstructed
    latent is not clipped. ``fc5`` takes 10 -> n_coord, ``fc10`` 1000 -> L.

    Batch norm keeps **no running estimates**. Upstream's site phase trains
    with the modules in train mode and ``Model.eval`` never calls ``.eval()``
    either (model.py:317-334), so every forward -- training or inference --
    normalises by the batch it is handed. That is why inference over all
    reference cells is one batch here and not chunks: chunking would normalise
    each chunk by its own statistics and quietly change ``map_A``.
    """

    def __init__(self, dev: Device, n, name, widths, d_in, d_out, seed,
                 scope, src, out=None, train=True):
        self.dev, self.n, self.name, self.scope = dev, int(n), name, scope
        self.train = train
        self.layer, self.arch, self.order = {}, {}, []
        rng = np.random.RandomState(seed)
        k, tag_src = int(d_in), src
        for i, w in enumerate(widths):
            tag = f"{name}{i + 1}"
            self._mk(tag, tag_src, k, int(w), "h", rng)
            self.order.append(tag)
            k, tag_src = int(w), tag
        tag = f"{name}{len(widths) + 1}"
        self._mk(tag, tag_src, k, int(d_out), "o", rng)
        self.order.append(tag)
        # the head writes into the caller's buffer when one is named
        self.out = out or f"{tag}_h"

    def _mk(self, tag, xin, k, out, kind, rng):
        """One ``nn.Linear`` plus its ``BatchNorm1d``, in the caller's scope."""
        b, dev = self.scope, self.dev
        r = 1.0 / np.sqrt(k)                       # nn.Linear's default init
        W = rng.uniform(-r, r, (k, out)).astype(np.float32)
        bias = rng.uniform(-r, r, out).astype(np.float32)
        b[f"{tag}_W"], b[f"{tag}_b"] = dev.up(W), dev.up(bias)
        b[f"{tag}_gamma"] = dev.up(np.ones(out, np.float32))
        b[f"{tag}_beta"] = dev.up(np.zeros(out, np.float32))
        for nm, shp in (("xp", (self.n, out)), ("y", (self.n, out)),
                        ("h", (self.n, out)), ("g", (self.n, out)),
                        ("dh", (self.n, out)), ("xh", (self.n, out))):
            b[f"{tag}_{nm}"] = dev.buf(shp)
        b[f"{tag}_bnstat"] = dev.buf(2 * out)
        shapes = {"W": (k, out), "b": (out,), "gamma": (out,),
                  "beta": (out,)}
        if not self.train:
            # inference: no gradients, no Adam moments. At 10,000 rows the
            # 1000-wide layer alone is 40 MB per tensor, so carrying three
            # unused families would triple the footprint of a forward pass.
            self.layer[tag] = {"xin": xin, "k": k, "w": int(out),
                               "kind": kind}
            self.arch[tag] = shapes
            return
        for nm in ("g_W", "g_b", "g_gamma", "g_beta"):
            b[f"{tag}_{nm}"] = dev.buf(shapes[nm[2:]])
        for nm, shp in shapes.items():
            b[f"{tag}_m_{nm}"] = dev.buf(shp)
            b[f"{tag}_v_{nm}"] = dev.buf(shp)
        self.layer[tag] = {"xin": xin, "k": k, "w": int(out), "kind": kind}
        self.arch[tag] = shapes

    def _src(self, tag):
        xin = self.layer[tag]["xin"]
        return f"{xin}_h" if xin in self.layer else xin

    def _fwd(self, cp, tag):
        dev, sc, n = self.dev, self.scope, self.n
        k, w, kind = self.layer[tag]["k"], self.layer[tag]["w"], \
            self.layer[tag]["kind"]
        dev.gemm(cp, self._src(tag), f"{tag}_W", f"{tag}_xp", n, w, k,
                 A=(k, 1), B=(w, 1), scope=sc)
        gb, sb = dev.grid(n * w)
        dev.dispatch(cp, "bias", [f"{tag}_b", f"{tag}_xp"], U(n * w, w, sb),
                     gb, scope=sc)
        if kind == "h":
            dev.dispatch(cp, "bnstats",
                         [f"{tag}_xp", f"{tag}_gamma", f"{tag}_beta",
                          f"{tag}_xh", f"{tag}_y", f"{tag}_bnstat"],
                         U(n, w), w, scope=sc)
            src, act = f"{tag}_y", 0
        else:
            src, act = f"{tag}_xp", 4
        dst = self.out if tag == self.order[-1] else f"{tag}_h"
        dev.dispatch(cp, "act", [src, dst], U(n * w, act, sb), gb, scope=sc)

    def _bwd(self, cp, tag, dh, dxin):
        dev, sc, n = self.dev, self.scope, self.n
        k, w, kind = self.layer[tag]["k"], self.layer[tag]["w"], \
            self.layer[tag]["kind"]
        gb, sb = dev.grid(n * w)
        dev.dispatch(cp, "scale", [dh, f"{tag}_g"],
                     U(n * w, fbits(1.0), fbits(0.0), sb), gb, scope=sc)
        if kind == "h":
            dev.dispatch(cp, "actg", [f"{tag}_y", f"{tag}_h", f"{tag}_g"],
                         U(n * w, 0, sb), gb, scope=sc)
            dev.dispatch(cp, "bnback",
                         [f"{tag}_g", f"{tag}_xh", f"{tag}_gamma",
                          f"{tag}_bnstat", f"{tag}_g_gamma",
                          f"{tag}_g_beta"], U(n, w), w, scope=sc)
        else:
            dev.dispatch(cp, "actg", [f"{tag}_xp", f"{tag}_h", f"{tag}_g"],
                         U(n * w, 4, sb), gb, scope=sc)
        dev.gemm(cp, self._src(tag), f"{tag}_g", f"{tag}_g_W", k, w, n,
                 A=(1, k), B=(w, 1), acc=0, scope=sc)
        dev.dispatch(cp, "colsum", [f"{tag}_g", f"{tag}_g_b"], U(n, w), w,
                     scope=sc)
        dev.gemm(cp, f"{tag}_g", f"{tag}_W", dxin, n, k, w,
                 A=(w, 1), B=(1, w), acc=0, scope=sc)

    def forward(self, cp):
        for tag in self.order:
            self._fwd(cp, tag)

    def backward(self, cp, dout, din):
        for i in reversed(range(len(self.order))):
            tag = self.order[i]
            # layer i+1 wrote its input gradient into *this* layer's dh
            # buffer (see the dxin argument below), so layer i reads its own
            dh = dout if i == len(self.order) - 1 else f"{self.order[i]}_dh"
            dx = din if i == 0 else f"{self.order[i - 1]}_dh"
            self._bwd(cp, tag, dh, dx)

    def params(self):
        out = {}
        for tag in self.order:
            for nm, shp in self.arch[tag].items():
                out[f"{tag}_{nm}"] = self.dev.read(f"{tag}_{nm}", shp,
                                                   self.scope)
        return out

    def grads(self):
        out = {}
        for tag in self.order:
            for nm, shp in self.arch[tag].items():
                out[f"{tag}_{nm}"] = self.dev.read(f"{tag}_g_{nm}", shp,
                                                   self.scope)
        return out

    def copy_weights_from(self, other):
        """Copy W/b/gamma/beta out of a stack with the same widths."""
        for tag in self.order:
            for nm, shp in self.arch[tag].items():
                arr = other.dev.read(f"{tag}_{nm}", shp, other.scope)
                self.dev.queue.write_buffer(
                    self.scope[f"{tag}_{nm}"], 0,
                    np.ascontiguousarray(arr, np.float32).tobytes())
        self.dev.queue.submit([])
