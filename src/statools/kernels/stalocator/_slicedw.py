"""``SlicedW``: the sliced-Wasserstein term and its gradient."""
import numpy as np

from statools.kernels.core import Device, U, fbits


# ---------------------------------------------------------------- SWD
class SlicedW:
    """``sliced_wasserstein_distance`` between two latents, 500 projections,
    with the gradient routed back through both sorts."""

    def __init__(self, dev: Device, n, L, K=500):
        # attach is defined by the package; a module-level import would cycle.
        from statools.kernels.stalocator import attach
        attach(dev)
        self.dev = dev
        self.n, self.L, self.K = int(n), int(L), int(K)
        self.S = 1 << int(np.ceil(np.log2(self.n)))
        if self.S > 1024:
            raise ValueError("bsort carries 1024 slots per row")
        n, L, K, S = self.n, self.L, self.K, self.S
        self.b = {"za": dev.buf((n, L)), "zb": dev.buf((n, L)),
                  "proj": dev.buf((K, L)),
                  "pza": dev.buf((K, n)), "pzb": dev.buf((K, n)),
                  "sza": dev.buf((K, S)), "szb": dev.buf((K, S)),
                  "ixa": dev.buf((K, S), np.uint32),
                  "ixb": dev.buf((K, S), np.uint32),
                  "ds": dev.buf((K, S)),
                  "dpa": dev.buf((K, n)), "dpb": dev.buf((K, n)),
                  "dza": dev.buf((n, L)), "dzb": dev.buf((n, L)),
                  "part": dev.buf(K), "sum": dev.buf(1)}

    def set_inputs(self, za, zb):
        q = self.dev.queue
        q.write_buffer(self.b["za"], 0,
                       np.ascontiguousarray(za, np.float32).tobytes())
        q.write_buffer(self.b["zb"], 0,
                       np.ascontiguousarray(zb, np.float32).tobytes())

    def run(self, proj):
        dev, b, n, L, K, S = self.dev, self.b, self.n, self.L, self.K, self.S
        dev.queue.write_buffer(b["proj"], 0,
                               np.ascontiguousarray(proj, np.float32).tobytes())
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        dev.gemm(cp, "proj", "za", "pza", K, n, L, A=(L, 1), B=(1, L),
                 scope=b)
        dev.gemm(cp, "proj", "zb", "pzb", K, n, L, A=(L, 1), B=(1, L),
                 scope=b)
        dev.dispatch(cp, "bsort", ["pza", "sza", "ixa"], U(S, K, n, n), K,
                     scope=b)
        dev.dispatch(cp, "bsort", ["pzb", "szb", "ixb"], U(S, K, n, n), K,
                     scope=b)
        dev.dispatch(cp, "swd", ["sza", "szb", "ds", "part"], U(K, S, n), K,
                     scope=b)
        dev.dispatch(cp, "sumv", ["part", "sum"], U(K), 1, scope=b)
        sc = fbits(2.0 / (K * n))
        dev.dispatch(cp, "scat", ["ixa", "ds", "dpa"], U(K, n, sc, S),
                     (K * n + 63) // 64, scope=b)
        dev.dispatch(cp, "scat", ["ixb", "ds", "dpb"],
                     U(K, n, fbits(-2.0 / (K * n)), S), (K * n + 63) // 64,
                     scope=b)
        dev.gemm(cp, "dpa", "proj", "dza", n, L, K, A=(1, n), B=(L, 1),
                 scope=b)
        dev.gemm(cp, "dpb", "proj", "dzb", n, L, K, A=(1, n), B=(L, 1),
                 scope=b)
        cp.end()
        dev.submit(enc)

    def read(self, name, shape):
        return self.dev.read(name, shape, self.b)

    def value(self):
        return float(self.read("sum", (1,))[0]) / (self.K * self.n)

    def grads(self):
        return (self.read("dza", (self.n, self.L)),
                self.read("dzb", (self.n, self.L)))

    def sorted_rows(self):
        return (self.read("sza", (self.K, self.S)),
                self.read("szb", (self.K, self.S)))
