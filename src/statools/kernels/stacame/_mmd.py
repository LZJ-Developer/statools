"""``MMD``: the RBF-kernel MMD between two blocks over the same features."""
import numpy as np

from statools.kernels.core import Device, U, fbits


class MMD:
    """``MMDLoss(RBF())`` for two blocks over the same features."""

    def __init__(self, dev: Device, n, m, d):
        # attach is defined by the package; a module-level import would cycle.
        from statools.kernels.stacame import attach
        attach(dev)
        self.dev = dev
        self.n, self.m, self.d = int(n), int(m), int(d)
        self.N = self.n + self.m
        N, n, m, d = self.N, self.n, self.m, self.d
        self.b = {
            "x": dev.buf((n, d)), "y": dev.buf((m, d)),
            "z": dev.buf((N, d)), "nr": dev.buf(N),
            "zdot": dev.buf((N, N)), "d2": dev.buf((N, N)),
            "d2d": dev.buf((N, N)),
            "ones": dev.up(np.ones(N, np.float32)),
            "c": dev.buf((N, N)), "s": dev.buf(N),
            "part": dev.buf(65536), "sum": dev.buf(1), "bw": dev.buf(6),
            "vsum": dev.buf(1),
            "dz": dev.buf((N, d)), "dx": dev.buf((n, d)), "dy": dev.buf((m, d)),
        }

    def set_inputs(self, X, Y):
        q = self.dev.queue
        q.write_buffer(self.b["x"], 0,
                       np.ascontiguousarray(X, np.float32).tobytes())
        q.write_buffer(self.b["y"], 0,
                       np.ascontiguousarray(Y, np.float32).tobytes())

    def run(self):
        """One encoder for value, coefficient matrix and dX/dY -- no host sync."""
        dev, b = self.dev, self.b
        N, n, m, d = self.N, self.n, self.m, self.d
        g2, s2 = dev.grid(N * N)
        gl, sl = dev.grid(N * d)
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        dev.dispatch(cp, "mmd_cat", ["x", "y", "z"], U(N * d, n * d, sl), gl,
                     scope=b)
        dev.dispatch(cp, "mmd_norm", ["z", "nr"], U(N, d), N, scope=b)
        dev.gemm(cp, "z", "z", "zdot", N, N, d, A=(d, 1), B=(1, d), scope=b)
        dev.dispatch(cp, "mmd_d2", ["nr", "zdot", "d2"], U(N * N, N, s2), g2,
                     scope=b)
        # the bandwidth: sum of the whole matrix / (N^2 - N), a constant
        dev.dispatch(cp, "mmd_bw", ["d2", "part"], U(N * N, s2), g2, scope=b)
        dev.dispatch(cp, "sumv", ["part", "sum"], U(g2), 1, scope=b)
        dev.dispatch(cp, "mmd_inv", ["sum", "bw"],
                     U(0, fbits(1.0 / (N * N - N))), 1, scope=b)
        # value and the gradient's coefficient matrix, in one pass
        dev.dispatch(cp, "mmd_pair", ["d2", "bw", "c", "part"],
                     U(N * N, N, n, s2, fbits(1.0 / n ** 2),
                       fbits(-2.0 / (n * m)), fbits(1.0 / m ** 2),
                       fbits(4.0 / (n * m))), g2, scope=b)
        dev.dispatch(cp, "sumv", ["part", "vsum"], U(g2), 1, scope=b)
        dev.gemm(cp, "c", "ones", "s", N, 1, N, A=(N, 1), B=(1, 1), scope=b)
        dev.dispatch(cp, "mmd_diag", ["s", "c"], U(N, N), (N + 63) // 64,
                     scope=b)
        dev.gemm(cp, "c", "z", "dz", N, d, N, A=(N, 1), B=(d, 1), scope=b)
        dev.dispatch(cp, "mmd_split", ["dz", "dx", "dy"], U(N * d, n * d, sl),
                     gl, scope=b)
        cp.end()
        dev.submit(enc)

    # ---- readouts -----------------------------------------------------
    def value(self):
        return float(self.dev.read("vsum", (1,), self.b)[0])

    def bandwidth(self):
        return float(self.dev.read("bw", (6,), self.b)[0])

    def grads(self):
        """d(value)/dX, d(value)/dY -- resident in ``dx`` and ``dy``."""
        return (self.dev.read("dx", (self.n, self.d), self.b),
                self.dev.read("dy", (self.m, self.d), self.b))

    def pairwise(self, direct=False):
        """The d2 matrix ``run`` used, or the direct-difference route on the
        same ``z``. The direct route is for the cross-check only."""
        dev, b, N, d = self.dev, self.b, self.N, self.d
        if direct:
            g, s = dev.grid(N * N)
            enc = dev.create_command_encoder()
            cp = dev.pass_(enc)
            dev.dispatch(cp, "mmd_d2_direct", ["z", "d2d"], U(N * N, N, d, s),
                         g, scope=b)
            cp.end()
            dev.submit(enc)
            return dev.read("d2d", (N, N), b)
        return dev.read("d2", (N, N), b)


__all__ = ["MMD"]
