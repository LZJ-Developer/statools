"""``OTPlan``: trans_plan_b's ten linear-domain normalisations."""
import numpy as np

from statools.kernels.core import Device, U, fbits


# ---------------------------------------------------------------- OT plan
class OTPlan:
    """``trans_plan_b``: the entropic plan after a fixed 10 linear-domain
    alternating normalisations (not a converged solve)."""

    def __init__(self, dev: Device, n, m, L, reg=0.1, itermax=10,
                 centered=True):
        # attach is defined by the package; a module-level import would cycle.
        from statools.kernels.stalocator import attach
        attach(dev)
        self.dev = dev
        self.n, self.m, self.L = int(n), int(m), int(L)
        self.reg, self.itermax, self.centered = reg, int(itermax), centered
        n, m, L = self.n, self.m, self.L
        self.b = {"za": dev.buf((n, L)), "zb": dev.buf((m, L)),
                  "cost": dev.buf((n, m)), "P": dev.buf((n, m)),
                  "ps": dev.up(np.full((n,), 1.0 / n, np.float32)),
                  "pt": dev.up(np.full((m,), 1.0 / m, np.float32)),
                  "rm": dev.buf((m,)), "rn": dev.buf((n,)),
                  "plan": dev.buf((n, m))}

    def set_inputs(self, za, zb):
        q = self.dev.queue
        q.write_buffer(self.b["za"], 0,
                       np.ascontiguousarray(za, np.float32).tobytes())
        q.write_buffer(self.b["zb"], 0,
                       np.ascontiguousarray(zb, np.float32).tobytes())

    def run(self):
        dev, b, n, m, L = self.dev, self.b, self.n, self.m, self.L
        g, s = dev.grid(n * m)
        gn, sn = dev.grid(n)
        gm, sm = dev.grid(m)
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        dev.dispatch(cp, "stal_corr", ["za", "zb", "cost"],
                     U(n * m, m, L, 1 if self.centered else 0, s), g, scope=b)
        dev.dispatch(cp, "stal_exp", ["cost", "P"],
                     U(n * m, fbits(self.reg), s), g, scope=b)
        for _ in range(self.itermax):
            # p_t = u_t / (P^T p_s), then p_s = u_s / (P p_t): exactly
            # train.py:67-69, p_t first
            dev.gemm(cp, "P", "ps", "rm", m, 1, n, A=(1, m), B=(1, 1),
                     scope=b)
            dev.dispatch(cp, "stal_recip", ["rm", "pt"],
                         U(m, fbits(1.0 / m), sm), gm, scope=b)
            dev.gemm(cp, "P", "pt", "rn", n, 1, m, A=(m, 1), B=(1, 1),
                     scope=b)
            dev.dispatch(cp, "stal_recip", ["rn", "ps"],
                         U(n, fbits(1.0 / n), sn), gn, scope=b)
        dev.dispatch(cp, "stal_plan", ["P", "ps", "pt", "plan"],
                     U(n * m, m, s), g, scope=b)
        cp.end()
        dev.submit(enc)

    def read(self, name, shape):
        return self.dev.read(name, shape, self.b)

    def cost(self):
        return self.read("cost", (self.n, self.m))

    def P(self):
        return self.read("P", (self.n, self.m))

    def ps(self):
        return self.read("ps", (self.n,))

    def pt(self):
        return self.read("pt", (self.m,))

    def plan(self):
        return self.read("plan", (self.n, self.m))
