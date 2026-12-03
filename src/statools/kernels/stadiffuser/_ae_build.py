"""The autoencoder's small GEMM, group-norm and activation passes."""

from statools.kernels.core import U


class _AEBuild:
    """The small passes every autoencoder layer composes."""

    # -- small passes ----------------------------------------------------
    def _lin(self, cp, x, pre, out, m, cin, cout):
        dev = self.dev
        dev.gemm(cp, x, f"t:{pre}.weight", out, m, cout, cin, A=(cin, 1),
                 B=(cout, 1), scope=self.b)
        tot = m * cout
        g, s = dev.grid(tot)
        dev.dispatch(cp, "bias", [f"w:{pre}.bias", out], U(tot, cout, s), g,
                     scope=self.b)

    def _linb(self, cp, x, dy, pre, dx, m, cin, cout, acc=0):
        """dW, db, and (optionally) dX += for ``y = x W^T + b``."""
        dev = self.dev
        dev.gemm(cp, dy, x, f"g:{pre}.weight", cout, cin, m, A=(1, cout),
                 B=(cin, 1), scope=self.b)
        dev.dispatch(cp, "colsum", [dy, f"g:{pre}.bias"], U(m, cout), cout,
                     scope=self.b)
        if dx is not None:
            dev.gemm(cp, dy, f"w:{pre}.weight", dx, m, cin, cout,
                     A=(cout, 1), B=(cin, 1), acc=acc, scope=self.b)

    def _gn(self, cp, x, pre, out, c):
        """LayerNorm as GroupNorm(1, C): one group over the whole row."""
        self.dev.dispatch(cp, "sd_gn1d", [x, f"w:{pre}.weight",
                                          f"w:{pre}.bias", out],
                          U(self.n, 1, c), self.n, scope=self.b)

    def _gnb(self, cp, x, dy, pre, out, c):
        dev = self.dev
        dev.dispatch(cp, "sd_gnbdx", [x, dy, f"w:{pre}.weight", "lnstat", out],
                     U(self.n, 1, c), self.n, scope=self.b)
        dev.dispatch(cp, "sd_gnbp", [x, dy, "lnstat", "lnp1", "lnp2"],
                     U(self.n, 1, c), (self.n * c + 63) // 64, scope=self.b)
        dev.dispatch(cp, "colsum", ["lnp1", f"g:{pre}.weight"],
                     U(self.n, c), c, scope=self.b)
        dev.dispatch(cp, "colsum", ["lnp2", f"g:{pre}.bias"],
                     U(self.n, c), c, scope=self.b)

    def _act(self, cp, x, out, tot, code=0):
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "act", [x, out], U(tot, code, s), g,
                          scope=self.b)

    def _actb(self, cp, pre, gbuf, tot, code=0):
        """G *= act'(pre) in place; ``pre`` doubles as the forward output."""
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "actg", [pre, pre, gbuf], U(tot, code, s), g,
                          scope=self.b)

    def _flat(self, cp, dst, src, tot):
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "vadd", [dst, src], U(tot, 0, s), g,
                          scope=self.b)
