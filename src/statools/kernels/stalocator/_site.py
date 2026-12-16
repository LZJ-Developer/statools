"""``SiteStep``: the localization half of Model.train (model.py:265-276)."""
import numpy as np

from statools.kernels.core import Device, U, fbits
from statools.kernels.stalocator._bnstack import BNStack
from statools.kernels.stalocator._notes import SITE_DEC, SITE_ENC
from statools.kernels.stalocator._slicedw import SlicedW
from statools.kernels.stalocator._write import _write


class SiteStep:
    """The localization half of ``Model.train`` (model.py:265-276).

    ::

        z_B      = E_B(x_B)                        # from the integration phase
        m_B      = E_s(z_B)                        # the predicted coordinate
        s_Brecon = D_s(m_B)
        loss_lat = L1(m_B, c_B)       + 0.1 * SWD(m_B, c_B)
        loss_rec = MSE(s_Brecon, z_B) + 0.1 * L1(s_Brecon, z_B)
        loss_S   = lambdalat * loss_lat + lambdarec * loss_rec
        optimizer_S.step()

    ``loss1 = nn.L1Loss()``, ``loss2 = nn.MSELoss()`` (train.py:13-14), both
    means, so every gradient carries ``1/(n*width)``. The two hardcoded ``0.1``
    factors scale their own halves, as in ``stage``: ``w_swd`` the Wasserstein
    term inside ``loss_lat``, ``w_l1`` the L1 term inside ``loss_rec``.

    ``lambdalat``/``lambdarec`` are this phase's weights (the tutorial's 10 and
    0.1). The integration phase never sees them; its reconstruction weight is
    ``lambdaAE``, and feeding one for the other is a 100x error that reads as a
    collapsed discriminator.
    """

    def __init__(self, dev: Device, n, L=20, n_coord=2, seed=0, lr=1e-3,
                 K=500, lambdalat=10.0, lambdarec=0.1, w_swd=0.1,
                 w_l1=0.1):
        # attach is defined by the package; a module-level import would cycle.
        from statools.kernels.stalocator import attach
        attach(dev)
        self.dev = dev
        self.n, self.L, self.C = int(n), int(L), int(n_coord)
        self.lr, self.K = lr, int(K)
        self.lambdalat, self.lambdarec = lambdalat, lambdarec
        self.w_swd, self.w_l1 = w_swd, w_l1
        n, L, C = self.n, self.L, self.C
        b = {}
        for nm, shp in (("z", (n, L)), ("c", (n, C)), ("m", (n, C)),
                        ("rec", (n, L)), ("dm", (n, C)), ("drec", (n, L)),
                        ("drec_mse", (n, L)), ("drec_l1", (n, L)),
                        ("dz", (n, L)), ("dzs", (n, C))):
            b[nm] = dev.buf(shp)
        for nm in ("pl_l1m", "pl_mse", "pl_l1r"):
            b[nm] = dev.buf(1)
        # S[2] is Adam's gradient-clip coefficient; the site phase clips
        # nothing, so it stays 1.0
        b["stat"] = dev.up(np.array([0.0, 0.0, 1.0, 0.0], np.float32))
        self.b = b
        self.ES = BNStack(dev, n, "ES", SITE_ENC, L, C, seed, b, "z", out="m")
        self.DS = BNStack(dev, n, "DS", SITE_DEC, C, L, seed + 1, b, "m",
                          out="rec")
        self.SW = SlicedW(dev, n, C, K=self.K)
        # the sliced term reads the very buffers E_s just wrote, and its
        # gradient is one more contribution to dL/dm -- bound, not copied
        self.SW.b["za"], self.SW.b["zb"] = b["m"], b["c"]
        b["sw_dm"] = self.SW.b["dza"]
        self.rng = np.random.RandomState(seed + 7)
        self.t = 0
        self.losses_ = {}

    def set_inputs(self, z, c):
        q = self.dev.queue
        q.write_buffer(self.b["z"], 0,
                       np.ascontiguousarray(z, np.float32).tobytes())
        q.write_buffer(self.b["c"], 0,
                       np.ascontiguousarray(c, np.float32).tobytes())

    def _wadd(self, cp, src, w, dst, length):
        self.dev.dispatch(cp, "wadd", [src, dst], U(length, fbits(w)),
                          (length + 63) // 64, scope=self.b)

    def step(self, proj=None, *, report=True):
        """Forward, both losses, both backwards, one Adam over E_s and D_s."""
        dev, b, n, L, C = self.dev, self.b, self.n, self.L, self.C
        if proj is None:
            w = self.rng.normal(size=(self.K, C))
            proj = w / np.sqrt((w ** 2).sum(axis=1, keepdims=True))
        self.proj = np.ascontiguousarray(proj, np.float32)

        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        self.ES.forward(cp)
        self.DS.forward(cp)
        cp.end()
        dev.submit(enc)

        self.SW.run(self.proj)

        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        # loss_lat's L1 half: dL1/dm = lambdalat * sign / (n*C)
        dev.dispatch(cp, "l1", ["m", "c", "dm", "pl_l1m"],
                     U(n * C, fbits(self.lambdalat / (n * C)), 64), 1,
                     scope=b)
        # loss_rec: MSE weighted by lambdarec, plus 0.1 * L1 under the same
        dev.dispatch(cp, "mse", ["rec", "z", "drec_mse", "pl_mse"],
                     U(n * L, fbits(2.0 * self.lambdarec / (n * L)), 64), 1,
                     scope=b)
        dev.dispatch(cp, "l1", ["rec", "z", "drec_l1", "pl_l1r"],
                     U(n * L, fbits(self.w_l1 * self.lambdarec / (n * L)),
                       64), 1, scope=b)
        # ``scale`` sweeps with a grid stride: with the group count in the
        # dispatch, the stride has to be groups*64, or every element is
        # revisited and an acc=1 pass adds it once per pass
        gd, sd = dev.grid(n * L)
        dev.dispatch(cp, "scale", ["drec_mse", "drec"],
                     U(n * L, fbits(1.0), fbits(0.0), sd), gd, scope=b)
        dev.dispatch(cp, "scale", ["drec_l1", "drec"],
                     U(n * L, fbits(1.0), fbits(1.0), sd), gd, scope=b)
        # the sliced-Wasserstein term inside loss_lat (weight lambdalat*0.1)
        self._wadd(cp, "sw_dm", self.lambdalat * self.w_swd, "dm", n * C)
        # D_s's input gradient is not needed -- loss_lat already states dL/dm
        # in closed form -- so it lands in a scratch buffer
        self.DS.backward(cp, "drec", "dzs")
        self.ES.backward(cp, "dm", "dz")
        cp.end()
        dev.submit(enc)

        self.t += 1
        c1, c2 = 1 - 0.9 ** self.t, 1 - 0.999 ** self.t
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        for stack in (self.ES, self.DS):
            for tag in stack.order:
                for nm, shp in stack.arch[tag].items():
                    ln = int(np.prod(shp))
                    dev.dispatch(cp, "adam",
                                 [f"{tag}_{nm}", f"{tag}_m_{nm}",
                                  f"{tag}_v_{nm}", f"{tag}_g_{nm}", "stat"],
                                 U(ln, fbits(self.lr), 0, fbits(c1), fbits(c2)),
                                 (ln + 63) // 64, scope=b)
        cp.end()
        dev.submit(enc)

        if not report:
            return None

        def q(nm):
            return float(self.read(nm, (1,))[0])

        # the kernels leave *sums* in their partials; nn.L1Loss/nn.MSELoss are
        # means, so every readout divides by its element count
        self.losses_ = {"L1_lat": q("pl_l1m") / (n * C),
                        "SWD": self.SW.value(),
                        "MSE": q("pl_mse") / (n * L),
                        "L1_rec": q("pl_l1r") / (n * L)}
        lat = self.losses_["L1_lat"] + self.w_swd * self.losses_["SWD"]
        rec = self.losses_["MSE"] + self.w_l1 * self.losses_["L1_rec"]
        self.losses_["lat"], self.losses_["rec"] = lat, rec
        self.losses_["S"] = self.lambdalat * lat + self.lambdarec * rec
        return dict(self.losses_)

    def read(self, name, shape):
        return self.dev.read(name, shape, self.b)

    def localize(self, z_all):
        """``E_s`` over every reference cell in *one* batch.

        The batch-norm statistics are the batch's (see ``BNStack``), so this
        cannot be chunked the way ``JointStep.encode`` can.
        """
        n_all = len(z_all)
        dev = self.dev
        # The inference stack is built into the same scope, and its
        # constructor registers fresh buffers under the same names -- so the
        # trained weights have to be read out first and written back after.
        # Copying "from the training stack" afterwards would copy the new
        # stack's own random init onto itself.
        snap = self.ES.params()
        self.b["zin"] = dev.buf((n_all, self.L))
        self.b["mbig"] = dev.buf((n_all, self.C))
        big = BNStack(dev, n_all, "ES", SITE_ENC, self.L, self.C, 0, self.b,
                      "zin", out="mbig", train=False)
        for tag in big.order:
            for nm in big.arch[tag]:
                _write(dev, self.b[f"{tag}_{nm}"], snap[f"{tag}_{nm}"])
        dev.queue.write_buffer(self.b["zin"], 0,
                               np.ascontiguousarray(z_all, np.float32).tobytes())
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        big.forward(cp)
        cp.end()
        dev.submit(enc)
        return np.asarray(dev.read(big.out, (n_all, self.C), self.b))
