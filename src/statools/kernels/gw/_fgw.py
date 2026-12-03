"""``SemirelaxedFGW``: the resident solver, POT's CG loop on ``kernels.core``."""

import numpy as np

from statools.kernels.core import Device, U, fbits


# -------------------------------------------------------------------- device
class SemirelaxedFGW:
    """``semirelaxed_fused_gromov_wasserstein(M, C1, C2, p, alpha)``, resident.

    ``set_inputs`` uploads the four arrays and the constants derived from them
    once (constC's column, fC2t, (1-alpha)M); ``solve`` runs the CG loop and
    returns the plan; ``plan``/``loss_history`` read the results back.
    """

    def __init__(self, dev: Device, n1, n2, max_iter=10000, tol_rel=1e-9,
                 tol_abs=1e-9):
        # attach lives in the package __init__ (where the former module's
        # surface is kept); imported here rather than at module level because
        # __init__ imports this module first.
        from statools.kernels.gw import attach

        attach(dev)
        self.dev = dev
        self.n1, self.n2 = int(n1), int(n2)
        self.max_iter = int(max_iter)
        self.tol_rel, self.tol_abs = float(tol_rel), float(tol_abs)
        for name, n in (("n1", self.n1), ("n2", self.n2)):
            if n > 65535:
                raise ValueError(f"semirelaxed_fgw: {name}={n} exceeds the "
                                 f"65535 workgroups a per-row dispatch may use")
        pairs = self.n1 * self.n2
        ng, stride = dev.grid(pairs)
        self.pairs, self.ngroups, self.stride = pairs, ng, stride
        n1, n2 = self.n1, self.n2
        self.b = {
            "gw_c1": dev.buf((n1, n1)), "gw_c2t": dev.buf((n2, n2)),
            "gw_fc2t": dev.buf((n2, n2)), "gw_mp": dev.buf((n1, n2)),
            "gw_c1v": dev.buf(n1), "gw_p": dev.buf(n1),
            "gw_g": dev.buf((n1, n2)), "gw_dg": dev.buf((n1, n2)),
            "gw_gc": dev.buf((n1, n2)), "gw_tmp": dev.buf((n1, n2)),
            "gw_pg": dev.buf((n1, n2)), "gw_pd": dev.buf((n1, n2)),
            "gw_mn": dev.buf(n1), "gw_ct": dev.buf(n1),
            "gw_qg": dev.buf(n2), "gw_qd": dev.buf(n2),
            "gw_r": dev.buf(n2), "gw_rd": dev.buf(n2),
            "gw_part": dev.buf(4 * ng),
            "gw_cost": dev.buf(1), "gw_al": dev.buf(1),
            "gw_crit": dev.buf(3 * self.max_iter + 3),
        }
        dev.register(self.b)

    # ---- inputs -------------------------------------------------------
    def set_inputs(self, C1, C2, M, p, alpha=0.5):
        """Upload and derive; resets the state to POT's G0 = p q^T."""
        C1 = np.asarray(C1, np.float64)
        C2 = np.asarray(C2, np.float64)
        M = np.asarray(M, np.float64)
        p = np.asarray(p, np.float64)
        n1, n2 = self.n1, self.n2
        if C1.shape != (n1, n1) or C2.shape != (n2, n2) or M.shape != (n1, n2):
            raise ValueError(f"semirelaxed_fgw: shapes {C1.shape} {C2.shape} "
                             f"{M.shape} against n1={n1} n2={n2}")
        if p.shape != (n1,):
            raise ValueError(f"semirelaxed_fgw: p has shape {p.shape}, "
                             f"expected ({n1},)")
        if not (np.allclose(C1, C1.T, atol=1e-10)
                and np.allclose(C2, C2.T, atol=1e-10)):
            raise ValueError("semirelaxed_fgw: C1 and C2 must be symmetric; "
                             "POT's asymmetric branch is not ported")
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"semirelaxed_fgw: alpha={alpha} outside (0, 1)")
        self.alpha = float(alpha)
        f32 = np.float32
        c1_32, c2_32, p_32 = C1.astype(f32), C2.astype(f32), p.astype(f32)
        c2t = c2_32.T
        # one-time constants, summed in float64 over the float32 inputs and
        # rounded once: constC's column and the gwloss constant c1v.p
        c1v = (c1_32.astype(np.float64) ** 2) @ p_32.astype(np.float64)
        self.c1v_p = float(c1v @ p_32.astype(np.float64))
        mp = ((1.0 - self.alpha) * M.astype(np.float64)).astype(f32)
        q = np.full(n2, np.float32(1.0 / n2), f32)
        g0 = (p_32.astype(np.float64)[:, None]
              * q.astype(np.float64)[None, :]).astype(f32)
        queue = self.dev.queue
        for name, arr in (("gw_c1", c1_32), ("gw_c2t", c2t),
                          ("gw_fc2t", c2t ** 2), ("gw_mp", mp),
                          ("gw_c1v", c1v.astype(f32)), ("gw_p", p_32),
                          ("gw_g", g0)):
            queue.write_buffer(self.b[name], 0,
                               np.ascontiguousarray(arr, f32).tobytes())
        self._start()

    def _start(self):
        """P = (C1 @ G) @ C2.T, r = qG @ fC2t, and cost(G0) -- one encoder."""
        dev, b, n1, n2 = self.dev, self.b, self.n1, self.n2
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        dev.dispatch(cp, "colsum", ["gw_g", "gw_qg"], U(n1, n2), n2, scope=b)
        self._matvec(cp, "gw_qg", "gw_r")
        dev.gemm(cp, "gw_c1", "gw_g", "gw_tmp", n1, n2, n1, A=(n1, 1),
                 B=(n2, 1), scope=b)
        dev.gemm(cp, "gw_tmp", "gw_c2t", "gw_pg", n1, n2, n2, A=(n2, 1),
                 B=(n2, 1), scope=b)
        # cost(G0): dG := G0 and dP := P0 so the one stats sweep evaluates
        # sum((r - 2P) G), sum(Mp G), and the same twice more
        for dst, src in (("gw_dg", "gw_g"), ("gw_pd", "gw_pg")):
            dev.dispatch(cp, "scale", [src, dst],
                         U(self.pairs, fbits(1.0), fbits(0.0), self.stride),
                         self.ngroups, scope=b)
        dev.dispatch(cp, "gw_stats",
                     ["gw_g", "gw_dg", "gw_pg", "gw_pd", "gw_mp", "gw_r",
                      "gw_r", "gw_part"],
                     U(self.pairs, n2, self.stride, self.ngroups),
                     self.ngroups, scope=b)
        dev.dispatch(cp, "gw_combine", ["gw_part", "gw_cost", "gw_al", "gw_crit"],
                     U(self.ngroups, 0, fbits(self.c1v_p), fbits(self.alpha), 1),
                     1, scope=b)
        cp.end()
        dev.submit(enc)

    def _matvec(self, cp, qname, rname):
        dev, b = self.dev, self.b
        dev.dispatch(cp, "gw_matvec", [qname, "gw_fc2t", rname],
                     U(self.n2, self.n2, self.n2), self.n2, scope=b)

    # ---- the CG iteration --------------------------------------------
    def iterate(self, it):
        """One CG iteration, in one encoder: df -> Gc/dG -> products ->
        line search -> step. ``it`` is 1-based and selects the criterion slot."""
        dev, b, n1, n2 = self.dev, self.b, self.n1, self.n2
        pairs, ng, stride = self.pairs, self.ngroups, self.stride
        slot = 3 * (it - 1)
        if slot + 3 > 3 * self.max_iter + 3:
            raise ValueError(f"semirelaxed_fgw: iteration {it} exceeds "
                             f"max_iter={self.max_iter}")
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        # df's marginal product: r = (sum_i G[i,:]) @ fC2t
        dev.dispatch(cp, "colsum", ["gw_g", "gw_qg"], U(n1, n2), n2, scope=b)
        self._matvec(cp, "gw_qg", "gw_r")
        # lp_solver: Mi = (1-alpha)M + alpha*df
        dev.dispatch(cp, "gw_rowmin",
                     ["gw_mp", "gw_c1v", "gw_r", "gw_pg", "gw_mn", "gw_ct"],
                     U(n1, n2, fbits(self.alpha)), n1, scope=b)
        dev.dispatch(cp, "gw_mask",
                     ["gw_mp", "gw_c1v", "gw_r", "gw_pg", "gw_mn", "gw_ct",
                      "gw_p", "gw_g", "gw_gc", "gw_dg"],
                     U(pairs, n2, stride, fbits(self.alpha)), ng, scope=b)
        # dP = (C1 @ dG) @ C2.T -- the two n^3 products of the line search
        dev.gemm(cp, "gw_c1", "gw_dg", "gw_tmp", n1, n2, n1, A=(n1, 1),
                 B=(n2, 1), scope=b)
        dev.gemm(cp, "gw_tmp", "gw_c2t", "gw_pd", n1, n2, n2, A=(n2, 1),
                 B=(n2, 1), scope=b)
        # and the same marginal product, one for dG
        dev.dispatch(cp, "colsum", ["gw_dg", "gw_qd"], U(n1, n2), n2, scope=b)
        self._matvec(cp, "gw_qd", "gw_rd")
        dev.dispatch(cp, "gw_stats",
                     ["gw_g", "gw_dg", "gw_pg", "gw_pd", "gw_mp", "gw_r",
                      "gw_rd", "gw_part"],
                     U(pairs, n2, stride, ng), ng, scope=b)
        dev.dispatch(cp, "gw_combine", ["gw_part", "gw_cost", "gw_al", "gw_crit"],
                     U(ng, slot, fbits(self.c1v_p), fbits(self.alpha), 0),
                     1, scope=b)
        dev.dispatch(cp, "gw_update", ["gw_g", "gw_dg", "gw_pg", "gw_pd", "gw_al"],
                     U(pairs, 0, stride), ng, scope=b)
        cp.end()
        dev.submit(enc)

    # ---- the loop -----------------------------------------------------
    def solve(self, max_iter=None, k=4, verbose=False):
        """Run the CG loop with POT's stop criterion, read back every ``k``.

        Returns ``(iters, done)``: ``iters`` is the iteration that met the
        criterion (or ``max_iter``), ``done`` whether it met it. ``k`` trades
        one pipeline flush per readback against up to k-1 iterations run past
        the one that met it; those are no-ops when the criterion was met on a
        zero step, which is how these runs stop (see the module docstring).
        """
        dev, b = self.dev, self.b
        cap = self.max_iter if max_iter is None else int(max_iter)
        if cap > self.max_iter:
            raise ValueError(f"semirelaxed_fgw: max_iter={cap} above the "
                             f"allocated {self.max_iter}")
        it = 0
        while it < cap:
            chunk = min(k, cap - it)
            first = it + 1
            for j in range(chunk):
                self.iterate(first + j)
            dev.sync("gw_crit")
            c = dev.read("gw_crit", (3 * self.max_iter + 3,), b)
            for j in range(chunk):
                slot = 3 * (first + j - 1)
                rel, abs_d = float(c[slot + 1]), float(c[slot + 2])
                if rel < self.tol_rel or abs_d < self.tol_abs:
                    it = first + j
                    if verbose:
                        print(f"    stop at iteration {it}: rel {rel:.2e} "
                              f"abs {abs_d:.2e} cost {float(c[slot]):.10e}")
                    return it, True
            it += chunk
            if verbose:
                print(f"    it {it}: cost {float(c[3 * (it - 1)]):.10e} "
                      f"rel {float(c[3 * (it - 1) + 1]):.2e}")
        return it, False

    # ---- readouts -----------------------------------------------------
    def plan(self):
        return self.dev.read("gw_g", (self.n1, self.n2), self.b)

    def cost(self):
        return float(self.dev.read("gw_cost", (1,), self.b)[0])

    def loss_history(self, iters):
        c = self.dev.read("gw_crit", (3 * self.max_iter + 3,), self.b)
        return np.asarray(c[:3 * iters]).reshape(iters, 3)
