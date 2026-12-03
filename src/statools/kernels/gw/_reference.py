"""POT's solver, transcribed in float64/numpy: the oracle the check compares against."""

import numpy as np


# ----------------------------------------------------------------- reference
def reference(C1, C2, M, p, alpha=0.5, max_iter=10000, tol_rel=1e-9,
              tol_abs=1e-9, dt=np.float64):
    """POT's solver, transcribed: the test oracle.

    Written from the POT source rather than from the device code, and checked
    to reproduce ``ot.gromov.semirelaxed_fused_gromov_wasserstein`` bit for bit
    in float64 at 120x120, 90x120 and 400x400 (``iterations``, the whole
    ``loss`` sequence and the plan, exactly). ``dt`` is how the same reference
    is evaluated in float32 to measure the arithmetic floor the check's bars
    are set from.
    """
    C1, C2, M, p = (np.asarray(a, dt) for a in (C1, C2, M, p))
    n1, n2 = C1.shape[0], C2.shape[0]
    if not (np.allclose(C1, C1.T, atol=1e-10) and np.allclose(C2, C2.T, atol=1e-10)):
        raise ValueError("semirelaxed_fgw: C1 and C2 must be symmetric here; "
                         "POT's asymmetric branch is not ported")
    fC1, fC2 = C1 ** 2, C2 ** 2
    hC1, hC2 = C1, 2 * C2                     # _transform_matrix, square_loss
    fC2t = fC2.T
    c1v = fC1 @ p                             # constC = outer(c1v, ones_n2)
    ones_p = np.ones(n1, dt)
    Mp = (1 - alpha) * M                      # the M handed to semirelaxed_cg
    G = np.outer(p, np.full(n2, 1.0 / n2, dt))

    def df(G):
        qG = G.sum(0)
        const = np.outer(c1v, np.ones(n2, dt)) + np.outer(ones_p, qG @ fC2t)
        return 2 * (const - (hC1 @ G) @ hC2.T)

    def cost(G):
        qG = G.sum(0)
        const = np.outer(c1v, np.ones(n2, dt)) + np.outer(ones_p, qG @ fC2t)
        return np.sum(Mp * G) + alpha * np.sum((const - (hC1 @ G) @ hC2.T) * G)

    def lp(Mi):
        mn = Mi.min(1)[:, None]
        Gc = (Mi <= mn + 1e-15).astype(dt)     # POT's 1e-15 margin
        return Gc * (p / Gc.sum(1))[:, None]

    cost_G = cost(G)
    loss, rels, abss = [cost_G], [], []
    it = 0
    while True:
        it += 1
        old = cost_G
        Gc = lp(Mp + alpha * df(G))
        dG = Gc - G
        qG, qdG = G.sum(0), dG.sum(0)
        dot = (hC1 @ dG) @ hC2.T
        dqG = np.outer(ones_p, qG) @ fC2t
        dqdG = np.outer(ones_p, qdG) @ fC2t
        a = alpha * np.sum((dqdG - dot) * dG)
        b = (np.sum(Mp * dG) + alpha * (np.sum((dqdG - dot) * G)
                                        + np.sum((dqG - (hC1 @ G) @ hC2.T) * dG)))
        if a > 0:
            al = min(1.0, max(0.0, -b / (2 * a)))
        else:
            al = 1.0 if a + b < 0 else 0.0
        cost_G = cost_G + a * al ** 2 + b * al
        G = G + al * dG
        loss.append(cost_G)
        abs_d = abs(cost_G - old)
        rel_d = abs_d / abs(cost_G) if cost_G != 0.0 else float("nan")
        rels.append(rel_d)
        abss.append(abs_d)
        if it >= max_iter or rel_d < tol_rel or abs_d < tol_abs:
            break
    return G, {"iters": it, "loss": np.array(loss, np.float64),
               "rel": np.array(rels), "abs": np.array(abss)}
