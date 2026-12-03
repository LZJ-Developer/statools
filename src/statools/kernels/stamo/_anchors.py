"""Stage-2 anchor pairing and the tutorial-shaped step, both device-light."""

import numpy as np

from statools.kernels.core import Device
from statools.kernels.gw import SemirelaxedFGW


def anchor_pairs(spatial_src, spatial_dst, embed_src, embed_dst, alpha=0.5,
                 dev=None, max_iter=10000):
    """STAMO's stage-2 anchor pairing, with ``gw.SemirelaxedFGW`` as the solver.

    ``utils.FGWOT_mapping`` (1186-1248) builds the problem from the coordinates
    and the pretrain embeddings::

        D1 = ||x_i - x_j|| ;  D2 = ||y_i - y_j|| ;  M = ||u_i - v_j||
        D1 *= M.max() / max(D1[D1 > 0]) ;  the same for D2
        p = q = uniform ;  alpha = 0.5 ;  square_loss

    then pairs each source spot with ``argmax(plan, axis=1)`` and drops every
    pair whose target repeats (``pd.Series(max).duplicated()`` keeps the
    first).  Returns ``(src_index, dst_index, plan)``.
    """
    a = np.asarray(spatial_src, np.float64)
    b = np.asarray(spatial_dst, np.float64)
    u = np.asarray(embed_src, np.float64)
    v = np.asarray(embed_dst, np.float64)

    def dist(x, y):
        return np.sqrt(np.maximum(
            (x * x).sum(1)[:, None] + (y * y).sum(1)[None, :] - 2.0 * x @ y.T,
            0.0))

    d1, d2, m = dist(a, a), dist(b, b), dist(u, v)
    d1 = d1 / d1[d1 > 0].max() * m.max()
    d2 = d2 / d2[d2 > 0].max() * m.max()
    p = np.full(a.shape[0], 1.0 / a.shape[0])
    dev = Device() if dev is None else dev
    solver = SemirelaxedFGW(dev, a.shape[0], b.shape[0], max_iter=max_iter)
    solver.set_inputs(d1, d2, m, p, alpha=alpha)
    solver.solve()
    plan = solver.plan()
    best = np.argmax(plan, axis=1)
    seen, src, dst = {}, [], []
    for i, j in enumerate(best):
        if int(j) not in seen:
            seen[int(j)] = i
            src.append(i)
            dst.append(int(j))
    return np.asarray(src, np.int64), np.asarray(dst, np.int64), plan


def tutorial_step(dev=None, seed=0):
    """The step at ``Tutorial1_RNA_H3K27ac``'s shape, for timing.

    Two modalities of 5000 features, ``rep`` 50 (``X_feat`` and ``X_lsi``),
    latent 50, hidden 256, discriminator hidden 256, batch 128, and -- the two
    numbers that are host-side and therefore stated here -- 512 one-hop
    neighbours appended to the minibatch and a guidance-edge minibatch of 6000.
    ``fit`` draws the latter as ``ceil(graph.size / GRAPH_BATCHES)`` from a
    guidance graph of roughly 10 edges per vertex; the arrays are synthetic
    because the tutorial's data and guidance graph are the caller's input.
    """
    from statools.kernels.stamo._step import Step

    rng = np.random.RandomState(seed)
    K, batch, m, F, R, L, H, hd = 2, 128, 128 + 512, 5000, 50, 50, 256, 256
    x = [rng.poisson(0.8, (batch, F)).astype(np.float32) for _ in range(K)]
    rep = [rng.randn(m, R).astype(np.float32) for _ in range(K)]
    adj = []
    for _ in range(K):
        a = np.zeros((m, m), np.float32)
        np.fill_diagonal(a, 1.0)
        for i in range(m):
            j = rng.randint(0, m, 6)
            a[i, j] = 1.0
            a[j, i] = 1.0
        adj.append(a)
    V, E = 20000, 6000
    src = rng.randint(0, V, E)
    dst = rng.randint(0, V, E)
    keep = src != dst
    src, dst = src[keep], dst[keep]
    deg = np.maximum(np.bincount(dst, minlength=V)[dst], 1)
    norm = (1.0 / np.sqrt(deg)).astype(np.float32)
    sign = rng.choice([-1.0, 1.0], src.size).astype(np.float32)
    y = (rng.rand(src.size) < 0.5).astype(np.float32)
    idx = [rng.permutation(V)[:F].astype(np.uint32) for _ in range(K)]
    pmsk = np.ones((batch, K), np.float32)
    return Step(x, rep, adj, pmsk, (src, dst, norm, sign, y), idx,
                H=H, L=L, hd=hd, seed=seed, dev=dev)
