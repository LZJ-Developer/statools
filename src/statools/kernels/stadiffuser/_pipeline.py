"""Fitted models, neighbor batches and sample streams for STADiffuser."""
import math

import numpy as np

# The authors' product configuration (vae.py:12-74, models.py:286-311):
# SpaAE gat_dim=[512, 32], block_out_dims=[32, 32], dropout 0.1 on the first
# in-GAT and last out-GAT; the UNet has sample_size 32.
LATENT = 32
AE_HIDDEN = 512
AE_FEED_FORWARD = 128
AE_DROPOUT = 0.1
# train_autoencoder / train_denoiser: AdamW lr 1e-4, weight_decay 1e-6,
# clip_grad_norm_(5). The L2 driver passes exactly these to both halves.
LR = 1e-4
WEIGHT_DECAY = 1e-6
GRAD_CLIP = 5.0
TARGET_SUM = 1e4

# DDPMScheduler(num_train_timesteps=1000); the sampler's positional table has
# 1000 rows, indexed by the quantised coordinate.
N_TRAIN_TIMESTEPS = 1000
POS_ENC_ROWS = 1000
# The tutorial's new_spatial_division: q = round((coord - min(axis)) / division).
DIVISION = 125.0
# The tutorial's rad_cutoff on Visium pixels; the L2 driver measured 150.
RADIUS = 150
# The authors' NeighborLoader fanout (scripts/main.py:218, 321; dataset.py:60):
# five in-neighbours at the first hop, three at the second.
NEIGHBORS = (5, 3)


def _sampling_plan(steps, sampler="ddpm"):
    """``(timesteps, previous_timesteps)``: the scheduler's own lists.

    ``set_timesteps`` starts at ``1000 - 1000//n`` and descends by
    ``1000//n``; a shortened run is a different trajectory, not a prefix of
    the 1000-step one.
    """
    from statools.kernels.stadiffuser import prev_timestep, set_timesteps

    if sampler == "ddim":
        ts = (np.rint(np.arange(steps, 0, -1) * (1000.0 / steps)).astype(int) - 1).tolist()
        return ts, ts[1:] + [-1]
    ts = set_timesteps(int(steps))
    return ts, [prev_timestep(t, int(steps)) for t in ts]


# ---------------------------------------------------------------- sampling
def _incoming_csr(src, dst, n):
    """``(indptr, rows)``: every node's in-neighbours, in edge order.

    The loader samples along ``edge_index[0] -> edge_index[1]``, so a batch
    node's candidates are the sources of its incoming edges. ``stable`` keeps
    one node's list in the input's own edge order, which is the order
    ``NeighborLoader`` draws from.
    """
    src = np.asarray(src, np.int64)
    dst = np.asarray(dst, np.int64)
    order = np.argsort(dst, kind="stable")
    indptr = np.zeros(int(n) + 1, np.int64)
    np.cumsum(np.bincount(dst, minlength=int(n)), out=indptr[1:])
    return indptr, src[order]


def _neighbor_subgraph(indptr, rows, seeds, rng, n, neighbors=NEIGHBORS):
    """One ``NeighborLoader`` batch: seeds, then each hop's new nodes.

    Follows ``NeighborSampler``'s two-hop construction: hop ``t`` visits the
    nodes sampled so far *in order*, takes up to ``neighbors[t]`` in-neighbours
    per node without replacement (all of them when the degree is smaller; a
    draw of the degree's size ordered by ``randperm`` otherwise), appends the
    unseen ones in first-encounter order, and records each taken edge in
    traversal order. ``torch_sparse`` deduplicates edges, so an edge sampled at
    both hops appears once.
    """
    nodes = [np.asarray(seeds, np.int64)]
    cur = nodes[0]
    edges, seen_edge = [], set()
    seen = np.zeros(int(n), bool)
    seen[cur] = True
    for k in neighbors:
        k = int(k)
        fresh = []
        for v in cur:
            lo, hi = int(indptr[v]), int(indptr[v + 1])
            deg = hi - lo
            if deg == 0:
                continue
            pick = (np.arange(lo, hi) if deg <= k
                    else lo + rng.permutation(deg)[:k])
            for j in pick:
                u = int(rows[j])
                if (u, int(v)) not in seen_edge:
                    seen_edge.add((u, int(v)))
                    edges.append((u, int(v)))
                if not seen[u]:
                    seen[u] = True
                    fresh.append(u)
        if fresh:
            nodes.append(np.asarray(fresh, np.int64))
            cur = np.concatenate([cur, nodes[-1]])
    allnodes = np.concatenate(nodes)
    loc = np.full(int(n), -1, np.int64)
    loc[allnodes] = np.arange(allnodes.size)
    if edges:
        es = np.asarray([e[0] for e in edges], np.uint32)
        ed = np.asarray([e[1] for e in edges], np.uint32)
        es, ed = loc[es].astype(np.uint32), loc[ed].astype(np.uint32)
    else:
        es = ed = np.zeros(0, np.uint32)
    return allnodes, es, ed


def _neighbor_batches(src, dst, n, batch_size, rng):
    """The loader's epoch: every node once as a seed, in a fresh order.

    ``shuffle=True`` is the loader's default, so the seed permutation is drawn
    here, before the batches are cut; the neighbour draws continue the same
    stream.
    """
    indptr, rows = _incoming_csr(src, dst, n)
    seeds = rng.permutation(int(n))
    size = int(batch_size)
    return [_neighbor_subgraph(indptr, rows, seeds[i:i + size], rng, n)
            for i in range(0, int(n), size)]


# ---------------------------------------------------------------- model
def _train_autoencoder(dev, matrix, src, dst, rng, n_epochs, batch_size=None):
    """``(autoencoder, latent, recon, losses, weights)``: one step per epoch.

    The initial weights supply shapes. Query models bind the fitted device
    buffers directly. No weight leaves the device between training and draws.

    ``batch_size=None`` is the L2 driver's protocol: one step over the whole
    slice per epoch. An int is the authors' protocol: every epoch walks the
    slice once as NeighborLoader batches and takes one step per sampled
    subgraph, with a cosine-annealed learning rate over the epochs
    (``CosineAnnealingLR(optimizer, T_max=n_epochs)`` in ``train_autoencoder``
    and ``train_denoiser``). The reported loss is then the epoch's mean batch
    loss, not a whole-slice loss.

    The batched path keeps the weights and both Adam moments on the device and
    hands the buffers to the next batch's model (``Autoencoder(shared=...)``):
    only the subgraph-sized buffers are rebuilt. Each step reads loss, norm
    and clipping statistics. That is ADR 0010's resident-parameter fix; the measured effect is
    in ``docs/acceptance.md``.
    """
    from statools.kernels.stadiffuser import Autoencoder, init_ae_weights

    n, G = matrix.shape
    w = init_ae_weights(rng, G, H=AE_HIDDEN, L=LATENT, F=AE_FEED_FORWARD)
    if batch_size is None:
        ae = Autoencoder(dev, n, w, src, dst, H=AE_HIDDEN, L=LATENT,
                         F=AE_FEED_FORWARD, drop=AE_DROPOUT, lr=LR,
                         wd=WEIGHT_DECAY, max_norm=GRAD_CLIP)
        losses = []
        # Full graph only. This path uses all-one masks throughout.
        ae.set_input(matrix)
        ae.set_masks(None)
        for _ in range(int(n_epochs)):
            losses.append(float(ae.train_resident()[0]))
        ae.forward_resident()
        latent, recon = ae.latent(), ae.recon()
        return (ae, np.asarray(latent, np.float32),
                np.asarray(recon, np.float32), losses, w)

    shared = None
    losses = []
    for epoch in range(int(n_epochs)):
        lr = LR * 0.5 * (1.0 + math.cos(math.pi * epoch / int(n_epochs)))
        epoch_losses = []
        for nodes, bs, bd in _neighbor_batches(src, dst, n, batch_size, rng):
            if bs.size == 0:
                # every spot in this batch is isolated in the radius graph:
                # no attention to run and no gradient to take. The spots are
                # already counted in graph['isolated_spots'].
                continue
            xb = np.ascontiguousarray(matrix[nodes], np.float32)
            ae = Autoencoder(dev, nodes.size, w, bs, bd, H=AE_HIDDEN,
                             L=LATENT, F=AE_FEED_FORWARD, drop=AE_DROPOUT,
                             lr=lr, wd=WEIGHT_DECAY, max_norm=GRAD_CLIP,
                             shared=shared)
            epoch_losses.append(float(ae.train_step(xb)[0]))
            # the weights and both Adam moments stay on the device and are
            # handed to the next batch's model; only the subgraph-sized
            # buffers are rebuilt. Only step statistics are read back.
            shared = ae.shared_buffers()
            ae.release(keep_buffers=shared)
        losses.append(float(np.mean(epoch_losses)))
    ae = Autoencoder(dev, n, w, src, dst, H=AE_HIDDEN, L=LATENT,
                     F=AE_FEED_FORWARD, drop=AE_DROPOUT, lr=LR,
                     wd=WEIGHT_DECAY, max_norm=GRAD_CLIP, shared=shared)
    latent, recon = ae.run(matrix)
    return (ae, np.asarray(latent, np.float32),
            np.asarray(recon, np.float32), losses, w)


def _train_denoiser(dev, latent, codes, rng, n_steps, batch_size=None,
                    src=None, dst=None, denoiser="unet"):
    """``(trainer, losses, predict_zero, weights)``: ``train_denoiser``'s loop.

    One timestep per spot and the noise are drawn here, not in the kernel:
    torch's global RNG is not reproducible across implementations, so the
    caller owns the draw. ``predict_zero`` is mean(noise^2) over those draws,
    the score a denoiser that predicts nothing would get. ``weights`` is the
    initial dict; the trained state is ``train.params_now()``.

    With ``batch_size`` each step is one NeighborLoader batch of latent rows
    and their positional codes, exactly the rows ``train_denoiser`` sees; the
    UNet reads no edges, so the edges only decide which spots share a step.
    The cosine schedule then runs over steps, the only axis this entry has.
    """
    from statools.kernels.stadiffuser import Train, init_weights
    if denoiser == "mlp256":
        from statools.kernels.stadiffuser._mlp import MLPTrain as Train
        from statools.kernels.stadiffuser._mlp import init_mlp as init_weights

    n = int(latent.shape[0])
    w = init_weights(rng)
    if batch_size is None:
        train = Train(dev, n, w, codes, lr=LR, wd=WEIGHT_DECAY,
                      max_norm=GRAD_CLIP)
        losses, zero = [], []
        for _ in range(int(n_steps)):
            noise = rng.randn(n * LATENT).astype(np.float32)
            ts = rng.randint(0, N_TRAIN_TIMESTEPS, n)
            losses.append(
                float(train.train_step(latent.reshape(-1), noise, ts)[0]))
            zero.append(float(np.mean(noise ** 2)))
        return train, losses, float(np.mean(zero)), w

    shared = None
    stream = iter(())
    losses, zero = [], []
    for step in range(int(n_steps)):
        try:
            nodes, _bs, _bd = next(stream)
        except StopIteration:
            stream = iter(_neighbor_batches(src, dst, n, batch_size, rng))
            nodes, _bs, _bd = next(stream)
        m = nodes.size
        lr = LR * 0.5 * (1.0 + math.cos(math.pi * step / int(n_steps)))
        tr = Train(dev, m, w, np.asarray(codes)[nodes], lr=lr,
                   wd=WEIGHT_DECAY, max_norm=GRAD_CLIP, shared=shared)
        noise = rng.randn(m * LATENT).astype(np.float32)
        ts = rng.randint(0, N_TRAIN_TIMESTEPS, m)
        losses.append(float(tr.train_step(
            np.asarray(latent)[nodes].reshape(-1), noise, ts)[0]))
        zero.append(float(np.mean(noise ** 2)))
        shared = tr.shared_buffers()
        tr.release(keep_buffers=shared)
    train = Train(dev, n, w, codes, lr=LR, wd=WEIGHT_DECAY,
                  max_norm=GRAD_CLIP, shared=shared)
    return train, losses, float(np.mean(zero)), w



def _sample(train, n, seed, steps, sampler="ddpm"):
    """Run the selected schedule from N(0, 1) at every spot and return the sampled latent.

    The noise stream is seeded with ``seed`` afresh rather than continuing the
    training stream: the sampled slice then does not change when the training
    budget changes. The L2 driver never sampled, so no driver rule exists for
    this draw; the kernel's sampler is what ``tests/check_stadiffuser.py``
    holds to the vendors' trajectory.
    """
    ts, prevs = _sampling_plan(steps, sampler)
    rng = np.random.RandomState(int(seed))
    train.set_x(rng.randn(n, LATENT).astype(np.float32))
    zs = (None if t == 0 else rng.randn(n * LATENT).astype(np.float32)
          for t in ts)
    train.run(ts, prevs, zs, record=False, sampler=sampler)
    return np.asarray(train.read("x", (n, LATENT)), np.float32)
