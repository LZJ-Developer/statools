"""Host-side helpers for :mod:`statools.seareg` (moved verbatim).

One stage per module: input and graphs, the single-slice driver, the multislice
driver, and the readouts. The entry point and its contract live in the package
``__init__``.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from statools import seareg_regulatory as _regulatory
from statools._device import device_name
from statools.errors import ToolError
from statools.seareg._input import _block_adjacency
from statools.seareg._notes import (
    CLIP,
    DNA_ALPHA,
    DNA_DECAY,
    KMER_CAP,
)
from statools.seareg._readout import _CSRView


# ---------------------------------------------------------------- training
class _Sampler:
    """Upstream's epoch sampler: same streams, shards, and negative draws.

    Transcribed from ``seareg/sampling.py`` through the driver's copy in
    ``tools/seareg_case.py``: a per-user seeded shuffle, a shard split of each
    user's positives, a reshard every ``reshard_every`` epochs, a negative
    refresh every ``negative_refresh``, and a collision-rejecting negative
    draw against the observed positives.
    """

    def __init__(self, x, *, seed, shards, pn_r, reshard_every=100,
                 negative_refresh=10, mask_limit=64 * 1024 ** 2):
        self.n_spot, self.n_peak = x.shape
        self.seed, self.shards, self.pn_r = int(seed), int(shards), int(pn_r)
        self.reshard_every, self.negative_refresh = reshard_every, negative_refresh
        rows, cols = x.nonzero()
        # Small, sufficiently dense matrices can test millions of sampled
        # edges by direct lookup. Bound memory relative to the sorted keys too.
        self.mask = self.keys = None
        if self.n_spot * self.n_peak <= min(mask_limit, 32 * len(rows)):
            self.mask = np.zeros(x.shape, dtype=bool)
            self.mask[rows, cols] = True
        else:
            self.keys = np.sort(rows.astype(np.int64) * self.n_peak + cols)
        seeds = np.random.SeedSequence(self.seed).spawn(self.n_spot)
        indptr, indices = x.indptr, x.indices
        self.fixed, self.initial = [], []
        for u in range(self.n_spot):
            rng = np.random.default_rng(seeds[u])
            pos = indices[indptr[u]:indptr[u + 1]].astype(np.int64, copy=True)
            rng.shuffle(pos)
            self.fixed.append(pos)
            self.initial.append(np.array_split(rng.permutation(len(pos)),
                                               self.shards)
                                if len(pos) else [np.empty(0, np.int64)] * self.shards)
        self._key = None
        self._batches = None
        self._raw_key = None
        self._raw_cache = None
        self._adj_key = None
        self._adj = {}

    def _observed(self, users, peaks):
        if self.mask is not None:
            return self.mask[users, peaks]
        q = users * self.n_peak + peaks
        i = np.searchsorted(self.keys, q)
        return (i < len(self.keys)) & (
            self.keys[np.minimum(i, len(self.keys) - 1)] == q)

    def _raws(self, reshard):
        if self._raw_key == reshard:
            return self._raw_cache
        c = self
        seeds = (np.random.SeedSequence([c.seed, 0xABCDEF01, reshard]).spawn(c.n_spot)
                 if reshard else None)
        chunks = [np.array_split(np.random.default_rng(seeds[u]).permutation(len(ps)),
                                 c.shards)
                  if reshard else c.initial[u] for u, ps in enumerate(c.fixed)]
        raws, ids = [], np.arange(c.n_spot, dtype=np.int64)
        for s in range(c.shards):
            idx = [chunk[s] for chunk in chunks]
            cnt = np.fromiter((len(i) for i in idx), np.int64, c.n_spot)
            raws.append(np.stack([np.repeat(ids, cnt),
                                  np.concatenate([p[i] for p, i in zip(c.fixed, idx)])])
                        if cnt.sum() else None)
        self._raw_key, self._raw_cache = reshard, raws
        return raws

    @property
    def generation(self):
        """The reshard and negative draw that produced the active batches."""
        return self._key

    def at_epoch(self, epoch):
        c = self
        reshard = (epoch // c.reshard_every) * c.reshard_every if c.reshard_every else 0
        neg_epoch = max(reshard, (epoch // c.negative_refresh) * c.negative_refresh
                        if c.negative_refresh else 0)
        if (reshard, neg_epoch) == self._key:
            # A copy: a caller that popped or sorted the list it was handed
            # would otherwise be editing the cache, and every later epoch
            # would draw from the damaged one. The batch dicts themselves are
            # shared and read-only by contract.
            return list(self._batches)
        raws = self._raws(reshard)
        seeds = np.random.SeedSequence([c.seed, 0x9E3779B9, neg_epoch]).spawn(c.shards)
        tasks = [(shard, raw, seeds[shard]) for shard, raw in enumerate(raws)
                 if raw is not None]
        if len(tasks) > 1:
            with ThreadPoolExecutor(max_workers=min(8, len(tasks))) as ex:
                drawn = list(ex.map(lambda t: self._negatives(
                    np.repeat(t[1][0], c.pn_r), np.random.default_rng(t[2])), tasks))
        else:
            drawn = [self._negatives(np.repeat(t[1][0], c.pn_r),
                                     np.random.default_rng(t[2])) for t in tasks]
        batches = []
        for (shard, raw, _), neg in zip(tasks, drawn):
            users = np.repeat(raw[0], c.pn_r)
            positive = np.repeat(raw[1], c.pn_r)
            if self._adj_key != reshard:
                self._adj_key, self._adj = reshard, {}
            if shard not in self._adj:
                src, dst, att = _block_adjacency(
                    raw[0], raw[1], c.n_spot, c.n_peak)
                self._adj[shard] = (src, dst, att)
            batches.append({"users": users, "positive": positive,
                            "negative": neg, "adjacency": self._adj[shard],
                            "groups": users.size // c.pn_r})
        self._key, self._batches = (reshard, neg_epoch), batches
        return batches

    def _negatives(self, users, rng):
        neg = rng.integers(0, self.n_peak, size=len(users), dtype=np.int64)
        hit = self._observed(users, neg)
        attempt = 0
        while hit.any():
            i = np.flatnonzero(hit)
            draw = rng.integers(0, self.n_peak, size=len(i), dtype=np.int64)
            neg[i] = draw
            hit[i] = self._observed(users[i], draw)
            attempt += 1
            if attempt > 1000:
                raise ToolError(
                    "no_open_peaks",
                    "the negative draw could not find a free peak after 1000 "
                    "attempts; the matrix is too dense for sampled BPR",
                    fix="raise the peak filter ceiling or shard the input",
                )
        return neg


def _domain_contrast(z, table, labels):
    """Per-domain cosine contrast of a propagated table, upstream's scoring.

    The spot embedding and the table are L2-normalised by row; for each domain
    the in-domain and out-of-domain centroids of the spot embedding are
    computed, the table's rows are projected onto each, and ``delta = mean_in -
    mean_out``. It is the number the authors' downstream regulatory analysis
    ranks features by (``seareg/analysis.py: compute_domain_feature_scores``),
    not a binding measurement. The arithmetic is
    :func:`statools.seareg_regulatory.region_contrast`; only the key names
    differ, because upstream's table calls them domains.
    """
    got = _regulatory.region_contrast(table, z, labels)
    return {
        "domain": np.array([int(r) for r in got["region"]], np.int64),
        "mean_in": got["mean_in"].astype(np.float32),
        "mean_out": got["mean_out"].astype(np.float32),
        "delta": got["delta"].astype(np.float32),
    }


def _train(x, adj, spatial, dna, motif_deg, rs, rd, *, n_epochs, latent_dim, seed,
           lr, decay, shards, pn_r, order=None, negative_refresh=10):
    """The single-slice loop from ``tools/run_l2_seareg.py``, for any section.

    Returns ``(spot_embedding, motif_embedding_or_None, peak_embedding,
    training)``: the propagated spot table, the motif table when the run had
    one, the propagated peak table, and the training statistics.
    """
    from statools.kernels.core import Device
    from statools.kernels.seareg import LightGCN, _batch_bytes

    n_spot, n_peak = x["n_spot"], x["n_peak"]
    n_motif = 0 if dna is None else int(motif_deg.size)

    # A CSR view of the binary matrix, which is all the sampler reads. The
    # caller already sorted the edges for the record's digest; reuse that.
    if order is None:
        order = np.lexsort((x["cols"], x["rows"]))
    rows, cols = x["rows"][order], x["cols"][order]
    counts = np.bincount(rows, minlength=n_spot)
    indptr = np.r_[0, np.cumsum(counts)].astype(np.int64)
    csr = _CSRView(indptr, cols.astype(np.int64), n_spot, n_peak)

    groups = int(x["rows"].size) // shards + 1
    need_mb = int(_batch_bytes(groups, groups * pn_r) * shards * 1.3 / 2 ** 20) + 64
    dev = Device(0)
    model = LightGCN(dev, n_spot, n_peak, dim=latent_dim, seed=seed, n_kmer=n_motif,
                     batch_budget_mb=need_mb)
    if dna is not None:
        model.set_dna(dna[0], dna[1], dna[2], rd)
        w = np.maximum(motif_deg, 1.0) ** DNA_ALPHA
        w = w / (w.mean() + 1e-12)
        model.set_kmer_reg((DNA_DECAY * w / n_motif).astype(np.float32))
    model.set_spatial(spatial[0], spatial[1], spatial[2] * np.float32(rs))
    sampler = _Sampler(csr, seed=seed, shards=shards, pn_r=pn_r,
                       negative_refresh=negative_refresh)
    full = model.prepare_graph(*adj, tag="sr_gfull")

    graphs, ego_cache, history = {}, {}, []
    model.set_ego_decay(decay)
    for epoch in range(n_epochs):
        t0 = time.perf_counter()
        batches = sampler.at_epoch(epoch)
        # Neither negatives nor shard graphs are reused after their window.
        reshard, neg_epoch = sampler.generation
        if epoch == neg_epoch:
            ego_cache.clear()
        if epoch == reshard:
            for graph in graphs.values():
                model.release_graph(graph)
            graphs.clear()
        for shard, b in enumerate(batches):
            key = (reshard, shard)
            if key not in graphs:
                graphs[key] = model.prepare_graph(*b["adjacency"],
                                                  tag=f"sr_g{shard}")
            model.use_graph(graphs[key])
            ekey = (key, neg_epoch)
            if ekey not in ego_cache:
                users = b["users"].astype(np.uint32)
                pos = b["positive"].astype(np.uint32)
                neg = b["negative"].astype(np.uint32)
                T = users.size
                ego_cache[ekey] = (users.reshape(T // pn_r, pn_r)[:, 0].copy(),
                                   pos.reshape(T // pn_r, pn_r)[:, 0].copy(),
                                   neg, T)
            gu, gp, neg, T = ego_cache[ekey]
            model.batch(ekey, gu, gp, neg, 1.0 / T)
            model.step(lr=lr, weight_decay=0.0, ego=True, clip=CLIP,
                       kmer_cap=KMER_CAP)
            # Bound outstanding uploads on large shard graphs.
            dev.sync()
        bpr = model.read_loss() / len(batches)
        history.append({"epoch": epoch + 1, "steps": len(batches),
                        "bpr": float(bpr),
                        "seconds": round(time.perf_counter() - t0, 4)})

    model.use_graph(full)
    model.propagate()
    z = dev.read("sr_uout", (n_spot, latent_dim)).astype(np.float32)
    peaks = model.peak_embedding().astype(np.float32)
    # kout = k1 + k2 (upstream's propagated motif table) and the motif table
    # itself; both are export-only outputs, None when the run has no motifs
    motif_embedding = (None if not n_motif else {
        "propagated": model.motif_embedding().astype(np.float32),
        "ego": dev.read("sr_kmer", (n_motif, latent_dim)).astype(np.float32),
    })

    steady = history[1:] or history
    steps = sum(r["steps"] for r in steady)
    wall = sum(r["seconds"] for r in steady)
    training = {
        "epochs": int(n_epochs),
        "steps": int(steps),
        "shards": int(shards),
        "pn_r": int(pn_r),
        "batch": {"reshard_every": 100, "negative_refresh": sampler.negative_refresh},
        "final_bpr": round(float(history[-1]["bpr"]), 6),
        "ms_step_steady": round(1000 * wall / steps, 3) if steps else None,
        "wall_s": round(sum(r["seconds"] for r in history), 3),
        "latent_dim": int(latent_dim),
        "device": device_name(dev),
        "determinism": "seeded tables and sampler, GPU reductions may vary slightly",
    }
    return z, motif_embedding, peaks, training



