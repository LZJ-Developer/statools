"""The tutorial cases as the port consumes them: compiled graph, sampler, schedule.

One module for the three things both SEAREG drivers need, because they must not
diverge between the kernel and the torch baseline:

* ``load`` -- read the ``.npz`` that ``seareg_graphs.py`` built (counts, block
  adjacency, spot graph, scale factors, per-spot coordinates);
* ``Sampler`` -- a transcription of ``seareg/sampling.py``: SeedSequence spawn
  keys, the per-user shuffle, the shard split, the reshard / negative-refresh
  schedule and the collision-rejecting negative draw. Two runs that use this
  sampler see the same batches the upstream package would draw on this seed;
* the multislice schedule -- ``selected_shards`` (upstream's
  ``selected_shard_indices``) and ``shard_adjacency`` (the per-shard block
  adjacency in the *global* node space).

``CASES`` records each tutorial's own configuration and the bpr its notebook
prints in the last row of the epoch table. That number is the L2 target: it is
read from the authors' output, never from a run of this package.

The compiled graphs are machine-local and large, so they live outside the
checkout: ``STATOOLS_SEAREG_GRAPHS``, else ``<data root>/seareg_graphs``.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import _data
import numpy as np
import scipy.sparse as sp

# shards / pn_r / negative_refresh / epochs come from tutorials/configs/*.json;
# final_bpr is the last row of the tutorial notebook's epoch table.
CASES = {
    "ME13_joint_2187": {"shards": 10, "pn_r": 10, "negative_refresh": 5, "epochs": 300,
                            "final_bpr": 0.444549},
    "ME13_ATAC_2275": {"shards": 20, "pn_r": 10, "negative_refresh": 5, "epochs": 300,
                           "final_bpr": 0.447473},
    "P22_ATAC": {"shards": 50, "pn_r": 10, "negative_refresh": 10, "epochs": 500,
                     "final_bpr": 0.090659},
    "P22_H3K27ac": {"shards": 30, "pn_r": 10, "negative_refresh": 10, "epochs": 500,
                        "final_bpr": 0.113100},
    "Tonsil": {"shards": 10, "pn_r": 10, "negative_refresh": 5, "epochs": 500,
                   "final_bpr": 0.266574},
    # T6: four slices, one sampler per slice, the adaptive depth gate
    # (Embryo_multislice_adaptive_depth_gate.json), final bpr from the shipped
    # training history's epoch-500 row.
    "Embryo_multislice": {
        "slice_shards": {"E11_0-S1": 10, "E13_5-S1": 10, "E15_5-S1": 20, "E18_5-S1": 20},
        "pn_r": 5, "negative_refresh": 5, "epochs": 500, "refreshes": 10, "permutations": 1000,
        "updates_per_epoch": 20, "spatial_weight": 0.3, "final_bpr": 0.153454},
}


def graph_dir() -> Path:
    """Where the compiled case graphs live (built by ``seareg_graphs.py``)."""
    value = os.environ.get("STATOOLS_SEAREG_GRAPHS")
    if value:
        return Path(value).expanduser().resolve()
    return _data.root() / "seareg_graphs"


def load(case: str) -> dict:
    """One case's compiled graph, as ``scipy`` matrices and id arrays."""
    z = np.load(graph_dir() / f"{case}.npz", allow_pickle=True)
    n_spot, n_peak = int(z["n_spot"]), int(z["n_peak"])
    x = sp.csr_matrix((np.ones(z["x_indices"].size, np.float32),
                       z["x_indices"], z["x_indptr"]),
                      shape=(n_spot, n_peak))
    g = {
        "n_spot": n_spot, "n_peak": n_peak, "x": x,
        "adj": sp.csr_matrix((z["adj_data"], z["adj_indices"], z["adj_indptr"]),
                          shape=(n_spot + n_peak,) * 2),
        "spatial": sp.csr_matrix((z["sp_data"], z["sp_indices"], z["sp_indptr"]),
                              shape=(n_spot, n_spot)),
        "sp_raw": z["sp_raw"].astype(np.float64) if "sp_raw" in z.files else None,
        "spot_degree": z["spot_degree"].astype(np.float64),
        "rs": float(z["rs"]), "rd": float(z["rd"]),
        "labels": np.array([str(v) for v in z["labels"]]),
        "spots": np.array([str(v) for v in z["spots"]]),
        "coords": (np.asarray(z["coords"], np.float64) if "coords" in z.files else None),
    }
    if "dna_indptr" in z.files:
        n_motif = int(z["dna_indptr"].size - 1 - n_peak)
        g.update(dna=sp.csr_matrix((z["dna_data"], z["dna_indices"], z["dna_indptr"]),
                                   shape=(n_peak + n_motif,) * 2),
                 n_motif=n_motif,
                 motif_ids=np.array([str(v) for v in z["motif_ids"]]))
        rc = z["dna_rowcol"]
        g["motif_deg"] = np.bincount(rc[1], minlength=n_motif).astype(np.float32)
    else:
        g.update(dna=None, n_motif=0)
    return g


def bipartite(edges, n_spot, n_peak):
    """Symmetric ``D^-1/2 (A + A^T) D^-1/2`` of one shard's block edges."""
    e = np.asarray(edges, np.int64).copy()
    e[1] += n_spot
    both = np.concatenate([e, e[::-1]], axis=1)
    a = sp.coo_matrix((np.ones(both.shape[1], np.float32), (both[0], both[1])),
                      shape=(n_spot + n_peak,) * 2).tocsr()
    a.sum_duplicates()
    deg = np.maximum(np.asarray(a.sum(axis=1)).ravel(), 1e-8)
    inv = (1.0 / np.sqrt(deg)).astype(np.float32)
    return sp.diags(inv) @ a @ sp.diags(inv)


class Sampler:
    """Upstream's epoch sampler: same streams, same shards, same negatives."""

    def __init__(self, x, *, seed, shards, pn_r, tr=1.0, reshard_every=100,
                 negative_refresh=5, dense_mask_mb=512.0):
        self.n_spot, self.n_peak = x.shape
        self.seed, self.shards, self.pn_r = int(seed), int(shards), int(pn_r)
        self.tr = tr
        self.reshard_every, self.negative_refresh = reshard_every, negative_refresh
        rows, cols = x.nonzero()
        if self.n_spot * self.n_peak <= dense_mask_mb * 1024 ** 2:
            self.mask = np.zeros(x.shape, bool)
            self.mask[rows, cols] = True
            self.keys = None
        else:
            self.mask = None
            self.keys = np.sort(rows.astype(np.int64) * self.n_peak + cols)
        seeds = np.random.SeedSequence(self.seed).spawn(self.n_spot)
        indptr, indices = x.indptr, x.indices
        self.fixed, self.initial = [], []
        for u in range(self.n_spot):
            rng = np.random.default_rng(seeds[u])
            pos = indices[indptr[u]:indptr[u + 1]].astype(np.int64, copy=True)
            rng.shuffle(pos)
            n = len(pos) if self.tr >= 1 - 1e-12 else int(len(pos) * self.tr)
            self.fixed.append(pos[:n])
            self.initial.append(np.array_split(rng.permutation(n), self.shards)
                                if n else [np.empty(0, np.int64)] * self.shards)
        counts = np.fromiter((len(p) for p in self.fixed), np.int64, self.n_spot)
        self.train_edges = np.stack(
            [np.repeat(np.arange(self.n_spot, dtype=np.int64), counts),
             np.concatenate(self.fixed)])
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
        return (i < len(self.keys)) & (self.keys[np.minimum(i, len(self.keys) - 1)] == q)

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

    def at_epoch(self, epoch):
        c = self
        reshard = (epoch // c.reshard_every) * c.reshard_every if c.reshard_every else 0
        neg_epoch = max(reshard, (epoch // c.negative_refresh) * c.negative_refresh
                        if c.negative_refresh else 0)
        if (reshard, neg_epoch) == self._key:
            return self._batches
        raws = self._raws(reshard)
        seeds = np.random.SeedSequence([c.seed, 0x9E3779B9, neg_epoch]).spawn(c.shards)
        tasks = [(shard, raw, seeds[shard]) for shard, raw in enumerate(raws)
                 if raw is not None]
        # upstream draws shard negatives in a thread pool; the draw is numpy
        # work that releases the GIL often enough for that to pay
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
                self._adj[shard] = bipartite(raw, c.n_spot, c.n_peak)
            batches.append({"users": users, "positive": positive, "negative": neg,
                                "adjacency": self._adj[shard]})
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
                raise RuntimeError("negative draw failed to find a free peak")
        return neg


def selected_shards(epoch, budget, n_shards, seed, code):
    """``selected_shard_indices``: independent seeded full passes per slice."""
    picked, pass_index = [], 0
    while len(picked) < budget:
        rng = np.random.default_rng([seed, 0x5A17, epoch, code, pass_index])
        order = rng.permutation(n_shards).tolist()
        picked.extend(order[:budget - len(picked)])
        pass_index += 1
    return picked


def shard_adjacency(usr_local, pk, spots, ns, npx):
    """Upstream's ``normalized_adjacency`` of one shard, over the global axis."""
    u = spots[usr_local].astype(np.int64)
    p = pk.astype(np.int64) + ns
    src = np.concatenate([u, p])
    dst = np.concatenate([p, u])
    deg = np.bincount(dst, minlength=ns + npx).astype(np.float64)
    inv = 1.0 / np.sqrt(np.maximum(deg, 1e-8))
    att = (inv[dst] * inv[src]).astype(np.float32)
    return src.astype(np.uint32), dst.astype(np.uint32), att
