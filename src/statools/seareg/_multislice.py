"""Host-side helpers for :mod:`statools.seareg` (moved verbatim).

One stage per module: input and graphs, the single-slice driver, the multislice
driver, and the readouts. The entry point and its contract live in the package
``__init__``.
"""
from __future__ import annotations

import time

import numpy as np

from statools import _graph
from statools._device import device_name
from statools.errors import ToolError
from statools.seareg._input import _normalise_edges
from statools.seareg._notes import (
    CLIP,
)
from statools.seareg._train import _Sampler

# ------------------------------------------------------- multislice training
#
# T6's balanced loop, transcribed from ``tools/run_l2_seareg.py`` and upstream
# ``multislice/balanced.py``: one sampler per slice, ``updates_per_epoch``
# balanced updates (every slice visited in a rotated order, each slice's BPR
# scaled by 1/num_slices), one shared Adam step over the accumulated gradient,
# and the adaptive depth gate refreshed every 50 epochs from the first-layer
# message. The public path stays torch-free: the gate is the numpy
# transcription in ``kernels/seareg_gate/`` and the device path is the same
# LightGCN kernel the single-slice path uses.


def _split_shards(total, n_slices):
    """One section's shard count: ``total`` divided as evenly as possible.

    Upstream's T6 config is not even (10/10/20/20); a caller that needs those
    numbers should pass a ``shards`` list later. Even division keeps the
    single ``shards`` parameter meaningful for any section count.
    """
    base, extra = divmod(int(total), int(n_slices))
    return {i: base + (1 if i < extra else 0)
            for i in range(int(n_slices))}


def _slice_codes(values, name):
    """``(codes, names)`` for a per-spot slice column; refuses one slice."""
    # A pandas Series/categorical, a list or an array: one conversion path.
    arr = np.asarray(values.astype(str) if hasattr(values, "astype")
                     else values).astype(str)
    uniques, first = np.unique(arr, return_index=True)
    order = np.argsort(first, kind="stable")
    names = [str(uniques[i]) for i in order]
    lookup = {n: i for i, n in enumerate(names)}
    codes = np.fromiter((lookup[v] for v in arr.tolist()), np.int64,
                        arr.size)
    if len(names) < 2:
        raise ToolError(
            "one_slice",
            f"obs[{name!r}] has a single level ({names[0] if names else 'empty'}); "
            "the multislice model needs at least two sections",
            fix="drop slice_key to run the single-section model, or fix the column",
        )
    return codes, names


def _multislice_spatial(coords, codes, n_slices, neighbors, radius):
    """Per-slice radius graphs, concatenated over the global spot axis.

    Upstream builds one radius graph per section (radius = ``neighbors`` x that
    section's smallest nearest-neighbour distance) and normalises the union, so
    a boundary between slices never gets an edge. Returns the normalised edge
    list, the raw (unscaled) per-spot degree, and a per-slice report.
    """
    srcs, dsts, report = [], [], []
    degree = np.zeros(coords.shape[0], np.float32)
    for code in range(n_slices):
        idx = np.flatnonzero(codes == code)
        if idx.size < 2:
            report.append({"slice": int(code), "spots": int(idx.size),
                           "edges": 0, "radius": None})
            continue
        c = coords[idx]
        smallest = _graph.nn_min_distance(c)
        if not np.isfinite(smallest) or smallest <= 0:
            raise ToolError(
                "empty_graph",
                f"slice {code}: the smallest nearest-neighbour distance is "
                f"{smallest!r}; no radius separates the spots",
                fix="check the coordinate unit; every spot may sit on one point",
            )
        used = float(radius) if radius is not None else float(neighbors) * smallest
        src, dst, total = _graph.radius_edges(c, used)
        if src is None or total == 0:
            raise ToolError(
                "empty_graph",
                f"slice {code}: radius {used:g} leaves no neighbour; the "
                f"slice's smallest spacing is {smallest:.3g}",
                fix="raise spatial_neighbors or pass radius explicitly",
                retry_with={"spatial_neighbors": max(1, int(neighbors) + 1)})
        srcs.append(idx[src])
        dsts.append(idx[dst])
        np.add.at(degree, idx[src], 1.0)
        report.append({"slice": int(code), "spots": int(idx.size),
                       "edges": int(total), "radius": float(used)})
    src = np.concatenate(srcs)
    dst = np.concatenate(dsts)
    return _normalise_edges(src, dst, coords.shape[0]), degree, report


class _CSR:
    """A minimal CSR matrix: ``tocoo`` and dense ``@``, no scipy.

    The adaptive gate walks a scipy CSR's edge list and multiplies it by dense
    arrays; both operations are a loop over rows here, which at 10k spots is
    cheaper than the import that would otherwise be required.
    """

    def __init__(self, indptr, indices, data, shape):
        self.indptr = np.asarray(indptr, np.int64)
        self.indices = np.asarray(indices, np.int64)
        self.data = np.asarray(data, np.float64)
        self.shape = tuple(int(v) for v in shape)

    def tocoo(self):
        class _Coo:
            pass

        coo = _Coo()
        counts = np.diff(self.indptr)
        coo.row = np.repeat(np.arange(self.shape[0]), counts)
        coo.col = self.indices
        coo.data = self.data
        coo.shape = self.shape
        return coo

    def __matmul__(self, other):
        other = np.asarray(other, np.float64)
        single = other.ndim == 1
        if single:
            other = other[:, None]
        vals = self.data[:, None] * other[self.indices]
        out = np.zeros((self.shape[0], other.shape[1]))
        # one C-level reduceat per column: the gate calls this once per
        # permutation, so a Python loop over rows would dominate its cost
        nonempty = self.indptr[1:] > self.indptr[:-1]
        starts = self.indptr[:-1][nonempty]
        if starts.size:
            out[nonempty] = np.add.reduceat(vals, starts, axis=0)
        return out[:, 0] if single else out


def _edges_to_csr(src, dst, att, n):
    """``(indptr, indices, data)`` of a symmetric edge list, row-major."""
    order = np.lexsort((dst, src))
    src, dst, att = src[order], dst[order], att[order]
    indptr = np.r_[0, np.cumsum(np.bincount(src, minlength=n))].astype(np.int64)
    return indptr.astype(np.int64), dst.astype(np.int64), att.astype(np.float64)


class _SliceCSR:
    """One section's rows of the spot x peak matrix, in global peak ids."""

    def __init__(self, indptr, indices, spots, n_peak):
        self.indptr = indptr
        self.indices = indices
        self.shape = (int(spots.size), int(n_peak))

    def nonzero(self):
        counts = np.diff(self.indptr)
        rows = np.repeat(np.arange(self.indptr.size - 1), counts)
        return rows, self.indices


def _slice_csr(x, codes, code, spots):
    """``_SliceCSR`` for one section, from the global COO edge list."""
    rows, cols = x["rows"], x["cols"]
    take = codes[rows] == code
    local = np.searchsorted(spots, rows[take]).astype(np.int64)
    peaks = cols[take].astype(np.int64)
    order = np.lexsort((peaks, local))
    local, peaks = local[order], peaks[order]
    indptr = np.r_[0, np.cumsum(np.bincount(local, minlength=spots.size))]
    return _SliceCSR(indptr.astype(np.int64), peaks, spots, x["n_peak"])


def _selected_shards(epoch, budget, n_shards, seed, code):
    """Upstream ``selected_shard_indices``: independent seeded full passes."""
    picked, pass_index = [], 0
    while len(picked) < budget:
        rng = np.random.default_rng([seed, 0x5A17, epoch, code, pass_index])
        order = rng.permutation(n_shards).tolist()
        picked.extend(order[:budget - len(picked)])
        pass_index += 1
    return picked


def _shard_adjacency(usr_local, pk, spots, n_spot, n_peak):
    """Upstream's ``normalized_adjacency`` of one shard, in global ids."""
    u = spots[usr_local].astype(np.int64)
    p = pk.astype(np.int64) + n_spot
    src = np.concatenate([u, p])
    dst = np.concatenate([p, u])
    deg = np.bincount(dst, minlength=n_spot + n_peak).astype(np.float64)
    inv = 1.0 / np.sqrt(np.maximum(deg, 1e-8))
    att = (inv[dst] * inv[src]).astype(np.float32)
    return src.astype(np.uint32), dst.astype(np.uint32), att


def _first_layer_message(model, full, n_spot, latent_dim):
    """``h = (full @ [E_s; E_p])[:n_spot]``, the gate's evidence."""
    model._spmm(full.att, full.csr, "sr_emb", "sr_x1", model.n)
    model.dev.sync()
    return model.dev.read("sr_x1", (n_spot, latent_dim)).astype(np.float64)


def _train_multislice(x, adj, coords, codes, slice_names, spatial_base,
                      spatial_scale, *, n_epochs, latent_dim, seed, lr, decay,
                      shards_by_slice, pn_r, updates_per_epoch,
                      gate_permutations, refresh_every=50, negative_refresh=5):
    """The balanced multislice loop; returns ``(z, peak_table, training)``."""
    from statools.kernels import seareg_gate as G
    from statools.kernels.core import Device
    from statools.kernels.seareg import LightGCN, _batch_bytes

    n_spot, n_peak = x["n_spot"], x["n_peak"]
    n_slices = len(slice_names)
    spots_by_slice = {code: np.flatnonzero(codes == code)
                      for code in range(n_slices)}
    # One CSR view per slice: the samplers and the resident-budget estimate
    # both read it, and rebuilding it rescans every COO row.
    views = {code: _slice_csr(x, codes, code, spots_by_slice[code])
             for code in range(n_slices)}
    samplers = {
        code: _Sampler(views[code], seed=seed + 100003 * (code + 1),
                       shards=shards_by_slice[code], pn_r=pn_r,
                       reshard_every=100, negative_refresh=negative_refresh)
        for code in range(n_slices)
    }

    groups = 0
    for code in range(n_slices):
        edges = int(np.diff(views[code].indptr).sum())
        groups = max(groups, edges // shards_by_slice[code] // pn_r)
    shard_count = int(sum(shards_by_slice.values()))
    need_mb = int(_batch_bytes(groups, groups * pn_r) * shard_count * 1.5
                  / 2 ** 20) + 256
    dev = Device(0)
    model = LightGCN(dev, n_spot, n_peak, dim=latent_dim, seed=seed, n_kmer=0,
                     batch_budget_mb=need_mb)

    src, dst, att = spatial_base
    model.set_spatial(src, dst,
                      (att * spatial_scale[src]).astype(np.float32),
                      att_unscaled=att)
    full = model.prepare_graph(*adj, tag="sr_gfull")

    indptr, indices, data = _edges_to_csr(src, dst, att, n_spot)
    spatial = _CSR(indptr, indices, data, (n_spot, n_spot))
    gate = G.AdaptiveDepthGate(x["spot_degree"], coords, codes,
                               n_permutations=gate_permutations, seed=seed)
    gate.initialize(spatial)
    h = _first_layer_message(model, full, n_spot, latent_dim)
    gate.refresh(h, spatial)
    coef = gate.coefficients()
    model.set_gate(coef["gate"], coef["coefficient"])
    summary = {k: v for k, v in gate.summary().items() if k != "by_slice"}
    gate_log = [dict(epoch=0, **summary)]

    graph_cache, coef_cache, history = {}, {}, []
    started = time.perf_counter()
    for epoch in range(int(n_epochs)):
        t0 = time.perf_counter()
        batches = {code: sampler.at_epoch(epoch) for code, sampler in samplers.items()}
        # All slices use the same schedule. The GPU batch and the ego
        # coefficients must expire together with the sampler's negative IDs.
        reshard, neg_epoch = samplers[0].generation
        if epoch == neg_epoch:
            coef_cache.clear()
        raw = {code: sampler._raws(reshard) for code, sampler in samplers.items()}
        for k in [k for k in graph_cache if k[0] != reshard]:
            model.release_graph(graph_cache.pop(k))
        picked = {code: _selected_shards(epoch, updates_per_epoch,
                                         shards_by_slice[code], seed, code)
                  for code in range(n_slices)}
        model._zero("sr_grad", model.n * latent_dim)
        for u_i in range(int(updates_per_epoch)):
            offset = (epoch + u_i) % n_slices
            order = list(range(offset, n_slices)) + list(range(offset))
            for position, code in enumerate(order):
                shard = picked[code][u_i]
                b = batches[code][shard]
                key = (reshard, neg_epoch, code, shard)
                gkey = (reshard, code, shard)
                if gkey not in graph_cache:
                    r = raw[code][shard]
                    graph_cache[gkey] = model.prepare_graph(
                        *_shard_adjacency(r[0], r[1], spots_by_slice[code],
                                          n_spot, n_peak),
                        tag=f"sr_g{code}_{shard}")
                model.use_graph(graph_cache[gkey])
                users = spots_by_slice[code][b["users"]].astype(np.uint32)
                pos = b["positive"].astype(np.uint32)
                neg = b["negative"].astype(np.uint32)
                T = int(users.size)
                if key not in coef_cache:
                    cu = np.bincount(users, minlength=n_spot).astype(np.float64) / T
                    cp = ((np.bincount(pos, minlength=n_peak)
                           + np.bincount(neg, minlength=n_peak)).astype(np.float64)
                          / T)
                    coef_cache[key] = (cu, cp)
                model.batch(key, users, pos, neg,
                            np.float32(1.0 / (n_slices * T)))
                model.propagate()
                model.bpr_forward(read=False)
                model.bpr_grads()
                model.backward(accumulate=position > 0)
            cu = sum(coef_cache[(reshard, neg_epoch, c, picked[c][u_i])][0]
                     for c in range(n_slices)) / n_slices
            cp = sum(coef_cache[(reshard, neg_epoch, c, picked[c][u_i])][1]
                     for c in range(n_slices)) / n_slices
            model.set_ego((decay * cu).astype(np.float32),
                          (decay * cp).astype(np.float32))
            model._ego()
            model.clip_grads(CLIP)
            model.adam(lr)
        dev.sync()
        epoch_bpr = model.read_loss() / updates_per_epoch
        refreshed = False
        if (epoch + 1) % refresh_every == 0:
            h = _first_layer_message(model, full, n_spot, latent_dim)
            gate.gate_epoch = epoch + 1
            gate.refresh_gate(h, spatial)
            gate.refresh(h, spatial)
            coef = gate.coefficients()
            model.set_gate(coef["gate"], coef["coefficient"])
            refreshed = True
            summary = {k: v for k, v in gate.summary().items() if k != "by_slice"}
            gate_log.append(dict(epoch=epoch + 1, **summary))
        history.append({"epoch": epoch + 1, "bpr": float(epoch_bpr),
                        "gate_refreshed": refreshed,
                        "seconds": round(time.perf_counter() - t0, 4)})
    wall = time.perf_counter() - started

    model.use_graph(full)
    model.propagate()
    dev.sync()
    z = dev.read("sr_uout", (n_spot, latent_dim)).astype(np.float32)
    peaks = model.peak_embedding().astype(np.float32)
    training = {
        "epochs": int(n_epochs),
        "updates_per_epoch": int(updates_per_epoch),
        "slices": {name: int(shards_by_slice[i])
                   for i, name in enumerate(slice_names)},
        "pn_r": int(pn_r),
        "batch": {"reshard_every": 100, "negative_refresh": negative_refresh},
        "gate": {"refreshed_every": int(refresh_every),
                 "permutations": int(gate_permutations),
                 "log": gate_log},
        "final_bpr": round(float(history[-1]["bpr"]), 6),
        "history": history,
        "wall_s": round(wall, 3),
        "latent_dim": int(latent_dim),
        "device": device_name(dev),
        "determinism": "seeded tables and per-slice samplers, GPU reductions may vary slightly",
    }
    return z, peaks, training


