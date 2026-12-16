"""L2 for SEAREG: each tutorial's own data, sampling schedule and seed.

Two loops, because the tutorials have two shapes.

Single slice (T1-T5) -- ``seareg/model.py`` and ``train.py``: the sampler hands
one shard per optimizer step, the objective is the grouped sampled-BPR loss plus
``decay`` times the weighted ego L2, the gradient is clipped at 0.5 and Adam
takes one step. The epoch's number is the mean loss over its shards.

Multislice (T6, four embryo sections, adaptive depth gate) --
``seareg/multislice/balanced.py:train_epoch``: 20 balanced updates per epoch,
each over all four slices in a rotated order, each slice's BPR scaled by
``1/num_slices``, one shared Adam step over the accumulated gradient after one
global clip, and the ego L2 written on the coefficient vector *averaged* over
the four slices. The gate is initialized before the first update and refreshed
after every 50 epochs from the first-layer message on the full graph.

The target printed at the end is the bpr in the last row of the tutorial
notebook's epoch table (T6: the shipped ``training_history.tsv``), recorded in
``seareg_case.CASES``. It is the authors' output, never a run of this package;
a run here must therefore be read as "same data, same schedule, same seed",
not as a fitted-to-agreement number.

    python tools/run_l2_seareg.py ME13_joint_2187 --epochs 300 --gpu 0
    python tools/run_l2_seareg.py Embryo_multislice --epochs 500 --gpu 0 \\
        --export /tmp/embryo.npz

The graphs come from ``seareg_graphs.py``. Two things are deliberately not
bit-comparable with the authors' run: the embeddings initialize from numpy's
RNG rather than torch's, and the per-shard adjacency is assembled in the global
node space (the same matrix, written with different row numbers).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import seareg_case as C

from statools.kernels import seareg_gate as G
from statools.kernels.core import Device
from statools.kernels.seareg import LightGCN, _batch_bytes


def _coo(m):
    c = m.tocoo()
    return c.col.astype(np.uint32), c.row.astype(np.uint32), c.data.astype(np.float32)


def run_single(case, epochs, *, gpu=0, shards=None, pn_r=None, seed=1234, dim=64,
               lr=1e-3, decay=1e-3, dna_decay=1e-5, dna_alpha=0.5, clip=0.5,
               cap=2.0, reshard_every=100, negative_refresh=None, out=None,
               export=None, init=None, save_init=None, log=print):
    cfg = C.CASES[case]
    shards = cfg["shards"] if shards is None else shards
    pn_r = cfg["pn_r"] if pn_r is None else pn_r
    negative_refresh = (cfg["negative_refresh"] if negative_refresh is None
                        else negative_refresh)
    g = C.load(case)
    ns, npx, nk = g["n_spot"], g["n_peak"], g["n_motif"]
    dev = Device(gpu)
    # every shard of a window stays resident: the alternative is re-uploading
    # its index arrays at 2.5 GB/s on each of the epochs that reuse them
    groups = int(g["x"].nnz) // shards + 1
    need_mb = int(_batch_bytes(groups, groups * pn_r) * shards * 1.3 / 2 ** 20) + 64
    model = LightGCN(dev, ns, npx, dim=dim, seed=seed, n_kmer=nk,
                     batch_budget_mb=need_mb)
    if init is not None:
        z = np.load(init)
        model.emb = z["emb"].astype(np.float32)
        if "kmer" in z.files:
            model.kmer = z["kmer"].astype(np.float32)
        dev.register({"sr_emb": dev.up(model.emb)})
        if "kmer" in z.files:
            dev.register({"sr_kmer": dev.up(model.kmer)})
    if save_init is not None:
        np.savez_compressed(save_init, emb=model.emb,
                            **({"kmer": model.kmer} if nk else {}))
    if g["dna"] is not None:
        src, dst, att = _coo(g["dna"])
        model.set_dna(src, dst, att, g["rd"])
        deg = g["motif_deg"].astype(np.float64)
        w = np.maximum(deg, 1.0) ** dna_alpha
        w = w / (w.mean() + 1e-12)
        model.set_kmer_reg((dna_decay * w / nk).astype(np.float32))
    src, dst, att = _coo(g["spatial"])
    model.set_spatial(src, dst, att * np.float32(g["rs"]))
    sam = C.Sampler(g["x"], seed=seed, shards=shards, pn_r=pn_r,
                    reshard_every=reshard_every,
                    negative_refresh=negative_refresh)
    full = model.prepare_graph(*_coo(g["adj"]), tag="sr_gfull")

    graphs, ego_cache, history = {}, {}, []
    # upstream's objective is bpr + decay*reg, so the ego weights carry the
    # decay factor; dropping it made the regulariser a thousand times too
    # strong and the loss sat at ln2. The kernel counts the edges itself.
    model.set_ego_decay(decay)
    for epoch in range(epochs):
        t0 = time.perf_counter()
        batches = sam.at_epoch(epoch)
        sample_s = time.perf_counter() - t0
        prep_s = bpr_s = 0.0
        reshard = (epoch // reshard_every) * reshard_every if reshard_every else 0
        neg_epoch = max(reshard, (epoch // negative_refresh) * negative_refresh
                        if negative_refresh else 0)
        if epoch == neg_epoch:
            ego_cache.clear()
        if epoch == reshard:
            for graph in graphs.values():
                model.release_graph(graph)
            graphs.clear()
        for shard, b in enumerate(batches):
            tp = time.perf_counter()
            key = (reshard, shard)
            if key not in graphs:
                graphs[key] = model.prepare_graph(*_coo(b["adjacency"]),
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
            tb = time.perf_counter()
            model.batch(ekey, gu, gp, neg, 1.0 / T)
            prep_s += time.perf_counter() - tp
            bpr_s += time.perf_counter() - tb
            model.step(lr=lr, weight_decay=0.0, ego=True, clip=clip, kmer_cap=cap)
            dev.sync()
        bpr = model.read_loss() / len(batches)
        row = {"epoch": epoch + 1, "steps": len(batches), "bpr": float(bpr),
                   "seconds": time.perf_counter() - t0, "sample_seconds": sample_s,
                   "prep_seconds": prep_s, "set_bpr_seconds": bpr_s}
        history.append(row)
        if epoch % 10 == 0 or epoch == epochs - 1:
            log(f"EPOCH {row['epoch']}/{epochs} bpr={bpr:.6f} "
                f"seconds={row['seconds']:.3f}")
    # epoch 1 pays the shader compilation and first touch; report steady state
    steady = history[1:] or history
    steps = sum(r["steps"] for r in steady)
    wall = sum(r["seconds"] for r in steady)
    prep = sum(r["prep_seconds"] for r in steady)
    result = {"case": case, "epochs": epochs, "shards": shards, "history": history,
                  "wall": wall, "prep_wall": prep,
                  "ms_step": 1000 * (wall - prep) / steps,
                  "ms_step_incl_prep": 1000 * wall / steps}
    if out:
        Path(out).write_text(json.dumps(result, indent=1))
    if export:
        model.use_graph(full)
        model.propagate()
        dev.sync()
        extra = {}
        if nk:
            # kout = k1 + k2 (upstream's propagated motif table) and the motif
            # table itself, the two arrays the regulatory readout consumes
            extra = {"motif": model.motif_embedding(),
                     "motif_ego": dev.read("sr_kmer", (nk, dim))}
        np.savez_compressed(export, spot=dev.read("sr_uout", (ns, dim)),
                            peak=dev.read("sr_pout", (npx, dim)),
                            spots=g["spots"], labels=g["labels"], **extra)
    return result


def first_layer_message(model, full, ns, dim):
    """``h = (full @ [E_s; E_p])[:n_spot]``, the gate's evidence."""
    model._spmm(full.att, full.csr, "sr_emb", "sr_x1", model.n)
    model.dev.sync()
    return model.dev.read("sr_x1", (ns, dim)).astype(np.float64)


def run_multislice(case, epochs, *, gpu=0, seed=1234, dim=64, lr=1e-3, decay=1e-3,
                   clip=0.5, reshard_every=100, refresh_every=50, out=None,
                   export=None, log=print):
    cfg = C.CASES[case]
    g = C.load(case)
    ns, npx, pn_r = g["n_spot"], g["n_peak"], cfg["pn_r"]
    n = ns + npx
    if g["coords"] is None or g["sp_raw"] is None:
        raise SystemExit(f"{case}: the graph lacks coordinates or the raw spatial "
                         f"degree; rebuild it with tools/seareg_graphs.py "
                         f"(the gate reads both)")
    labels = g["labels"]
    slices, codes = np.unique(labels, return_inverse=True)
    slices = [str(s) for s in slices]
    if slices != list(cfg["slice_shards"]):
        raise SystemExit(f"{case}: slices {slices} do not match the tutorial's "
                         f"{list(cfg['slice_shards'])}")
    dev = Device(gpu)
    log(f"device gpu{gpu}")

    # per-slice samplers: upstream builds one on that slice's rows, seeded by
    # seed + 100003 * (code + 1), and draws negatives over all shared peaks
    samplers, spots_by_slice = {}, {}
    for code, name in enumerate(slices):
        spots = np.flatnonzero(codes == code)
        spots_by_slice[code] = spots
        samplers[code] = C.Sampler(g["x"][spots],
                                   seed=seed + 100003 * (code + 1),
                                   shards=cfg["slice_shards"][name], pn_r=pn_r,
                                   reshard_every=reshard_every,
                                   negative_refresh=cfg["negative_refresh"])

    # the per-slice radius scale, exactly as MultiSliceSampler computes it:
    # mean sqrt(spatial degree / spot-peak degree) over the slice's spots
    peak_degree = g["spot_degree"].astype(np.float64)
    r_by_slice = {code: float(np.sqrt(g["sp_raw"][spots_by_slice[code]]
                                      / np.maximum(peak_degree[spots_by_slice[code]],
                                                   1e-8)
                                      ).mean())
                  for code in range(len(slices))}
    scale = np.array([r_by_slice[int(c)] * cfg["spatial_weight"] for c in codes],
                     np.float32)
    log("r_by_slice " + json.dumps({slices[k]: v for k, v in r_by_slice.items()}))

    # the largest shard sets the resident budget: one window of shards is kept
    groups = 0
    for code, name in enumerate(slices):
        rows = spots_by_slice[code]
        edges = int(np.diff(g["x"].indptr)[rows].sum())
        groups = max(groups, edges // cfg["slice_shards"][name] // pn_r)
    shard_count = sum(cfg["slice_shards"].values())
    need_mb = int(_batch_bytes(groups, groups * pn_r) * shard_count * 1.5 / 2 ** 20) + 256
    model = LightGCN(dev, ns, npx, dim=dim, seed=seed, n_kmer=0,
                     batch_budget_mb=need_mb)

    # the spatial term: each row carries its own slice's radius scale
    coo = g["spatial"].tocoo()
    model.set_spatial(coo.col.astype(np.uint32), coo.row.astype(np.uint32),
                      (coo.data * scale[coo.row]).astype(np.float32),
                      att_unscaled=coo.data.astype(np.float32))
    full = model.prepare_graph(*_coo(g["adj"]), tag="sr_gfull")

    # ------------------------------------------------------------- the gate
    gate = G.AdaptiveDepthGate(peak_degree, g["coords"], codes,
                               n_permutations=cfg["permutations"], seed=seed)
    gate.initialize(g["spatial"])
    h = first_layer_message(model, full, ns, dim)
    gate.refresh(h, g["spatial"])
    coef = gate.coefficients()
    model.set_gate(coef["gate"], coef["coefficient"])
    summary = {k: v for k, v in gate.summary().items() if k != "by_slice"}
    log(f"gate initialized: {json.dumps(summary)}")
    gate_log = [dict(epoch=0, **summary)]

    graph_cache, coef_cache = {}, {}
    history = []
    started = time.perf_counter()
    for epoch in range(epochs):
        t0 = time.perf_counter()
        reshard = (epoch // reshard_every) * reshard_every
        neg_epoch = max(reshard, (epoch // cfg["negative_refresh"])
                        * cfg["negative_refresh"])
        coef_cache = {k: v for k, v in coef_cache.items() if k[1] == neg_epoch}
        batches, raw = {}, {}
        for code in range(len(slices)):
            batches[code] = samplers[code].at_epoch(epoch)
            raw[code] = samplers[code]._raws(reshard)
        # a reshard replaces every shard graph; drop the previous window's
        dropped = [k for k in graph_cache if k[0] != reshard]
        for k in dropped:
            model.release_graph(graph_cache.pop(k))
        picked = {code: C.selected_shards(epoch, cfg["updates_per_epoch"],
                                          cfg["slice_shards"][slices[code]],
                                          seed, code)
                  for code in range(len(slices))}
        model._zero("sr_grad", n * dim)
        for u_i in range(cfg["updates_per_epoch"]):
            offset = (epoch + u_i) % len(slices)
            order = list(range(offset, len(slices))) + list(range(offset))
            for position, code in enumerate(order):
                shard = picked[code][u_i]
                b = batches[code][shard]
                key = (reshard, neg_epoch, code, shard)
                # the shard graph depends on the reshard window only: keying it
                # on the negatives would rebuild and hold sixty graphs every
                # five epochs, which is both wasted work and a leak until the
                # reshard
                gkey = (reshard, code, shard)
                if gkey not in graph_cache:
                    r = raw[code][shard]
                    graph_cache[gkey] = model.prepare_graph(
                        *C.shard_adjacency(r[0], r[1], spots_by_slice[code],
                                           ns, npx),
                        tag=f"sr_g{code}_{shard}")
                model.use_graph(graph_cache[gkey])
                users = spots_by_slice[code][b["users"]].astype(np.uint32)
                pos = b["positive"].astype(np.uint32)
                neg = b["negative"].astype(np.uint32)
                T = int(users.size)
                if key not in coef_cache:
                    cu = (np.bincount(users, minlength=ns).astype(np.float64) / T)
                    cp = ((np.bincount(pos, minlength=npx)
                           + np.bincount(neg, minlength=npx)).astype(np.float64) / T)
                    coef_cache[key] = (cu, cp)
                model.batch(key, users, pos, neg, np.float32(1.0 / (len(slices) * T)))
                model.propagate()
                model.bpr_forward(read=False)
                model.bpr_grads()
                model.backward(accumulate=position > 0)
            # the ego L2 takes the coefficient vector averaged over the slices
            cu = sum(coef_cache[(reshard, neg_epoch, c, picked[c][u_i])][0]
                     for c in range(len(slices))) / len(slices)
            cp = sum(coef_cache[(reshard, neg_epoch, c, picked[c][u_i])][1]
                     for c in range(len(slices))) / len(slices)
            model.set_ego((decay * cu).astype(np.float32),
                          (decay * cp).astype(np.float32))
            model._ego()
            model.clip_grads(clip)
            model.adam(lr)
        dev.sync()
        # every slice's BPR carried 1/num_slices: accumulated over the epoch,
        # divided by the update count, that is the epoch's mean BPR
        epoch_bpr = model.read_loss() / cfg["updates_per_epoch"]
        refreshed = False
        if (epoch + 1) % refresh_every == 0:
            h = first_layer_message(model, full, ns, dim)
            gate.gate_epoch = epoch + 1
            gate.refresh_gate(h, g["spatial"])
            gate.refresh(h, g["spatial"])
            coef = gate.coefficients()
            model.set_gate(coef["gate"], coef["coefficient"])
            refreshed = True
            summary = {k: v for k, v in gate.summary().items() if k != "by_slice"}
            gate_log.append(dict(epoch=epoch + 1, **summary))
        row = {"epoch": epoch + 1, "bpr": float(epoch_bpr), "gate_refreshed": refreshed,
                   "seconds": time.perf_counter() - t0, "graphs": len(graph_cache)}
        history.append(row)
        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            log(f"EPOCH {epoch+1}/{epochs} bpr={row['bpr']:.6f} "
                f"seconds={row['seconds']:.3f} graphs={row['graphs']}"
                + (f" gate_valid={gate_log[-1]['valid_coverage_fraction']:.3f}"
                   if refreshed else ""))
    wall = time.perf_counter() - started
    result = {"case": case, "config": dict(cfg, epochs=epochs, seed=seed),
                  "history": history, "gate": gate_log,
                  "r_by_slice": {str(k): v for k, v in r_by_slice.items()},
                  "wall_seconds": wall, "device": f"gpu{gpu}", "seed": seed}
    if export:
        # the readout sees the propagated output, which the gate-corrected
        # spatial term must not change after the fact: hand it the scaled graph
        model.set_spatial(coo.col.astype(np.uint32), coo.row.astype(np.uint32),
                          (coo.data * scale[coo.row]).astype(np.float32),
                          att_unscaled=(coo.data * scale[coo.row]).astype(np.float32))
        model.set_gate(coef["gate"], coef["coefficient"])
        model.use_graph(full)
        model.propagate()
        dev.sync()
        np.savez(export, spot=dev.read("sr_uout", (ns, dim)),
                 peak=dev.read("sr_pout", (npx, dim)),
                 spots=g["spots"], labels=labels)
        log(f"exported {export}")
    if out:
        Path(out).write_text(json.dumps(result, indent=1))
    return result


def run(case, epochs=None, **kwargs):
    cfg = C.CASES[case]
    epochs = cfg["epochs"] if epochs is None else epochs
    if "slice_shards" in cfg:
        return run_multislice(case, epochs, **kwargs)
    return run_single(case, epochs, **kwargs)


def report(case, result, log=print):
    """The run against the tutorial's recorded last-epoch bpr.

    A shorter run is reported as such: its bpr is not comparable to the final
    row of a 300- or 500-epoch table, and printing a relative error would imply
    that it is.
    """
    cfg = C.CASES[case]
    last = result["history"][-1]
    target = cfg["final_bpr"]
    done = len(result["history"])
    log("")
    if done < cfg["epochs"]:
        log(f"{done} of the tutorial's {cfg['epochs']} epochs: "
            f"bpr {last['bpr']:.6f} (recorded final {target:.6f}, not comparable)")
    else:
        log(f"{'':16s}{'epochs':>7s}{'bpr':>11s}{'recorded':>11s}{'rel':>10s}")
        log(f"{'this run':16s}{done:7d}{last['bpr']:11.6f}"
            f"{target:11.6f}{(last['bpr'] - target) / target:10.2e}")
    if "wall_seconds" in result:
        per_epoch = sum(h["seconds"] for h in result["history"][1:]) / max(
            1, len(result["history"]) - 1)
        log(f"wall {result['wall_seconds']:.1f} s, "
            f"{per_epoch:.3f} s/epoch, {1000 * per_epoch / (cfg['updates_per_epoch'] * 4):.1f}"
            f" ms per propagation")
    else:
        log(f"{result['ms_step']:.2f} ms/step (device), "
            f"{result['ms_step_incl_prep']:.2f} ms/step including host work")
    if "gate" in result:
        guard = result["gate"][-1]
        log(f"gate states {len(result['gate'])}, last mean {guard['gate_mean']:.4f} "
            f"coverage {guard['valid_coverage_fraction']:.4f}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=sorted(C.CASES))
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out")
    ap.add_argument("--export")
    ap.add_argument("--init")
    ap.add_argument("--save-init")
    ap.add_argument("--refresh-every", type=int, default=None)
    a = ap.parse_args(argv)
    cfg = C.CASES[a.case]
    extra = {}
    if a.seed is not None:
        extra["seed"] = a.seed
    if "slice_shards" not in cfg:
        extra.update(init=a.init, save_init=a.save_init)
    elif a.refresh_every is not None:
        extra["refresh_every"] = a.refresh_every
    result = run(a.case, a.epochs, gpu=a.gpu, out=a.out, export=a.export, **extra)
    report(a.case, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
