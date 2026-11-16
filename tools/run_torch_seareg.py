"""SEAREG's objective in torch, transcribed: the same-batches baseline.

``run_l2_seareg.py`` is the port. To say anything about its speed or its path
through the loss surface, the other side has to see **the same batches** on
**the same card**: that is what this file is. It is our own transcription of
``seareg/model.py`` (propagate) and ``train.py`` (grouped sampled BPR, weighted
ego L2, clip, Adam), not the upstream package -- the upstream package's own
numbers are what the tutorial notebooks recorded.

Only the single-slice path exists here; T6's multislice gate is a kernel-side
implementation and has no torch twin in this repository.

Runs in a torch environment (the statools venv has no torch)::

    torch-env/bin/python tools/run_torch_seareg.py ME13_joint_2187 \\
        --epochs 300 --device cuda:0 --out /tmp/t1.json

Paired with the kernel driver it answers two questions:

* ``--init <npz>`` on both sides: does the port follow the same trajectory when
  the start is shared? (it does: 5.1e-04 relative at epoch 300 on T1, which
  separates arithmetic from initialization);
* same card, same epochs: how much faster is the kernel per step?

The transcription is faithful enough to be a baseline: on T1 at 300 epochs it
prints 0.444549, the bpr in the tutorial notebook's last row.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import seareg_case as C
import torch
import torch.nn.functional as F


def to_sparse(m, device):
    c = m.tocoo()
    i = torch.from_numpy(np.stack([c.row, c.col])).long().to(device)
    v = torch.from_numpy(c.data).float().to(device)
    return torch.sparse_coo_tensor(i, v, c.shape).coalesce()


class Model(torch.nn.Module):
    def __init__(self, n_spot, n_peak, n_motif, dim):
        super().__init__()
        self.spot = torch.nn.Parameter(torch.zeros(n_spot, dim))
        self.peak = torch.nn.Parameter(torch.zeros(n_peak, dim))
        self.kmer = (torch.nn.Parameter(torch.zeros(n_motif, dim)) if n_motif else None)
        for p in (self.spot, self.peak, self.kmer):
            if p is not None:
                torch.nn.init.xavier_uniform_(p)

    def propagate(self, a, dna, spatial, rs, rd):
        u0, p0 = self.spot, self.peak
        x1 = torch.sparse.mm(a, torch.cat([u0, p0]))
        u1, p1 = torch.split(x1, [u0.shape[0], p0.shape[0]])
        u1 = u1 + rs * torch.sparse.mm(spatial, u0)
        k1 = None
        if self.kmer is not None:
            p1d, k1 = torch.split(torch.sparse.mm(dna, torch.cat([p0, self.kmer])),
                                  [p0.shape[0], self.kmer.shape[0]])
            p1 = p1 + rd * p1d
        x2 = torch.sparse.mm(a, torch.cat([u1, p1]))
        u2, p2 = torch.split(x2, [u0.shape[0], p0.shape[0]])
        u2 = u2 + rs * torch.sparse.mm(spatial, u1)
        if self.kmer is not None:
            p2d, k2 = torch.split(torch.sparse.mm(dna, torch.cat([p1, k1])),
                                  [p0.shape[0], self.kmer.shape[0]])
            p2 = p2 + rd * p2d
            kout = k1 + k2
        else:
            kout = None
        return u1 + u2, p1 + p2, kout


def run(case, epochs, *, device_name="cuda:0", lr=1e-3, decay=1e-3, dna_decay=1e-5,
        dna_alpha=0.5, shards=None, pn_r=None, seed=1234, dim=64, clip=0.5,
        motif_cap=2.0, reshard_every=100, negative_refresh=None, out=None,
        export=None, init=None, log=print):
    cfg = C.CASES[case]
    if "slice_shards" in cfg:
        raise SystemExit(f"{case} is multislice; this transcription covers the "
                         f"single-slice tutorials only")
    shards = cfg["shards"] if shards is None else shards
    pn_r = cfg["pn_r"] if pn_r is None else pn_r
    negative_refresh = (cfg["negative_refresh"] if negative_refresh is None
                        else negative_refresh)
    g = C.load(case)
    device = torch.device(device_name)
    torch.manual_seed(seed)
    np.random.seed(seed)
    ssp = to_sparse(g["spatial"], device)
    dsp = to_sparse(g["dna"], device) if g["dna"] is not None else None
    model = Model(g["n_spot"], g["n_peak"], g["n_motif"], dim).to(device)
    if init is not None:
        z = np.load(init)
        with torch.no_grad():
            model.spot.copy_(torch.from_numpy(z["emb"][:g["n_spot"]]))
            model.peak.copy_(torch.from_numpy(z["emb"][g["n_spot"]:]))
            if model.kmer is not None and "kmer" in z.files:
                model.kmer.copy_(torch.from_numpy(z["kmer"]))
    if g["dna"] is not None:
        d = torch.from_numpy(g["motif_deg"]).to(device)
        w = d.clamp_min(1).pow(dna_alpha)
        dna_reg_weight = (w / (w.mean() + 1e-12)).detach()
    else:
        dna_reg_weight = None
    params = [p for p in (model.spot, model.peak, model.kmer) if p is not None]
    opt = torch.optim.Adam(params, lr=lr)
    sam = C.Sampler(g["x"], seed=seed, shards=shards, pn_r=pn_r,
                    reshard_every=reshard_every,
                    negative_refresh=negative_refresh)
    graph_cache = {}
    history = []

    def torch_graph(m):
        """Upstream caches the CPU sparse graph and copies it per step."""
        key = id(m)
        if key not in graph_cache:
            graph_cache[key] = to_sparse(m, torch.device("cpu"))
        return graph_cache[key].to(device)

    for epoch in range(epochs):
        t0 = time.perf_counter()
        batches = sam.at_epoch(epoch)
        sample_s = time.perf_counter() - t0
        tot = np.zeros(4)
        step_s = 0.0
        for b in batches:
            ts = time.perf_counter()
            users = torch.from_numpy(b["users"]).to(device)
            pos = torch.from_numpy(b["positive"]).to(device)
            neg = torch.from_numpy(b["negative"]).to(device)
            T = users.numel()
            w = torch.full((T,), 1.0 / T, dtype=torch.float32, device=device)
            shard = torch_graph(b["adjacency"])
            opt.zero_grad()
            u, p, _ = model.propagate(shard, dsp, ssp, g["rs"], g["rd"])
            bpr = (-F.logsigmoid((u[users] * p[pos]).sum(1)
                                 - (u[users] * p[neg]).sum(1)) * w).sum()
            cu = torch.bincount(users, minlength=g["n_spot"]).float() / T
            cp = (torch.bincount(pos, minlength=g["n_peak"]).float()
                  + torch.bincount(neg, minlength=g["n_peak"]).float()) / T
            reg = 0.5 * ((cu * model.spot.square().sum(1)).sum()
                         + (cp * model.peak.square().sum(1)).sum())
            reg_dna = (0.5 * (dna_reg_weight * model.kmer.square().sum(1)).mean()
                       if dna_reg_weight is not None
                       else torch.zeros((), device=device))
            loss = bpr + decay * reg + dna_decay * reg_dna
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, clip)
            opt.step()
            if model.kmer is not None and motif_cap > 0:
                with torch.no_grad():
                    rn = model.kmer.norm(dim=1, keepdim=True)
                    lim = (rn.mean() * motif_cap).clamp_min(6.0)
                    model.kmer.mul_((lim / rn.clamp_min(1e-8)).clamp(max=1))
            step_s += time.perf_counter() - ts
            tot += [loss.item(), bpr.item(), reg.item(), reg_dna.item()]
        row = dict(epoch=epoch + 1, steps=len(batches),
                   **{k: v / len(batches) for k, v in
                      zip(("loss", "bpr", "reg", "reg_dna"), tot)},
                   seconds=time.perf_counter() - t0, sample_seconds=sample_s,
                   step_seconds=step_s)
        history.append(row)
        if epoch % 10 == 0 or epoch == epochs - 1:
            log(f"EPOCH {row['epoch']}/{epochs} loss={row['loss']:.6f} "
                f"bpr={row['bpr']:.6f} reg={row['reg']:.4f} "
                f"seconds={row['seconds']:.4f}")
    result = {"case": case, "epochs": epochs, "shards": shards, "history": history,
                  "wall": sum(r["seconds"] for r in history),
                  "step_wall": sum(r["step_seconds"] for r in history)}
    if out:
        Path(out).write_text(json.dumps(result, indent=1))
    if export:
        with torch.no_grad():
            u, p, k = model.propagate(to_sparse(g["adj"], device), dsp, ssp,
                                      g["rs"], g["rd"])
        np.savez_compressed(export, spot=u.cpu().numpy(), peak=p.cpu().numpy(),
                            spots=g["spots"], labels=g["labels"],
                            **({"motif": k.cpu().numpy()} if k is not None else {}))
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=sorted(C.CASES))
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out")
    ap.add_argument("--export")
    ap.add_argument("--init")
    a = ap.parse_args(argv)
    cfg = C.CASES[a.case]
    epochs = cfg["epochs"] if a.epochs is None else a.epochs
    extra = {} if a.seed is None else {"seed": a.seed}
    r = run(a.case, epochs, device_name=a.device, out=a.out, export=a.export,
            init=a.init, **extra)
    steps = sum(h["steps"] for h in r["history"])
    target = cfg["final_bpr"]
    last = r["history"][-1]["bpr"]
    if len(r["history"]) < cfg["epochs"]:
        # a short run is a smoke test, not a reproduction: its bpr is not the
        # row the notebook's table ends on
        print(f"bpr {last:.6f} at epoch {len(r['history'])} of {cfg['epochs']} "
              f"(recorded final {target:.6f}, not comparable)")
    else:
        print(f"bpr {last:.6f} at epoch {len(r['history'])} "
              f"(recorded {target:.6f}, rel {(last - target) / target:+.2e})")
    print(f"{1000 * r['step_wall'] / steps:.2f} ms/step "
          f"({1000 * r['wall'] / steps:.2f} including sampling)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
