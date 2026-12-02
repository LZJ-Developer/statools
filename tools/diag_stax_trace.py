"""Multi-step stax trace: the port's loop against upstream's, step by step.

``torch_diff_stax.py`` compares one step and passes -- the forward, every
gradient and every parameter delta. The KL still climbs to 1e36 over a few
hundred steps, so the fault is in the loop, not in the formula, and a
single-step diff cannot see it.

This runs the same start (weights, graph, the port's resident noise) through
both loops with upstream's optimiser (four Adam groups, norm1 at 10x, weight
decay 5e-4, clip to 10, `get_linear_schedule_with_warmup` over epochs) and
writes a scalar per step. The first step whose numbers separate names the
quantity that is wrong.

Two interpreters, because the port and upstream need different ones::

    .venv/bin/python tools/diag_stax_trace.py data --section 151507 --out /tmp/stax_d.npz
    .venv/bin/python tools/diag_stax_trace.py port --data /tmp/stax_d.npz \
        --steps 400 --out /tmp/stax_port_trace.npz
    STAX_SRC=/path/to/STAX /path/to/torch-python tools/diag_stax_trace.py torch \
        --in /tmp/stax_port_trace.npz --out /tmp/stax_torch_trace.npz
    .venv/bin/python tools/diag_stax_trace.py compare --a /tmp/stax_port_trace.npz \
        --b /tmp/stax_torch_trace.npz

A trace holds, per step: ``mse`` (alpha * mse * F), ``kl`` (beta * KL), ``lr``,
``gnorm`` (the norm before clipping), ``mu`` (max |mu|), ``var`` (max var),
``rec`` (max |rec|) and ``w`` (norm of the first encoder weight).
"""
import os
import sys
import types

import numpy as np
from _data import root

ROOT = str(root())
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
N_DOMAINS = 7
H, MULT, HEADS = 16, 8, 2
TRACE = ("mse", "kl", "lr", "gnorm", "mu", "var", "rec", "w")


# ------------------------------------------------------------------- data
def cmd_data(argv):
    """One DLPFC slice prepared as run_l2_stax.py prepares it."""
    import anndata as ad

    from statools._graph import require_radius as _resolve_radius
    from statools.stagate import _prepare
    from statools.stagate import _radius_graph as _graph
    from tools.run_l2_stax import truth_labels

    section = argv[argv.index("--section") + 1] if "--section" in argv else "151507"
    out = argv[argv.index("--out") + 1]
    adata = ad.read_h5ad(f"{ROOT}/dlpfc/DLPFC_{section}.h5ad")
    x = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    coords = np.asarray(adata.obsm["spatial"])
    truth = truth_labels(f"{ROOT}/tutorial/stagate/Data/DLPFC_annotations/"
                         f"{section}_truth.txt", list(adata.obs_names))
    matrix, _ = _prepare(np.asarray(x, np.float32), 3000, "seurat")
    radius, _ = _resolve_radius(coords, None)
    src, dst, _d, _m = _graph(coords, radius)
    np.savez(out, x=np.ascontiguousarray(matrix, np.float32),
             src=src.astype(np.int64), dst=dst.astype(np.int64),
             truth=truth.astype("<U16"), coords=coords)
    print(f"{section}: x {matrix.shape}, {src.size} edges, radius {radius}, "
          f"{(truth != '').sum()} labelled")


# ------------------------------------------------------------------- port
def cmd_port(argv):
    from statools.kernels.stax import Stax

    steps = int(argv[argv.index("--steps") + 1]) if "--steps" in argv else 400
    out = argv[argv.index("--out") + 1]
    seed = int(argv[argv.index("--seed") + 1]) if "--seed" in argv else 42
    if "--data" in argv:
        z = np.load(argv[argv.index("--data") + 1])
        x, src, dst = z["x"], z["src"], z["dst"]
    else:
        from tools.run_stagate import graph
        n, f = 600, 300
        src, dst = graph(n)
        x = np.random.RandomState(seed).rand(n, f).astype(np.float32)

    st = Stax(x, src, dst, h=H, multiple=MULT, heads=HEADS, seed=seed,
              n_epoch=steps)
    p0 = {k: st.dev.read(k, st.shape[k]).copy() for k in st.shape}
    # one resident draw for the whole trace: the torch side is patched to the
    # same array, and a fresh draw per step on either side would make the two
    # trajectories incomparable after step 1
    eps = st.eps_np
    tr = {k: [] for k in TRACE}
    for _ in range(steps):
        st.step(eps=eps)
        mse, kl = st.loss()
        stat = st.dev.read("stat", (8,))
        w = st.dev.read("e1_W", st.shape["e1_W"]).astype(np.float64)
        mu = st.dev.read("mu", (st.n, st.HL))
        var = st.dev.read("var", (st.n, st.HL))
        rec = st.dev.read("rec", (st.n, st.F))
        T = steps
        warm = int(T * 0.1)
        t = st.t - 1
        lam = (t / max(1, warm)) if t < warm else max(0.0, (T - t) / max(1, T - warm))
        tr["mse"].append(mse)
        tr["kl"].append(kl)
        tr["lr"].append(st.lr * lam)
        tr["gnorm"].append(float(stat[1]))
        tr["mu"].append(float(np.abs(mu).max()))
        tr["var"].append(float(var.max()))
        tr["rec"].append(float(np.abs(rec).max()))
        tr["w"].append(float(np.linalg.norm(w)))
    np.savez(out, x=x, src=src.astype(np.int64), dst=dst.astype(np.int64),
             eps=st.eps_np, **{f"p0_{k}": v for k, v in p0.items()},
             **{k: np.asarray(v) for k, v in tr.items()})
    print("port  " + "  ".join(f"{k} {tr[k][-1]:.4g}" for k in TRACE))


# ------------------------------------------------------------------ torch
def _shim(src_dir):
    """Register STA/model on its own; STA/__init__ imports scanpy."""
    root = os.path.join(src_dir, "STA", "model")
    if not os.path.isdir(root):
        raise SystemExit(f"{root} is not a directory; STAX_SRC must hold STA/")
    pkg = types.ModuleType("STA_model")
    pkg.__path__ = [root]
    sys.modules["STA_model"] = pkg
    from STA_model import layer
    from STA_model.graph import Graph
    from STA_model.loss import kl_div
    from STA_model.model import Model
    return layer, Graph, kl_div, Model


def cmd_torch(argv):
    """Upstream's own loop, from the port's start and noise."""
    src_dir = os.environ.get("STAX_SRC")
    if not src_dir:
        raise SystemExit("set STAX_SRC to the directory containing STA/")
    layer, Graph, kl_div, Model = _shim(src_dir)
    import torch
    import torch.nn.functional as F

    z = np.load(argv[argv.index("--in") + 1])
    out = argv[argv.index("--out") + 1]
    x = torch.as_tensor(z["x"])
    n, feat = x.shape
    src = torch.as_tensor(z["src"])
    dst = torch.as_tensor(z["dst"])
    steps = len(z["kl"])
    nh = len([k for k in z.files if k.startswith("p0_e2_") and k.endswith("_W")])
    tags = {"e1": ["e1"], "e2": [f"e2_{i}" for i in range(nh)],
            "m": [f"m_{i}" for i in range(nh)], "v": [f"v_{i}" for i in range(nh)],
            "d": [f"d_{i}" for i in range(nh)], "o": ["o"]}

    model = Model(feat, H, multiple=MULT, num_heads=nh, n_domain=1)
    convs = [(model.encoder.conv1, tags["e1"]), (model.encoder.conv2, tags["e2"]),
             (model.encoder.conv_mean, tags["m"]), (model.encoder.conv_var, tags["v"]),
             (model.decoder.conv1, tags["d"]), (model.decoder.conv2, tags["o"])]
    with torch.no_grad():
        for conv, names in convs:
            w, al, ar, b = (conv.fc.weight, conv.attn_l, conv.attn_r, conv.bias)
            od = conv._out_feats
            for i, tag in enumerate(names):
                lo, hi = i * od, (i + 1) * od
                w[lo:hi].copy_(torch.as_tensor(z[f"p0_{tag}_W"].T))
                al[0, i].copy_(torch.as_tensor(z[f"p0_{tag}_al"]))
                ar[0, i].copy_(torch.as_tensor(z[f"p0_{tag}_ar"]))
                b[lo:hi].copy_(torch.as_tensor(z[f"p0_{tag}_b"]))
        model.decoder.norm1.bns[0].weight.copy_(torch.as_tensor(z["p0_gamma"]))
        model.decoder.norm1.bns[0].bias.copy_(torch.as_tensor(z["p0_beta"]))

    eps = torch.as_tensor(z["eps"])
    layer.reparameterize = lambda mu, var: mu + var.sqrt() * eps

    # STS's own drawing order: Model.fit, full_batch mode, one step per epoch
    opt = torch.optim.Adam([
        {"params": list(model.encoder.parameters()), "lr": 1e-3, "weight_decay": 5e-4},
        {"params": list(model.decoder.conv1.parameters()), "lr": 1e-3, "weight_decay": 5e-4},
        {"params": list(model.decoder.conv2.parameters()), "lr": 1e-3, "weight_decay": 5e-4},
        {"params": list(model.decoder.norm1.parameters()), "lr": 1e-2, "weight_decay": 5e-4},
    ])

    def lam(t):
        warm = int(steps * 0.1)
        return (t / max(1, warm)) if t < warm else max(0.0, (steps - t) / max(1, steps - warm))

    # LambdaLR(lr_lambda) sets the multiplier at construction, so epoch t runs
    # at base_lr * lam(t); the port's `t` is incremented after its update.
    base = [g["lr"] for g in opt.param_groups]

    graph = Graph(src, dst, n, {"feature": x, "batch": torch.zeros(n, dtype=torch.long),
                                "spot_quality": torch.ones(n, dtype=torch.bool)})
    tr = {k: [] for k in TRACE}
    for t in range(steps):
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * lam(t)
        zt, mu, var = model.encoder(x, graph)
        rec, _sig = model.decoder(zt, torch.zeros(n, dtype=torch.long), graph)
        mse = F.mse_loss(rec, x) * x.size(-1)
        kl = kl_div(mu, var)
        opt.zero_grad()
        (mse + kl).backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        tr["mse"].append(float(mse))
        tr["kl"].append(float(kl))
        tr["lr"].append(opt.param_groups[0]["lr"])
        tr["gnorm"].append(float(gn))
        tr["mu"].append(float(mu.abs().max()))
        tr["var"].append(float(var.max()))
        tr["rec"].append(float(rec.abs().max()))
        tr["w"].append(float(model.encoder.conv1.fc.weight.norm()))

    np.savez(out, **{k: np.asarray(v) for k, v in tr.items()})
    print("torch " + "  ".join(f"{k} {tr[k][-1]:.4g}" for k in TRACE))


# ---------------------------------------------------------------- compare
def cmd_compare(argv):
    a = np.load(argv[argv.index("--a") + 1])
    b = np.load(argv[argv.index("--b") + 1])
    print(f"{'step':>5s}" + "".join(f"{k:>13s}" for k in TRACE))
    for t in range(len(a["kl"])):
        cells = ""
        for k in TRACE:
            va, vb = float(a[k][t]), float(b[k][t])
            scale = max(abs(va), abs(vb), 1e-12)
            cells += f"{va - vb:>13.3e}" if abs(va - vb) > 1e-4 * scale else f"{'':>13s}"
        if cells.strip():
            print(f"{t:>5d}{cells}")
    for k in TRACE:
        va, vb = np.asarray(a[k]), np.asarray(b[k])
        rel = np.abs(va - vb) / np.maximum(np.maximum(np.abs(va), np.abs(vb)), 1e-12)
        first = int(np.argmax(rel > 1e-3)) if (rel > 1e-3).any() else -1
        print(f"{k:>6s} worst rel {rel.max():.3e}  first >1e-3 at step {first}  "
              f"port {va[-1]:.4g}  torch {vb[-1]:.4g}")


def main(argv):
    mode = argv[1] if len(argv) > 1 else ""
    {"data": cmd_data, "port": cmd_port, "torch": cmd_torch,
     "compare": cmd_compare}.get(mode, lambda _a: print(__doc__))(argv)


if __name__ == "__main__":
    main(sys.argv)
