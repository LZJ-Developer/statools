"""STAMapper: torch's vendored ``CGGCNet`` against the wgpu port, from
identical weights, one Adam step.

``tests/check_stamapper.py`` compares the port to a float64 transcription of
the vendored formulae. This compares it to the upstream code itself: the same
``CGGCNet`` built from the vendored ``model/`` package on a DGL heterogeneous
graph, the same parameters, the same five relations, one forward, the same
label-smoothed cross-entropy, one backward and one Adam step -- then the
logits, the loss, the two hidden states and **every parameter delta**.

The starting weights come from numpy: the port's own ``RandomState`` seed
draws (``CGGC``'s xavier init), written out by ``--side port`` and copied
entry for entry into torch's ``Parameter`` objects by ``--side torch``. So the
two sides start bit-identical in float32, and the only difference left is the
arithmetic.

Upstream is in train mode by default, where ``dropout=0.2`` on the shared
hidden block and ``attn_drop=0.6`` in the head are live. The port has no
dropout, so the torch model runs in ``eval()``; the comparison is the
zero-dropout model (the same convention ``check_stamapper.py`` uses).

The bar is torch's own float32-versus-float64 gap for the same quantity
(``max(32 * gap, 2e-6)``): both dtype runs start from the same float32 weights,
so the gap is the backend's rounding, not a number chosen to pass.

Two interpreters, because no environment holds both stacks: the port needs
``wgpu``, upstream needs torch + dgl. Only raw float32 in an ``.npz`` crosses.

    .venv/bin/python -m tools.torch_diff_stamapper --side port \\
        --out /tmp/sm_port.npz
    STAMAPPER_SRC=/path/to/STAMapper torch-env/bin/python \\
        tools/torch_diff_stamapper.py --side torch --out /tmp/sm_torch.npz \\
        --in /tmp/sm_port.npz
    .venv/bin/python -m tools.torch_diff_stamapper --side compare \\
        --out /tmp/sm_port.npz --b /tmp/sm_torch.npz

``STAMAPPER_SRC`` is the directory containing the ``STAMapper/`` package
(the vendored checkout's ``STAMapper/`` project root).

Covered: the embedding layer on both arithmetic paths (``n_feat > h_dim``
multiplies before aggregating, ``n_feat < h_dim`` after), the shared two-
application hidden block over all five ``HiddenRRGCN`` relations, the 12-head
additive-attention classifier, LayerNorm on both node types in both layers,
label-smoothed class-weighted CE, and one Adam step over every parameter.

Not covered: dropout (eval mode), the graph builder's real edge set (the case
builder here is the test fixture's, as in ``check_stamapper.py``), ``make_class_weights``,
the minibatch sampler, the training schedule, and ``CGGCNet.norm_layers``,
an unused ``nn.LayerNorm`` upstream constructs but never calls.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# The patched upstream copy sits in `spatia`'s `algorithms/packages`, beside
# this checkout; $STAMAPPER_SRC points elsewhere.
DEFAULT_SRC = os.path.abspath(os.path.join(
    ROOT, os.pardir, "spatia", "algorithms", "packages", "stamapper", "STAMapper"))

# (tag, seed, n_cell, n_gene, per, n_feat, h_dim, n_class, sim, heads)
#   the first case aggregates before multiplying (n_feat < h_dim),
#   the second multiplies before aggregating (n_feat > h_dim)
CASES = (
    ("small", 11, 24, 20, 5, 18, 32, 5, 3, 12),
    ("premul", 21, 18, 16, 6, 40, 24, 6, 3, 8),
)


def make_case(seed, n_cell, n_gene, per, n_feat, H, n_class, sim):
    """The cell-gene graph ``check_stamapper.make_model_case`` builds."""
    rng = np.random.RandomState(seed)
    X = rng.normal(0.0, 1.0, (n_cell, n_feat)).astype(np.float32)
    g = np.concatenate([rng.choice(n_gene, per, replace=False)
                        for _ in range(n_cell)]).astype(np.int64)
    c = np.repeat(np.arange(n_cell), per).astype(np.int64)
    st = np.concatenate([rng.choice(n_cell, sim, replace=False)
                         for _ in range(n_cell)]).astype(np.int64)
    std = np.repeat(np.arange(n_cell), sim).astype(np.int64)
    loop_c = np.arange(n_cell)
    loop_g = np.arange(n_gene)
    y = rng.randint(0, n_class, n_cell)
    cnt = np.bincount(y, minlength=n_class).astype(np.float64)
    w = 1.0 / np.sqrt(np.maximum(cnt, 1.0))
    w = (w / w.sum()).astype(np.float32)
    edges = {
        "express": ("cell", "gene", c, g),
        "self_loop_cell": ("cell", "cell", loop_c, loop_c),
        "expressed_by": ("gene", "cell", g, c),
        "similar_to": ("cell", "cell", st, std),
        "self_loop_gene": ("gene", "gene", loop_g, loop_g),
    }
    return {"X": X, "edges": edges, "y": y, "w": w, "H": H, "C": n_class,
            "heads": None, "n_cell": n_cell, "n_gene": n_gene, "n_feat": n_feat}


# ------------------------------------------------------------------- port
def side_port(out_path):
    from statools.kernels.core import Device
    from statools.kernels.stamapper import CGGC

    dev = Device()
    payload = {}
    for tag, seed, nc, ng, per, nf, H, C, sim, heads in CASES:
        case = make_case(seed, nc, ng, per, nf, H, C, sim)
        case["heads"] = heads
        m = CGGC(dev, nc, ng, nf, H, heads, C, case["edges"], seed=seed + 2,
                 eps=0.1, slope=0.05, lr=3e-4, wd=1e-2)
        m.set_inputs(case["X"], case["y"], case["w"])
        p0 = m.params()
        m.run(update=False)
        logits, loss = m.logits(), m.loss()
        tens = m.tensors()
        m.update()
        p1 = m.params()
        payload[f"{tag}_X"] = case["X"]
        payload[f"{tag}_y"] = case["y"]
        payload[f"{tag}_w"] = case["w"]
        for name, (st, dt, src, dst) in case["edges"].items():
            payload[f"{tag}_edge_{name}_st"] = np.array(st)
            payload[f"{tag}_edge_{name}_dt"] = np.array(dt)
            payload[f"{tag}_edge_{name}_src"] = src
            payload[f"{tag}_edge_{name}_dst"] = dst
        payload[f"{tag}_logits"] = logits
        payload[f"{tag}_loss"] = np.array(loss)
        payload[f"{tag}_hcell"] = tens["h_a1_out_cell"]
        payload[f"{tag}_hgene"] = tens["h_a1_out_gene"]
        for k in p0:
            payload[f"{tag}_p0_{k}"] = p0[k]
            payload[f"{tag}_delta_{k}"] = p1[k] - p0[k]
        print(f"port {tag}: n_cell={nc} n_gene={ng} n_feat={nf} H={H} "
              f"heads={heads} C={C}, loss {loss:.6f}")
    np.savez(out_path, **payload)
    print(f"port: wrote {out_path}")


# ------------------------------------------------------------------ torch
def _mapping(model):
    """port parameter name -> the upstream module holding the same tensor."""
    emb = model.embed_layer
    rg = model.rgcn.layers[0]          # both list entries are the shared module
    cc = model.cell_classifier
    gat = cc.conv.mods["expressed_by"]
    return {
        "e_WX": emb.weights["express"],
        "e_WSELF": emb.weights["self_loop_cell"],
        "e_bG": emb.h_bias["gene"],
        "e_bC": emb.h_bias["cell"],
        "e_gamG": emb.norm_layers["gene"].weight,
        "e_betG": emb.norm_layers["gene"].bias,
        "e_gamC": emb.norm_layers["cell"].weight,
        "e_betC": emb.norm_layers["cell"].bias,
        "h_W_eb": rg.conv.mods["expressed_by"].weight,
        "h_W_sc": rg.conv.mods["self_loop_cell"].weight,
        "h_W_st": rg.conv.mods["similar_to"].weight,
        "h_W_ex": rg.conv.mods["express"].weight,
        "h_W_sg": rg.conv.mods["self_loop_gene"].weight,
        "h_bC": rg.h_bias["cell"],
        "h_bG": rg.h_bias["gene"],
        "h_gamC": rg.norm_layers["cell"].weight,
        "h_betC": rg.norm_layers["cell"].bias,
        "h_gamG": rg.norm_layers["gene"].weight,
        "h_betG": rg.norm_layers["gene"].bias,
        "hd_WS": gat.fc_src.weight,
        "hd_WD": gat.fc_dst.weight,
        "hd_AL": gat.attn_l,
        "hd_AR": gat.attn_r,
        "hd_BS": cc.h_bias["cell"],
        "hd_GAM": cc.norm_layers["cell"].weight,
        "hd_BET": cc.norm_layers["cell"].bias,
    }


def side_torch(out_path, in_path):
    src = os.environ.get("STAMAPPER_SRC", DEFAULT_SRC)
    if not os.path.isdir(os.path.join(src, "STAMapper")):
        raise SystemExit(f"STAMAPPER_SRC={src!r} does not contain STAMapper/")
    sys.path.insert(0, src)
    import dgl
    import torch as th
    from STAMapper.model.cggc import CGGCNet
    from STAMapper.model.loss import LabelSmoothingCrossEntropy
    from STAMapper.PARAMETERS import get_model_params

    z = np.load(in_path)
    payload = {}
    criterion = LabelSmoothingCrossEntropy(eps=0.1, reduction="mean")
    rels = ("express", "self_loop_cell", "expressed_by", "similar_to",
            "self_loop_gene")

    def run_case(tag, g, X, y, w, nf, H, C, heads, dtype):
        def build():
            mp = dict(get_model_params(kwdict_outgat={"n_heads": heads}))
            mp.pop("h_dim")
            return CGGCNet(g, in_dim_dict={"cell": nf, "gene": H}, h_dim=H,
                           out_dim=C, **mp)

        model = build().to(dtype)
        model.eval()                   # dropout is train-mode only upstream
        mp = _mapping(model)
        # every upstream parameter is either mapped or the unused LayerNorm
        unused = {"norm_layers.weight", "norm_layers.bias"}
        named = dict(model.named_parameters())
        used = {_name_of(p, named) for p in mp.values()}
        extra = set(named) - used - unused
        missing = used - set(named)
        assert not extra and not missing, (sorted(extra), sorted(missing))
        for k, p in mp.items():
            arr = z[f"{tag}_p0_{k}"].reshape(p.shape)
            with th.no_grad():
                p.copy_(th.as_tensor(arr, dtype=dtype))
        Xt = th.as_tensor(X, dtype=dtype)
        yt = th.as_tensor(y, dtype=th.long)
        wt = th.as_tensor(w, dtype=dtype)
        opt = th.optim.Adam(model.parameters(), lr=3e-4, weight_decay=1e-2)
        opt.zero_grad()
        # cggc.py:206-209, the non-residual branch, written open so the
        # hidden state is readable before the classifier
        h0 = model.embed_layer(g, {"cell": Xt})
        h1 = model.rgcn(g, h0)
        logits = model.cell_classifier(g, h1)["cell"]
        loss = criterion(logits, yt, weight=wt)
        loss.backward()
        opt.step()
        with th.no_grad():
            out = {
                "logits": logits.detach().cpu().numpy(),
                "loss": np.array(float(loss)),
                "hcell": h1["cell"].detach().cpu().numpy(),
                "hgene": h1["gene"].detach().cpu().numpy(),
            }
            for k, p in mp.items():
                out["delta_" + k] = (
                    p.detach().cpu().numpy()
                    - z[f"{tag}_p0_{k}"].reshape(p.shape))
            return out

    for tag, seed, nc, ng, per, nf, H, C, sim, heads in CASES:
        X = z[f"{tag}_X"]
        y = z[f"{tag}_y"]
        w = z[f"{tag}_w"]
        edges = {name: (str(z[f"{tag}_edge_{name}_st"]),
                        str(z[f"{tag}_edge_{name}_dt"]),
                        z[f"{tag}_edge_{name}_src"],
                        z[f"{tag}_edge_{name}_dst"]) for name in rels}
        g = dgl.heterograph(
            {("cell", "express", "gene"): (edges["express"][2],
                                           edges["express"][3]),
             ("gene", "expressed_by", "cell"): (edges["expressed_by"][2],
                                                edges["expressed_by"][3]),
             ("cell", "self_loop_cell", "cell"): (edges["self_loop_cell"][2],
                                                  edges["self_loop_cell"][3]),
             ("cell", "similar_to", "cell"): (edges["similar_to"][2],
                                              edges["similar_to"][3]),
             ("gene", "self_loop_gene", "gene"): (edges["self_loop_gene"][2],
                                                  edges["self_loop_gene"][3])},
            num_nodes_dict={"cell": nc, "gene": ng})

        out32 = run_case(tag, g, X, y, w, nf, H, C, heads, th.float32)
        out64 = run_case(tag, g, X, y, w, nf, H, C, heads, th.float64)
        for k, v in out32.items():
            payload[f"{tag}_{k}"] = v
        for k, v in out64.items():
            payload[f"f64_{tag}_{k}"] = v
        print(f"torch {tag}: loss {float(out32['loss']):.6f} "
              f"(f64 {float(out64['loss']):.6f})")
    np.savez(out_path, **payload)
    print(f"torch: wrote {out_path}")


def _name_of(param, named):
    for n, p in named.items():
        if p is param:
            return n
    raise KeyError("parameter not found in named_parameters()")


# ---------------------------------------------------------------- compare
def rel(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    scale = np.abs(b).max()
    return float(np.abs(a - b).max() / (scale if scale > 0 else 1.0))


def side_compare(port_path, torch_path):
    p = np.load(port_path)
    t = np.load(torch_path)
    print(f"{'quantity':<34}{'port vs torch':>14}{'bar':>11}   verdict")
    bad = 0
    worst = (0.0, "")
    rows = 0
    for tag, *_ in CASES:
        keys = [("forward logits", f"{tag}_logits"),
                ("forward loss", f"{tag}_loss"),
                ("forward hidden cell", f"{tag}_hcell"),
                ("forward hidden gene", f"{tag}_hgene")]
        # every parameter delta, in the port's key order
        for k in sorted(n for n in t.files if n.startswith(f"{tag}_delta_")):
            keys.append(("step " + k[len(f"{tag}_delta_"):], k))
        for label, key in keys:
            if key not in p.files:
                print(f"  missing on port side: {key}")
                bad += 1
                continue
            err = rel(p[key], t[key])
            floor = rel(t[key], t["f64_" + key])
            bar = max(32.0 * floor, 2e-6)
            ok = err <= bar
            bad += not ok
            rows += 1
            ratio = err / bar
            if ratio > worst[0]:
                worst = (ratio, f"{tag} {label}")
            print(f"{tag + ' ' + label:<34}{err:>14.3e}{bar:>11.3e}"
                  f"   {'ok' if ok else 'FAIL'}"
                  f"   (torch f32 vs f64 {floor:.1e})")
    print(f"\n{rows} quantities; {len(CASES)} cases "
          f"({', '.join(c[0] for c in CASES)})")
    print(f"WORST OVERALL {worst[0]:.3g}x its bar  "
          f"{'PASS' if not bad else 'FAIL'}  ({worst[1]})")
    return 0 if not bad else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", choices=("port", "torch", "compare"),
                    required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--in", dest="inp")
    ap.add_argument("--b", help="the torch side's npz, for --side compare")
    args = ap.parse_args()
    if args.side == "port":
        side_port(args.out)
        return 0
    if args.side == "torch":
        side_torch(args.out, args.inp)
        return 0
    return side_compare(args.out, args.b)


if __name__ == "__main__":
    raise SystemExit(main())
