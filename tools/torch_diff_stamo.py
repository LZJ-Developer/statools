"""STAMO: torch's own model, autograd and RMSprop against the port, one step.

`tests/check_stamo.py` compares the port to a float64 transcription of
`compute_losses` / `train_step`, and it derives the *parameter* gradients by
central differences of its own objective -- so the port's analytic backward is
the only analytic one under test there.  This supplies the other side: the
upstream code itself, `STAMOTrainer.train_step` (STAMO/models/stamo.py:495)
through `compute_losses` (:349), the layers in `models/sc.py` and the
distributions in `models/prob.py` / `num.py`, driven by torch's autograd, from
identical weights, for one whole step.

The step is the upstream one, phase for phase:

1. the full forward -- both `sc.STAGATE` encoders, both `sc.NBDataDecoder`s,
   the guidance graph's `sc.GraphEncoder`/`GraphDecoder` Bernoulli loss, the
   paired cosine and the spatial edge loss -- then the modality
   `sc.Discriminator`'s pass on the concatenated latents;
2. the discriminator's own RMSprop step on its adversarial loss
   (`lam_align * dsc`, stamo.py:506-508);
3. the generator's `gen_loss = vae_loss - lam_align * dsc_loss` (:476) computed
   by a second `compute_losses` call, i.e. on the discriminator *as it now
   stands*, and one RMSprop step of everything else (:509-511).

Identical weights, and identical *inputs*.  The port's step takes every draw as
an input (see its module docstring): the dropout masks, the reparameterisation
noise and the edge-loss pairs.  This test writes those arrays out of the port
and hands the same float32 arrays to torch -- fixed masks replace
`nn.Dropout`, a patched `Normal.rsample` returns `loc + std * eps`, and the
spatial edge loss is given the same positive and negative pairs instead of
letting PyG sample them.  So both sides start from the same `Parameter` values
(the port's initialisers, copied in) and see the same randomness, and nothing
but rounding separates them.  (`sc.STAGATE.forward` also permutes the positive
edges with `torch.randperm`; a permutation does not change their sum, and both
the float32 and the float64 run are seeded alike so their rounding agrees.)

What is compared: every term `compute_losses` returns (`dsc_loss` taken from
the generator pass, i.e. after the discriminator moved); the forward tensors
the port exposes (the batch-norm/dropout output `h`, both attention layers'
means `loc`, the posterior `std`, the sample `z`, `usamp`, the NB decoder's
softmax mixture and its mean, the loc layer's attention on the subgraph's
edges, the guidance vertex distribution and sample, the paired mean and the
discriminator's logits); every parameter gradient; the discriminator's gradient
from *its* step and from the generator's; the discriminator's parameters after
its step; and, after both RMSprop updates, every parameter and every parameter
*delta*.

What is shrunk, and what that leaves out.  The subgraph is the one the port's
own check uses: 5 anchors plus a 2-row neighbour ring per modality (M = 8, 7),
F = 5/4 features, R = 3/2, H = 4, L = 3, hd = 5, V = 6 guidance vertices, 9
edges.  All three phases, both modalities, both decoders and every gradient are
still exercised; what the size does not exercise is any numerical regime the
larger one would (no ill-conditioned batch norm, no saturated softmax).  Also
not covered: `u2c`/`sup_loss` and `normalize_u` (not ported, and off in the
tutorial), BatchNorm's running statistics (eval-only; training reads batch
statistics), the burn-in `anneal` noise (`align_burnin` is None here, so
upstream draws none), `anchor_pairs`/FGW (stage 2), and the collate -- every
array, including which spots are paired and which edges the spatial loss uses,
is handed in.

The bar is per quantity: `max(32 * torch's own float32-versus-float64 gap for
that quantity, 2e-6)` -- the backend's rounding, not a number chosen to pass.

Two interpreters, because no environment holds both stacks: the port needs
`wgpu` (python >= 3.11), upstream needs torch + torch_geometric.  They exchange
parameters, inputs and results as float32 in an `.npz`, so neither side sees
the other's arithmetic.

    port  python -m tools.torch_diff_stamo --side port    --out /tmp/m_port.npz
    torch python tools/torch_diff_stamo.py --side torch --out /tmp/m_torch.npz \\
              --in /tmp/m_port.npz
    port  python -m tools.torch_diff_stamo --side compare --out /tmp/m_port.npz \\
              --b /tmp/m_torch.npz

`STAMO_SRC` is the directory containing `STAMO/`; when unset, the vendored copy
under `.statools/src` is tried, then spatia's `algorithms/packages/stamo`.
"""
from __future__ import annotations

import argparse
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# $STAMO_SRC points at a copy elsewhere; by default the patched upstream sits
# in `spatia`'s `algorithms/packages`, beside this checkout.
SRC_CANDIDATES = tuple(s for s in (
    os.environ.get("STAMO_SRC"),
    os.path.abspath(os.path.join(
        ROOT, os.pardir, "spatia", "algorithms", "packages", "stamo", "STAMO")),
) if s)

# check_stamo's case: two modalities, an 8/7-row subgraph (5 anchors, the rest
# are the anchors' 1-hop neighbours), F/R/H/L kept tiny.  The phases are what
# is dear here, not the subgraph: this is the size the port's own check uses,
# and it is small enough that the step costs nothing on either side.
K, BATCH = 2, 5
M, F, R = (8, 7), (5, 4), (3, 2)
H, L, HD, V = 4, 3, 5, 6
E = 9
CFG = {"lam_data": 1.0, "lam_kl": 1.0, "lam_graph": 0.02, "lam_align": 0.05,
       "lam_cos": 0.02, "lam_gate_rec": 0.001, "lr": 2e-3, "alpha": 0.99,
       "eps": 1e-8}
DU = ("dW0", "db0", "dW1", "db1", "dW2", "db2")


# ------------------------------------------------------------------- case
def case(seed=7):
    """The arrays one step reads; check_stamo's conventions, numpy only."""
    rng = np.random.RandomState(seed)
    x = [rng.randint(0, 5, (BATCH, F[k])).astype(np.float32) for k in range(K)]
    rep = [rng.randn(M[k], R[k]).astype(np.float32) for k in range(K)]
    adj = []
    for k in range(K):
        a = np.zeros((M[k], M[k]), np.float32)
        np.fill_diagonal(a, 1.0)
        for i in range(M[k]):
            a[i, (i + 1) % M[k]] = 1.0
            if k == 0:            # modality 1 stays directed: a symmetric
                a[(i + 1) % M[k], i] = 1.0   # adjacency cannot tell the
        adj.append(a)            # attention's two axes apart
    # the spatial edge loss' pairs: `sc.STAGATE.forward`'s upper triangle of
    # nonzero(adj) as positives, and PyG's negative_sampling rule (as many as
    # positives, no self-loop, no existing undirected edge) as negatives
    sp = []
    for k in range(K):
        i, j = np.nonzero(adj[k])
        keep = i <= j
        pi, pj = i[keep], j[keep]
        known = {(int(a), int(b)) for a, b in zip(pi, pj)}
        known |= {(b, a) for a, b in known}
        ni, nj = [], []
        while len(ni) < pi.size:
            a, b = (int(v) for v in rng.randint(0, M[k], 2))
            if a == b or (a, b) in known:
                continue
            ni.append(a)
            nj.append(b)
        sp.append((np.concatenate([pi, np.array(ni, np.int64)]),
                   np.concatenate([pj, np.array(nj, np.int64)]),
                   np.concatenate([np.ones(pi.size), np.zeros(len(ni))
                                   ]).astype(np.float32)))
    src = rng.randint(0, V, E).astype(np.int64)
    dst = rng.randint(0, V, E).astype(np.int64)
    src[:V] = np.arange(V)       # every vertex must appear: the port infers V
    dst[:V] = (np.arange(V) + 1) % V   # from the edge list's largest index
    keep = src != dst
    src, dst = src[keep], dst[keep]
    idx = [rng.permutation(V)[:F[k]].astype(np.uint32) for k in range(K)]
    pmsk = np.ones((BATCH, K), np.float32)
    pmsk[0, 1] = 0.0             # one unpaired spot: the cosine selects rows
    d = {
        "x": x, "rep": rep, "adj": adj, "sp": sp, "idx": idx, "pmsk": pmsk,
        "guidance": (src, dst, rng.rand(src.size).astype(np.float32),
                     rng.choice([-1.0, 1.0], src.size).astype(np.float32),
                     (rng.rand(src.size) < 0.5).astype(np.float32)),
        "eps": [rng.randn(M[k], L).astype(np.float32) for k in range(K)],
        "dm": [(rng.rand(M[k], H) < 0.8).astype(np.float32) / 0.8
               for k in range(K)],
        "geps": rng.randn(V, L).astype(np.float32),
        "dum": [(rng.rand(K * BATCH, HD) < 0.8).astype(np.float32) / 0.8
                for _ in range(2)],
    }
    return d, init_params(d, seed=seed + 4)


def init_params(d, seed=11):
    """The port's initialisers, so both sides start from one set of weights."""
    rng = np.random.RandomState(seed)
    p = {}
    for k in range(K):
        for nm, shp, sc in (("W0", (R[k], H), .5), ("a10", (H, 1), .3),
                            ("a20", (H, 1), .3), ("Wl", (H, L), .5),
                            ("a1l", (L, 1), .3), ("a2l", (L, 1), .3),
                            ("Ws", (H, L), .5), ("a1s", (L, 1), .3),
                            ("a2s", (L, 1), .3), ("scale", (F[k],), .5),
                            ("bias", (F[k],), .5), ("lth", (F[k],), .7),
                            ("bng", (H,), .1), ("bnb", (H,), .1)):
            v = rng.randn(*shp) * sc
            p[f"k{k}_{nm}"] = (v + (1.0 if nm == "bng" else 0.0)
                               ).astype(np.float32)
    p["vrepr"] = (rng.randn(V, L) * .5).astype(np.float32)
    p["gWl"] = (rng.randn(L, L) * .5).astype(np.float32)
    p["gbl"] = (rng.randn(L) * .3).astype(np.float32)
    p["gWs"] = (rng.randn(L, L) * .5).astype(np.float32)
    p["gbs"] = (rng.randn(L) * .3).astype(np.float32)
    p["dW0"] = (rng.randn(L, HD) * .5).astype(np.float32)
    p["db0"] = (rng.randn(HD) * .2).astype(np.float32)
    p["dW1"] = (rng.randn(HD, HD) * .3).astype(np.float32)
    p["db1"] = (rng.randn(HD) * .2).astype(np.float32)
    p["dW2"] = (rng.randn(HD, K) * .3).astype(np.float32)
    p["db2"] = (rng.randn(K) * .2).astype(np.float32)
    return p


# ------------------------------------------------------------------- port
def side_port(out_path, seed=7):
    from statools.kernels.stamo import Step

    d, params = case(seed)
    st = Step(d["x"], d["rep"], d["adj"], d["pmsk"], d["guidance"], d["idx"],
              H=H, L=L, hd=HD, seed=3, sp_edges=d["sp"], init=params)
    # the resident draws are inputs: the torch side reads these same arrays
    writes = [("du_dm0", d["dum"][0]), ("du_dm1", d["dum"][1]),
              ("gd_eps", d["geps"])]
    for k in range(K):
        writes += [(f"k{k}_eps", d["eps"][k]), (f"k{k}_dm", d["dm"][k])]
    for nm, arr in writes:
        st.dev.queue.write_buffer(st.named[nm], 0,
                                  np.ascontiguousarray(arr).tobytes())
    st.inp[:] = [{"eps": d["eps"][k], "dm": d["dm"][k]} for k in range(K)]
    st.du_mask = d["dum"]
    st.ginp = {"eps": d["geps"]}

    before = st.params()
    st.forward()
    t1, fw = st.terms(), st.forward_tensors()
    st.dsc_step()
    dug, dupa = st.grads(), st.params()
    st.backward()
    g, after = st.grads(), st.params()
    t2 = st.terms()

    # witness: the backward rewrote the discriminator's loss and nothing the
    # forward had already reported
    drift = max(abs(t2[n] - t1[n]) for n in t1
                if n not in ("dsc_loss", "vae_loss", "gen_loss"))
    print(f"port: backward moved no forward term (max drift {drift:.1e}); "
          f"discriminator loss {t1['dsc_loss']:.6f} -> {t2['dsc_loss']:.6f}")

    q = {}
    for n in t1:
        # `vae_recon` and the per-modality edge losses are the port's own
        # bookkeeping: `compute_losses` returns neither
        if n in ("dsc_loss", "vae_loss", "gen_loss", "vae_recon") \
                or re.match(r"^gate_rec\d$", n):
            continue
        q["term." + n] = np.asarray(t1[n], np.float32)
    # `dsc_loss` (and so `gen_loss`) must be the one the *stepped*
    # discriminator gives: that is the loss the generator was handed
    for n in ("dsc_loss", "vae_loss", "gen_loss"):
        q["term." + n] = np.asarray(t2[n], np.float32)
    for n, a in fw.items():
        q["fwd." + n] = np.asarray(a, np.float32)
    # the port's `fwd.mu{k}` buffer is `sc.NBDataDecoder`'s softmax mixture,
    # not the mean; the mean is the mixture times `l = x.sum(1)` and is
    # compared too (both at the port's (F, batch) orientation)
    for k in range(K):
        mix = q[f"fwd.mu{k}"]
        lv = st.dev.read(f"k{k}_lv", (BATCH,))
        q[f"fwd.mix{k}"] = mix
        q[f"fwd.mu{k}"] = np.asarray(mix * lv[None, :], np.float32)
    for n in st.vae_names:
        q["grad." + n] = np.asarray(g[n], np.float32)
    for n in st.du_names:
        q["gengrad." + n] = np.asarray(g[n], np.float32)
        q["dugrad." + n] = np.asarray(dug[n], np.float32)
        q["duparam." + n] = np.asarray(dupa[n], np.float32)
    for n in st.p:
        q["param." + n] = np.asarray(after[n], np.float32)
        q["delta." + n] = np.asarray(after[n] - before[n], np.float32)

    src, dst, norm, sign, y = d["guidance"]
    inp = {"K": np.array(K), "batch": np.array(BATCH), "H": np.array(H),
           "L": np.array(L), "hd": np.array(HD), "V": np.array(V),
           "F": np.array(F), "R": np.array(R), "pmsk": d["pmsk"],
           "g_src": src, "g_dst": dst, "g_norm": norm, "g_sign": sign,
           "g_y": y, "geps": d["geps"], "dum0": d["dum"][0],
           "dum1": d["dum"][1]}
    for k in range(K):
        inp[f"x{k}"] = d["x"][k]
        inp[f"rep{k}"] = d["rep"][k]
        inp[f"adj{k}"] = d["adj"][k]
        inp[f"idx{k}"] = d["idx"][k]
        inp[f"eps{k}"] = d["eps"][k]
        inp[f"dm{k}"] = d["dm"][k]
        inp[f"sp{k}_src"], inp[f"sp{k}_dst"], inp[f"sp{k}_y"] = d["sp"][k]
    for n, a in params.items():
        inp["p0_" + n] = a
    np.savez(out_path, **{f"in_{n}": v for n, v in inp.items()}, **q)
    print(f"port: {len(q)} quantities, wrote {out_path}")


# ------------------------------------------------------------------ torch
def side_torch(out_path, in_path):
    src = os.environ.get("STAMO_SRC") or next(
        (s for s in SRC_CANDIDATES if os.path.isdir(os.path.join(s, "STAMO"))),
        None)
    if not src:
        raise SystemExit("set STAMO_SRC to the directory containing STAMO/")
    sys.path.insert(0, src)
    import torch
    import torch.distributions as D
    import torch.nn.functional as F
    from STAMO.utils import config
    config.CPU_ONLY = True       # one device; the port has no CUDA path
    from STAMO.models import sc
    from STAMO.models import stamo as M

    z = np.load(in_path)
    K_ = int(z["in_K"])
    B = int(z["in_batch"])
    H_, L_, HD_, V_ = (int(z["in_H"]), int(z["in_L"]), int(z["in_hd"]),
                       int(z["in_V"]))
    F_, R_ = list(z["in_F"]), list(z["in_R"])
    keys = [f"k{k}" for k in range(K_)]
    idx = {keys[i]: torch.as_tensor(z[f"in_idx{i}"], dtype=torch.long)
           for i in range(K_)}
    sp_neg = [np.stack([z[f"in_sp{k}_src"][z[f"in_sp{k}_y"] <= 0.5],
                        z[f"in_sp{k}_dst"][z[f"in_sp{k}_y"] <= 0.5]])
              .astype(np.int64) for k in range(K_)]
    m_rows = [int(z[f"in_adj{k}"].shape[0]) for k in range(K_)]

    # `sc.STAGATE.forward` samples the spatial edge loss' negatives with PyG's
    # `negative_sampling`; the port is handed its pairs, so the same pairs are
    # handed here.  `compute_losses` encodes modality k in order, once each.
    calls = {"i": 0}

    def _negative_sampling(pos_edge_index, num_nodes=None, **kw):
        i = calls["i"] % K_
        calls["i"] += 1
        if int(num_nodes) != m_rows[i]:
            raise RuntimeError(f"negative_sampling for {num_nodes} vertices "
                               f"while modality {i} has {m_rows[i]}")
        return torch.as_tensor(sp_neg[i], dtype=torch.long)

    sc.negative_sampling = _negative_sampling

    class FixedMask(torch.nn.Module):
        """`nn.Dropout(p)` in training mode, with the mask passed in."""

        def __init__(self, mask, name):
            super().__init__()
            self.register_buffer("mask", torch.as_tensor(np.asarray(mask)))
            self.name = name

        def forward(self, x):
            if tuple(x.shape) != tuple(self.mask.shape):
                raise RuntimeError(f"{self.name}: mask {tuple(self.mask.shape)}"
                                   f" for input {tuple(x.shape)}")
            return x * self.mask.to(x.dtype)

    # the reparameterisation noise, drawn by the caller, as upstream would
    # have drawn it from its ambient generator.  `sc.STAGATE` and
    # `sc.GraphEncoder` each call `rsample` once per pass, so a pre-hook names
    # the draw and the same array is used in every pass -- which is the port's
    # one resident set of noise.
    state = {"draws": {}, "cur": None}
    eps_of = {("mod", k): z[f"in_eps{k}"] for k in range(K_)}
    eps_of[("graph", 0)] = z["in_geps"]

    def _rsample(self, sample_shape=None):
        cur = state["cur"]
        if cur is None:
            raise RuntimeError("rsample outside a named module")
        state["cur"] = None
        eps = torch.as_tensor(eps_of[cur], dtype=self.loc.dtype)
        if tuple(eps.shape) != tuple(self.loc.shape):
            raise RuntimeError(f"{cur}: eps {tuple(eps.shape)} for loc "
                               f"{tuple(self.loc.shape)}")
        out = self.loc + self.stddev * eps
        if cur not in state["draws"]:     # the first pass that runs
            state["draws"][cur] = (self.loc.detach().clone(),
                                   self.stddev.detach().clone(),
                                   out.detach().clone())
        return out

    D.Normal.rsample = _rsample

    def build(dtype):
        """A fresh net and trainer at the port's weights, in `dtype`."""
        torch.manual_seed(0)      # only the positive-edge permutation draws
        net = M.STAMO(
            g2v=sc.GraphEncoder(V_, L_), v2g=sc.GraphDecoder(),
            x2u={k: sc.STAGATE([R_[i], H_, L_]) for i, k in enumerate(keys)},
            u2x={k: sc.NBDataDecoder(F_[i]) for i, k in enumerate(keys)},
            idx=dict(idx),
            du=sc.Discriminator(L_, K_, n_batches=0, h_depth=2, h_dim=HD_,
                                dropout=0.2),
            prior=sc.Prior(), atten_cross=None)
        net.to(dtype)
        for k in keys:
            bn = net.x2u[k].bn_0
            bn.running_mean.zero_()       # eval-only; training reads the batch
            bn.running_var.fill_(1.0)     # statistics, which is what is compared
            bn.num_batches_tracked.zero_()
        for ki, k in enumerate(keys):
            net.x2u[k].dropout_0 = FixedMask(z[f"in_dm{ki}"], "dropout_0")
        net.du[2] = FixedMask(z["in_dum0"], "du dropout_0")   # same order as
        net.du[5] = FixedMask(z["in_dum1"], "du dropout_1")   # `params_of`
        return net, M.STAMOTrainer(
            net, lam_data=CFG["lam_data"], lam_kl=CFG["lam_kl"],
            lam_graph=CFG["lam_graph"], lam_align=CFG["lam_align"],
            lam_sup=0.02, lam_joint_cross=0.02, lam_real_cross=0.02,
            lam_cos=CFG["lam_cos"], lam_gate_rec=CFG["lam_gate_rec"],
            normalize_u=False, modality_weight={k: 1.0 for k in keys},
            optim="RMSprop", lr=CFG["lr"])

    def params_of(net):
        """Port parameter name -> the torch Parameter holding it."""
        p = {}
        for ki, k in enumerate(keys):
            m = net.x2u[k]
            p[f"k{ki}_W0"] = m.conv_0.W
            p[f"k{ki}_a10"] = m.conv_0.a_1
            p[f"k{ki}_a20"] = m.conv_0.a_2
            p[f"k{ki}_bng"] = m.bn_0.weight
            p[f"k{ki}_bnb"] = m.bn_0.bias
            p[f"k{ki}_Wl"] = m.loc.W
            p[f"k{ki}_a1l"] = m.loc.a_1
            p[f"k{ki}_a2l"] = m.loc.a_2
            p[f"k{ki}_Ws"] = m.std_lin.W
            p[f"k{ki}_a1s"] = m.std_lin.a_1
            p[f"k{ki}_a2s"] = m.std_lin.a_2
            p[f"k{ki}_scale"] = net.u2x[k].scale_lin   # (1, F) <- (F,)
            p[f"k{ki}_bias"] = net.u2x[k].bias
            p[f"k{ki}_lth"] = net.u2x[k].log_theta
        p["vrepr"] = net.g2v.vrepr
        p["gWl"] = net.g2v.loc.weight
        p["gbl"] = net.g2v.loc.bias
        p["gWs"] = net.g2v.std_lin.weight
        p["gbs"] = net.g2v.std_lin.bias
        # OrderedDict: linear_0, act_0, dropout_0, linear_1, act_1, dropout_1,
        # pred (sc.py:730-743)
        p["dW0"], p["db0"] = net.du[0].weight, net.du[0].bias
        p["dW1"], p["db1"] = net.du[3].weight, net.du[3].bias
        p["dW2"], p["db2"] = net.du[6].weight, net.du[6].bias
        return p

    # The port stores a weight as (in, out); `nn.Linear` stores (out, in) and
    # applies it transposed.  `GraphAttentionLayer.W`/`a_1`/`a_2` are raw
    # Parameters applied as `X @ W` (sc.py:94), so those are not transposed.
    MAP_T = {"gWl", "gWs", "dW0", "dW1", "dW2"}
    # `sc.NBDataDecoder` is built with n_batches=1, so three parameters keep
    # a leading batch axis the port's (F,) arrays do not have
    MAP_FLAT = {f"k{k}_{n}" for k in range(K_)
                for n in ("scale", "bias", "lth")}

    def to_port(n, t):
        """A torch tensor read back in the port's (in, out) convention."""
        a = t.detach().cpu().numpy()
        if n in MAP_FLAT:
            a = a.reshape(-1)
        return a.T if n in MAP_T else a

    def run(dtype):
        state["draws"].clear()
        state["cur"] = None
        net, tr = build(dtype)
        # the guidance graph lives on the trainer (set by `fit` upstream)
        tr.eidx = torch.as_tensor(np.stack([z["in_g_src"], z["in_g_dst"]]),
                                  dtype=torch.long)
        tr.enorm = torch.as_tensor(z["in_g_norm"], dtype=dtype)
        tr.esgn = torch.as_tensor(z["in_g_sign"], dtype=dtype)
        pp = params_of(net)
        missing = [n for n in pp if f"in_p0_{n}" not in z.files]
        if missing:
            raise RuntimeError(f"the port has no {missing}")
        with torch.no_grad():
            for n, prm in pp.items():
                a = np.asarray(z["in_p0_" + n])
                if n in MAP_T:
                    a = a.T
                if (prm.ndim == 2 and prm.shape[0] == 1
                        and a.shape == tuple(prm.shape[1:])):
                    a = a.reshape(tuple(prm.shape))   # (1, F) batch-indexed
                if tuple(a.shape) != tuple(prm.shape):
                    raise RuntimeError(f"{n}: port {a.shape} vs torch "
                                       f"{tuple(prm.shape)}")
                prm.copy_(torch.as_tensor(a, dtype=dtype))
        init = {n: prm.detach().clone() for n, prm in pp.items()}

        # -- the forward tensors the port exposes, read where upstream makes
        # them.  Only the first firing is kept: the dsc-only and the generator
        # pass run on the same encoder weights and the same resident masks.
        cap = {}

        def grab(name):
            def f(mod, inp, out):
                if name not in cap:
                    cap[name] = out.detach().clone()
            return f

        for ki, k in enumerate(keys):
            m = net.x2u[k]
            m.register_forward_pre_hook(
                lambda mod, inp, ki=ki: state.__setitem__("cur", ("mod", ki)))
            m.dropout_0.register_forward_hook(grab(f"h{ki}"))

            def loc_hook(mod, inp, out, ki=ki):
                if f"loc{ki}" not in cap:
                    cap[f"loc{ki}"] = out.detach().clone()
                    # propagate() keeps alpha *before* the sigmoid (sc.py:106)
                    cap[f"alpha{ki}"] = mod.attentions.detach().clone()
            m.loc.register_forward_hook(loc_hook)

            def u2x_hook(mod, inp, out, ki=ki):
                # The decoder returns the NB distribution, so both the mixture
                # (its softmax) and the mean are re-derived from the inputs
                # with the two lines of sc.py:618-624, at the module's current
                # weights.  The port's `fwd.mu{k}` buffer holds the mixture --
                # check_stamo's "mu" is this same softmax -- and the mean is
                # also compared.
                if f"mix{ki}" in cap:
                    return
                u_, v_, b_, l_ = inp
                mix = F.softmax(F.softplus(mod.scale_lin[b_]) * (u_ @ v_.t())
                                + mod.bias[b_], dim=1)
                cap[f"mix{ki}"] = mix.detach().clone()
                cap[f"mu{ki}"] = (mix * l_).detach().clone()
            net.u2x[k].register_forward_hook(u2x_hook)

        def g2v_hook(mod, inp, out):
            if "v_loc" not in cap:
                cap["v_loc"] = out.loc.detach().clone()
                cap["v_std"] = out.stddev.detach().clone()
        net.g2v.register_forward_hook(g2v_hook)
        net.g2v.register_forward_pre_hook(
            lambda mod, inp: state.__setitem__("cur", ("graph", 0)))
        net.du.register_forward_hook(grab("du_logits"))

        def T(a, dtype=dtype):
            return torch.as_tensor(np.asarray(a), dtype=dtype)

        adj = [T(z[f"in_adj{ki}"]) for ki in range(K_)]
        data = ([T(z[f"in_x{k}"]) for k in range(K_)]
                + [T(z[f"in_rep{k}"]) for k in range(K_)]
                + [torch.zeros(B, dtype=torch.long) for _ in range(K_)]
                + [torch.zeros(B, dtype=torch.long) for _ in range(K_)]
                + [torch.ones(B, dtype=dtype) for _ in range(K_)]
                + adj + list(adj)
                + [torch.as_tensor(z["in_pmsk"] > 0.5),   # bool, as upstream
                   torch.as_tensor(np.stack([z["in_g_src"], z["in_g_dst"]]),
                                   dtype=torch.long),
                   T(z["in_g_y"]), T(z["in_g_sign"])])
        # `train_step` reads `engine.state.epoch` only for the burn-in anneal,
        # which `align_burnin = None` turns off, so a stub engine is enough
        eng = type("Engine", (), {"state": type("State", (), {"epoch": 1})()})()

        # The discriminator's own-step gradient is gone by the time train_step
        # returns (its zero_grad sits between the two backwards), so take it
        # from the same weights first: same forward, no optimizer step.
        net.zero_grad(set_to_none=True)
        tr.compute_losses(tr.format_data(data), 1,
                          dsc_only=True)["dsc_loss"].backward()
        du_grads = {n: pp[n].grad.detach().clone() for n in DU}
        net.zero_grad(set_to_none=True)

        losses = tr.train_step(eng, data)

        q = {}
        for name, val in losses.items():
            m = re.match(r"^x_(k\d)_(nll|kl|elbo)$", name)
            if m:                # the port names a modality "k0" -> "0"
                name = f"x{keys.index(m.group(1))}_{m.group(2)}"
            q["term." + name] = np.asarray(val.detach().cpu().numpy())
        for ki in range(K_):
            _, std_, zsamp = state["draws"][("mod", ki)]
            q[f"fwd.h{ki}"] = cap[f"h{ki}"].cpu().numpy()
            q[f"fwd.loc{ki}"] = cap[f"loc{ki}"].cpu().numpy()
            q[f"fwd.std{ki}"] = std_.cpu().numpy()
            q[f"fwd.z{ki}"] = zsamp.cpu().numpy()
            q[f"fwd.usamp{ki}"] = zsamp[:B].cpu().numpy()
            q[f"fwd.mix{ki}"] = cap[f"mix{ki}"].t().cpu().numpy()  # (F, batch)
            q[f"fwd.mu{ki}"] = cap[f"mu{ki}"].t().cpu().numpy()    # (F, batch)
            # the loc layer's attention, on the subgraph's edges, sorted by
            # destination -- the order core.Graph hands the port
            sig = torch.sigmoid(cap[f"alpha{ki}"])
            att = torch.softmax(torch.where(adj[ki] > 0, sig,
                                            torch.full_like(sig, -9e15)), 1)
            ii, jj = np.nonzero(z[f"in_adj{ki}"])
            pd = np.argsort(ii, kind="stable")
            q[f"fwd.att{ki}"] = att.cpu().numpy()[ii[pd], jj[pd]]
        v_loc, v_std, vsamp = state["draws"][("graph", 0)]
        q["fwd.v_loc"] = v_loc.cpu().numpy()
        q["fwd.v_std"] = v_std.cpu().numpy()
        q["fwd.v"] = vsamp.cpu().numpy()
        pm = T(z["in_pmsk"])
        us = torch.stack([state["draws"][("mod", ki)][2][:B]
                          for ki in range(K_)])
        q["fwd.cos_mean"] = ((us * pm.t().unsqueeze(2)).sum(0)
                             / pm.sum(1, keepdim=True)).cpu().numpy()
        q["fwd.du_logits"] = cap["du_logits"].cpu().numpy()

        for n, prm in pp.items():
            gdt = prm.grad
            if gdt is None:
                gdt = torch.zeros_like(prm)
            pre = "gengrad." if n in DU else "grad."
            q[pre + n] = to_port(n, gdt)
            q["param." + n] = to_port(n, prm)
            q["delta." + n] = to_port(n, prm.detach() - init[n])
        for n in DU:
            q["dugrad." + n] = to_port(n, du_grads[n])
            # the generator's step does not touch the discriminator, so this
            # is it after its own RMSprop update
            q["duparam." + n] = to_port(n, pp[n])
        return q

    out32 = run(torch.float32)
    out64 = run(torch.float64)
    np.savez(out_path, **out32, **{f"f64_{k}": v for k, v in out64.items()})
    print(f"torch: {len(out32)} quantities; vae_loss "
          f"{float(out32['term.vae_loss']):.6f} "
          f"(f64 {float(out64['term.vae_loss']):.6f}), gen_loss "
          f"{float(out32['term.gen_loss']):.6f}")


# ---------------------------------------------------------------- compare
ORDER = ("term.", "fwd.", "grad.", "gengrad.", "dugrad.", "duparam.",
         "delta.", "param.")


def rel(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape {a.shape} vs {b.shape}")
    scale = np.abs(b).max()
    return float(np.abs(a - b).max() / (scale if scale > 0 else 1.0))


def side_compare(port_path, torch_path):
    p = np.load(port_path)
    t = np.load(torch_path)
    keys = [k for k in p.files if not k.startswith("in_")]
    keys.sort(key=lambda k: (ORDER.index(k.split(".")[0] + "."), k))
    print(f"{'quantity':<22}{'port vs torch':>14}{'bar':>11}{'ratio':>9}"
          f"   verdict  (torch f32 vs f64)")
    bad, worst = 0, (0.0, "")
    group = None
    for k in keys:
        g = k.split(".")[0]
        if g != group:
            group = g
            print(f"- {g}")
        err = rel(p[k], t[k])
        # torch's own f32-vs-f64 disagreement for this quantity, times 32
        floor = rel(t[k], t["f64_" + k])
        bar = max(32.0 * floor, 2e-6)
        ok = err <= bar
        bad += not ok
        ratio = err / bar
        if ratio > worst[0]:
            worst = (ratio, k)
        print(f"{k:<22}{err:>14.3e}{bar:>11.3e}{ratio:>9.2f}"
              f"   {'ok' if ok else 'FAIL'}   ({floor:.1e})")
    print(f"\n{len(keys)} quantities, {bad} over the bar")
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
    ap.add_argument("--seed", type=int, default=7,
                    help="the port side's data draw; one seed is one anecdote")
    args = ap.parse_args()
    if args.side == "port":
        side_port(args.out, args.seed)
        return 0
    if args.side == "torch":
        side_torch(args.out, args.inp)
        return 0
    return side_compare(args.out, args.b)


if __name__ == "__main__":
    raise SystemExit(main())
