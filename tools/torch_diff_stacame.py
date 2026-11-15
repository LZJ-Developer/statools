"""Differential of stacame's joint step: the port against the vendored module.

Two processes, one npz handoff, because the two halves need different
interpreters -- the port needs the wgpu stack, the reference needs torch.

    <statools venv>/python tools/torch_diff_stacame.py port [tied|decoder]
    PYTHONPATH=/tmp/stacame_diff_pyg:<pkg> \\
        <torch venv>/python tools/torch_diff_stacame.py ref [tied|decoder]

Two layer shapes, because upstream has two: ``tied`` is `STACAME` (w4 = w1.T,
both models autoencoders), ``decoder`` is `STACAME_Decoder` (w4 free, the
reconstruction wider than the input). The second is what the joint phase
actually runs; the first is what the pretrain and the auxiliary model run.

Stage ``port`` writes ``/tmp/stacame_diff/in[_variant].npz`` (inputs, both models'
initial parameters, the discriminators') and ``out.npz`` (forward tensors,
term values, embedding gradients, parameter gradients). Stage ``ref`` loads
``in.npz``, runs ``STACAME.STACAME`` / ``STACAME.MultiClassDiscriminator``
from the vendored package with those exact parameters, and prints the
comparison against ``out.npz``.

``ref`` needs the vendored package importable as a package (its ``gat_conv``
imports are relative) plus ``torch_geometric``::

    mkdir -p /tmp/stacame_diff_pkg/vecm && cd /tmp/stacame_diff_pkg/vecm
    ln -s <spatia>/algorithms/packages/stacame/STACAME/STACAME/{STACAME,gat_conv}.py .
    : > __init__.py
    uv pip install --target /tmp/stacame_diff_pyg --no-deps torch_geometric xxhash
    PYTHONPATH=/tmp/stacame_diff_pyg:/tmp/stacame_diff_pkg <torch venv>/python \
        tools/torch_diff_stacame.py ref

Neither side is allowed to be the only definition: ``check_stacame_step``
compares the port against a numpy transcription, and a transcription can
repeat the port's misreading of the source. This compares it against the
source's own code.
"""
import os
import sys

import numpy as np

HERE = "/tmp/stacame_diff"
TERMS = ("mse", "gan", "z_mnn", "a_mnn", "mmd")


def inputs(variant="tied", n=64, Ga=8, L=5, seed=11):
    """``tied`` exercises the `STACAME` encoder; ``decoder`` the
    `STACAME_Decoder`, whose input width is its latent width and whose
    reconstruction is a wider matrix of its own."""
    rng = np.random.RandomState(seed)
    G = 12 if variant == "tied" else L
    x = rng.rand(n, G).astype(np.float32)
    aux = rng.rand(n, Ga).astype(np.float32)
    # a ring plus a few chords: every node has in-degree >= 1, as upstream's
    # graph does (`adj` carries self-loops), so no node is a zero-hub here
    src = (np.arange(n) + 1) % n
    dst = np.arange(n)
    extra = rng.randint(0, n, 8)
    src = np.concatenate([src, extra, np.arange(n)]).astype(np.int64)
    dst = np.concatenate([dst, (extra + 1) % n, np.arange(n)]).astype(np.int64)
    labels = np.array([0] * (n // 2) + [1] * (n - n // 2), np.uint32)
    half = n // 2
    T = 12
    mnn = (rng.randint(0, half, T).astype(np.int64),
           rng.randint(0, half, T).astype(np.int64),
           rng.randint(0, half, T).astype(np.int64))
    mmd_pairs = [(np.flatnonzero(labels == c)[:10].astype(np.int64),
                  np.flatnonzero(labels != c)[:10].astype(np.int64))
                 for c in (0, 1)]
    out = {"x": x, "aux": aux, "src": src, "dst": dst, "labels": labels,
           "mnn": mnn, "mmd_pairs": mmd_pairs, "n": n, "G": G, "Ga": Ga, "L": L}
    if variant == "decoder":
        out["tgt_x"] = rng.rand(n, 10).astype(np.float32)
    return out


def port(variant="tied"):
    from statools.kernels.stacame_step import JointStep

    d = inputs(variant)
    step = JointStep(d["x"], d["aux"], d["src"].astype(np.uint32),
                     d["dst"].astype(np.uint32), d["labels"], d["mnn"],
                     mmd_pairs=d["mmd_pairs"], H=8, Ha=4, L=d["L"], seed=7,
                     tri_beta=1.0, species_beta=0.0, mmd_beta=5.0,
                     gan_beta=10.0, gan_epoch=5, mmd_batch=10,
                     tgt_x=d.get("tgt_x"))
    step.step(update=False)
    dev = step.dev
    n, L = step.A.n, step.A.L
    out = {
        "z": dev.read("z", (n, L), step.A.b),
        "recA": dev.read("rec", (n, step.A.Gout), step.A.b),
        "zB": dev.read("z", (n, L), step.B.b),
        "recB": dev.read("rec", (n, step.B.Gout), step.B.b),
        "dzA": dev.read("dzA", (n, L)), "dzB": dev.read("dzB", (n, L)),
        "dzCA": dev.read("dzCA", (n, L)), "dzCB": dev.read("dzCB", (n, L)),
        "dzTA": dev.read("dzTA", (n, L)), "dzTB": dev.read("dzTB", (n, L)),
    }
    out.update({f"term_{k}": np.float64(v) for k, v in step.terms.items()})
    out["rec_mse"] = np.float64(step.stats()[0])
    for tag, ep in (("A", step.A), ("B", step.B)):
        for k, v in ep.grad.items():
            out[f"g{tag}_{k}"] = dev.read(k, ep.grad_shape()[k], ep.grad)
        for k, v in ep.pinit.items():
            out[f"p{tag}_{k}"] = v
    for tag, D in (("Dz", step.Dz), ("Da", step.Da)):
        for k, v in D.params().items():
            out[f"p{tag}_{k}"] = v
    os.makedirs(HERE, exist_ok=True)
    tag = "" if variant == "tied" else "_" + variant
    extra = {"pA_w4": out["pA_w4"]} if "pA_w4" in out else {}
    np.savez(f"{HERE}/in{tag}.npz", **{k: np.asarray(v) for k, v in d.items()
                                       if k != "mmd_pairs"},
             mmd_a0=d["mmd_pairs"][0][0], mmd_b0=d["mmd_pairs"][0][1],
             mmd_a1=d["mmd_pairs"][1][0], mmd_b1=d["mmd_pairs"][1][1],
             pA_w1=out["pA_w1"], pA_a1s=out["pA_a1s"], pA_a1d=out["pA_a1d"],
             pA_w2=out["pA_w2"], pB_w1=out["pB_w1"], pB_a1s=out["pB_a1s"],
             pB_a1d=out["pB_a1d"], pB_w2=out["pB_w2"],
             iDz_W1=step.Dz.init["W1"], iDz_b1=step.Dz.init["b1"],
             iDz_W3=step.Dz.init["W3"], iDz_b3=step.Dz.init["b3"],
             iDa_W1=step.Da.init["W1"], iDa_b1=step.Da.init["b1"],
             iDa_W3=step.Da.init["W3"], iDa_b3=step.Da.init["b3"], **extra)
    np.savez(f"{HERE}/out{tag}.npz", **{k: np.asarray(v) for k, v in out.items()})
    print(f"port: dzA|max| {np.abs(out['dzA']).max():.6f}  "
          f"rec_mse {out['rec_mse']:.6f}  terms "
          f"{ {k: round(float(v), 4) for k, v in step.terms.items()} }")


def ref(variant="tied"):
    import torch
    import torch.nn.functional as F
    from vecm.STACAME import STACAME as Enc
    from vecm.STACAME import MMDLoss, MultiClassDiscriminator
    from vecm.STACAME import STACAME_Decoder as Dec

    tag = "" if variant == "tied" else "_" + variant
    d = np.load(f"{HERE}/in{tag}.npz")
    o = np.load(f"{HERE}/out{tag}.npz")
    _n, G, Ga, L = int(d["n"]), int(d["G"]), int(d["Ga"]), int(d["L"])

    def enc(p, H, gin):
        m = Enc([gin, H, L])
        with torch.no_grad():
            m.conv1.lin_src.copy_(torch.tensor(d[f"p{p}_w1"]))
            m.conv1.att_src.copy_(torch.tensor(d[f"p{p}_a1s"]).view(1, 1, H))
            m.conv1.att_dst.copy_(torch.tensor(d[f"p{p}_a1d"]).view(1, 1, H))
            m.conv2.lin_src.copy_(torch.tensor(d[f"p{p}_w2"]))
        return m

    def disc(p):
        m = MultiClassDiscriminator(L, 2)
        with torch.no_grad():
            for k, a in (("W1", "W_1"), ("b1", "b_1"), ("W3", "W_3"),
                         ("b3", "b_3")):
                getattr(m, a).copy_(torch.tensor(d[f"i{p}_{k}"]))
        return m

    if variant == "decoder":
        A = Dec([int(d["tgt_x"].shape[1]), 8, L])
        with torch.no_grad():
            A.conv1.lin_src.copy_(torch.tensor(d["pA_w1"]))
            A.conv1.att_src.copy_(torch.tensor(d["pA_a1s"]).view(1, 1, 8))
            A.conv1.att_dst.copy_(torch.tensor(d["pA_a1d"]).view(1, 1, 8))
            A.conv2.lin_src.copy_(torch.tensor(d["pA_w2"]))
            A.conv4.lin_src.copy_(torch.tensor(d["pA_w4"]).T)
    else:
        A = enc("A", 8, G)
    B = enc("B", 4, Ga)
    Dz, Da = disc("Dz"), disc("Da")
    ei = torch.tensor(np.stack([d["src"], d["dst"]]))
    x = torch.tensor(d["x"])
    aux = torch.tensor(d["aux"])
    target = torch.tensor(d["tgt_x"]) if variant == "decoder" else x
    labels = torch.tensor(d["labels"].astype(np.int64))
    mnn = [torch.tensor(d["mnn"])[i] for i in range(3)]
    pairs = [(torch.tensor(d["mmd_a0"]), torch.tensor(d["mmd_b0"])),
             (torch.tensor(d["mmd_a1"]), torch.tensor(d["mmd_b1"]))]

    z, recA = A(x, ei)
    zB, recB = B(aux, ei)
    z.retain_grad()
    zB.retain_grad()

    def rows(tag, got, want):
        got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
        diff = np.abs(got - want).max()
        scale = max(np.abs(want).max(), 1e-9)
        print(f"  {tag:28s} max|diff| {diff:10.3e}   rel {diff / scale:8.2e}"
              f"   {'ok' if diff / scale < 2e-4 else 'DIFFERS'}")

    print("forward")
    rows("z", z.detach().numpy(), o["z"])
    rows("recA", recA.detach().numpy(), o["recA"])
    rows("zB", zB.detach().numpy(), o["zB"])
    rows("recB", recB.detach().numpy(), o["recB"])

    # ---- the discriminator's own gan_epoch steps, upstream's form: they
    # backward through the live z with retain_graph, so their gradient also
    # lands on the generators (STACAME_trainer.py:721-733)
    optD = torch.optim.Adam(list(Dz.parameters()), lr=1e-3, weight_decay=1e-3,
                            foreach=False)
    optDa = torch.optim.Adam(list(Da.parameters()), lr=1e-3, weight_decay=1e-3,
                             foreach=False)
    for _ in range(5):
        optD.zero_grad()
        F.cross_entropy(Dz(z), labels).backward(retain_graph=True)
        optD.step()
        optDa.zero_grad()
        F.cross_entropy(Da(zB), labels).backward(retain_graph=True)
        optDa.step()
    # what the discriminator left on the embedding, accumulated over its five
    # backwards -- the port calls this dzCA/dzCB
    dzCA = z.grad.numpy().copy()
    dzCB = zB.grad.numpy().copy()
    z.grad.zero_()
    zB.grad.zero_()

    # ---- the objective
    tri = torch.nn.TripletMarginLoss(margin=1.0, p=2, reduction="mean")
    xa, xp, xn = (z[m] for m in mnn)
    ztri = tri(xa, xp, xn)
    atri = tri(zB[mnn[0]], zB[mnn[1]], zB[mnn[2]])
    mmd_fn = MMDLoss()
    mmd = sum(mmd_fn(v[a], v[b]) for a, b in pairs for v in (z, zB))
    gan = -F.cross_entropy(Dz(z), labels) - F.cross_entropy(Da(zB), labels)
    mse = F.mse_loss(target, recA) + F.mse_loss(aux, recB)
    objective = 1.0 * (ztri + atri) + 5.0 * mmd + 10.0 * gan
    print("terms")
    for tag, got, want in (("gan", gan, o["term_gan"]),
                           ("z_mnn", ztri, o["term_z_mnn"]),
                           ("a_mnn", atri, o["term_a_mnn"]),
                           ("mmd", mmd, o["term_mmd"]),
                           ("mse (recon, unweighted)",
                            mse, o["rec_mse"])):
        g, w = float(got), float(np.asarray(want))
        print(f"  {tag:28s} port {w:12.6f}   torch {g:12.6f}   "
              f"diff {abs(g - w):9.2e}")
    rows("dzCA", dzCA, o["dzCA"])
    rows("dzCB", dzCB, o["dzCB"])
    for tag, D in (("Dz", Dz), ("Da", Da)):
        for k in ("W1", "b1", "W3", "b3"):
            rows(f"p{tag}_{k}", getattr(D, {"W1": "W_1", "b1": "b_1",
                                           "W3": "W_3", "b3": "b_3"}[k]
                                          ).detach().numpy(),
                 o[f"p{tag}_{k}"])

    # ---- the full backward the epoch runs. `autograd.grad` reads the
    # embedding gradient without touching the parameters, so the one
    # `loss.backward()` below leaves exactly upstream's accumulated gradient
    dzA = torch.autograd.grad(objective, z, retain_graph=True)[0].numpy()
    dzB_only = torch.autograd.grad(objective, zB, retain_graph=True)[0].numpy()
    print("embedding gradient of the objective, as the port sums it (dzA/dzB)")
    rows("dzA", dzA, o["dzA"])
    rows("dzB", dzB_only, o["dzB"])
    # dzTA is the port's *bookkeeping* sum -- dzA plus the discriminator steps'
    # backwards, i.e. the gradient upstream accumulates on the parameters
    # rather than on z. It has no single torch counterpart; the parameter
    # gradients below are what it is for, and they close.
    rec_dz = torch.autograd.grad(mse, z, retain_graph=True)[0].numpy()
    print(f"reconstruction-only dz, kept inside the port's backward: "
          f"max|.| {np.abs(rec_dz).max():.3e}")
    loss = mse + objective
    loss.backward()
    g = {k: p.grad for k, p in A.named_parameters() if p.grad is not None}
    print("parameters")
    rows("g_w1", g["conv1.lin_src"].numpy(), o["gA_g_w1"])
    rows("g_w2", g["conv2.lin_src"].numpy(), o["gA_g_w2"])
    rows("g_a1s", g["conv1.att_src"].numpy().reshape(8), o["gA_g_a1s"])
    rows("g_a1d", g["conv1.att_dst"].numpy().reshape(8), o["gA_g_a1d"])
    # the port keeps w3/w4 in their partner's storage layout
    rows("g_w3", g["conv3.lin_src"].numpy().T, o["gA_g_w3"])
    rows("g_w4", g["conv4.lin_src"].numpy().T, o["gA_g_w4"])
    gb = {k: p.grad for k, p in B.named_parameters()}
    rows("gB_w1", gb["conv1.lin_src"].numpy(), o["gB_g_w1"])
    rows("gB_w2", gb["conv2.lin_src"].numpy(), o["gB_g_w2"])


if __name__ == "__main__":
    {"port": port, "ref": ref}[sys.argv[1]](
    *([sys.argv[2]] if len(sys.argv) > 2 else []))
