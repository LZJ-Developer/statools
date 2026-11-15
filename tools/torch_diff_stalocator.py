"""STALocator: torch's vendored GAN round against the wgpu port, from
identical weights, one full iteration.

``tests/check_stalocator.py`` compares the port to a float64 transcription of
the vendored text. This compares it to the upstream code itself: the vendored
``encoder``/``generator``/``discriminator`` classes, the ``Model.train``
integration branch (``model.py:194-263``) actually executed by torch, and the
vendored ``sliced_wasserstein_distance``/``trans_plan_b`` from ``train.py`` --
then the eight generator-side forwards, the nine loss terms, the two
discriminators' post-step parameters, every E/G parameter delta and the
transport plan.

One iteration, in ``model.py``'s order::

    z_A, z_B, x_AtoB, x_BtoA, x_Arecon, x_Brecon, z_AtoB, z_BtoA
    loss_D = loss_D_A + loss_D_B                (margin regime, j > 5)
    loss_D.backward(retain_graph=True); optimizer_D.step()
    loss_GAN re-forwarded against the *stepped* Ds
    optimizer_G.zero_grad()
    loss_G = 1*GAN + 20*cos + 10*AE + 10*LA + 5*SWD
    loss_G.backward(); optimizer_G.step()

The starting weights come from numpy: the port's ``RandomState`` seeds,
written by ``--side port`` and copied entry for entry into the upstream
modules by ``--side torch``. Both dtype runs start from those same float32
values, so the only difference left is the arithmetic.

Two vendored calls need their RNG pinned to be comparable: ``rand_projections``
draws the SWD projections from ``np.random`` (there is no way to pass them in).
The port accepts an explicit projection matrix, so both sides use the one the
port side wrote; ``rand_projections`` is rebound to return it and the rest of
``train.py``'s SWD (matmul, both sorts, squared differences, mean) runs
unmodified. The f64 run returns the same projection in double. The f64 run of
``trans_plan_b`` stays float32 for the cost and the two normalisations, because
the vendored function hardcodes ``.float()`` and ``torch.ones`` -- that is the
function, not a choice.

The bar is torch's own float32-versus-float64 gap for the same quantity
(``max(32 * gap, 2e-6)``), measured before the port's number is read.

    .venv/bin/python -m tools.torch_diff_stalocator --side port \\
        --out /tmp/sl_port.npz
    STALOCATOR_SRC=/path/to/STALocator torch-env/bin/python \\
        tools/torch_diff_stalocator.py --side torch --out /tmp/sl_torch.npz \\
        --in /tmp/sl_port.npz
    .venv/bin/python -m tools.torch_diff_stalocator --side compare \\
        --out /tmp/sl_port.npz --b /tmp/sl_torch.npz

``STALOCATOR_SRC`` is the project root containing the ``STALocator/`` package.

Sub-steps run on both sides: all eight E/G forwards, both discriminators on
both inputs, both GAN regimes' loss values, the +-5 margin, the post-step
re-forward, the five generator terms, the generator backward, both Adam steps,
and the transport plan. Not covered: the warm-up regime (``j <= 5``; the port
implements it and ``check_stalocator.py`` exercises it, but one iteration is
either warm-up or margin, and the margin regime is the steady state), the
localization phase (``E_s``/``D_s``, the ``else`` branch at ``model.py:270-282``),
``preprocess`` (HVG/PCA/coord scaling), and the minibatch sampler. The
``plan`` bookkeeping is compared but carries no gradient, as upstream mutates
a detached numpy array.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# The patched upstream copy sits in `spatia`'s `algorithms/packages`, beside
# this checkout; $STALOCATOR_SRC points elsewhere.
DEFAULT_SRC = os.path.abspath(os.path.join(
    ROOT, os.pardir, "spatia", "algorithms", "packages", "stalocator", "STALocator"))

# model.py's defaults for the integration network (the port's JointStep defaults)
N, D, L, K, SEED = 48, 20, 20, 500, 5
LAM = {"gan": 1.0, "cos": 20.0, "ae": 10.0, "la": 10.0, "swd": 5.0}
MLPS = ("EA", "EB", "GA", "GB")
DPARAMS = ("W1", "b1", "W2", "b2", "W3", "b3")


def inputs(seed=SEED):
    """The batch and the projection seed ``check_stalocator`` uses."""
    rng = np.random.RandomState(seed + 2)
    xA = (rng.normal(0.0, 1.0, (N, D)) * 5.0).astype(np.float32)
    xB = ((rng.normal(0.0, 1.0, (N, D)) * 1.3 + 0.4) * 5.0).astype(np.float32)
    w = rng.normal(size=(K, L))
    proj = (w / np.sqrt((w ** 2).sum(axis=1, keepdims=True))).astype(np.float32)
    return xA, xB, proj


# ------------------------------------------------------------------- port
def side_port(out_path):
    from statools.kernels.core import Device
    from statools.kernels.stalocator import JointStep

    xA, xB, proj = inputs()
    js = JointStep(Device(), N, d=D, L=L, seed=SEED, K=K, ot=True,
                   lamGAN=LAM["gan"], lamcos=LAM["cos"], lamAE=LAM["ae"],
                   lamLA=LAM["la"], lamSWD=LAM["swd"])
    js.set_inputs(xA, xB)
    got = js.step("mg", proj=proj)
    init = js.init()
    dinit = {"DA": js.DA.init, "DB": js.DB.init}
    post = js.params()
    dpost = {"DA": js.DA.params(), "DB": js.DB.params()}

    payload = {"xA": xA, "xB": xB, "proj": proj}
    for mod in MLPS:
        for k in init[mod]:
            payload[f"{mod}_init_{k}"] = init[mod][k]
            payload[f"{mod}_post_{k}"] = post[mod][k]
    for mod in ("DA", "DB"):
        for k in dinit[mod]:
            payload[f"{mod}_init_{k}"] = dinit[mod][k]
            payload[f"{mod}_post_{k}"] = dpost[mod][k]
    for nm in ("zA", "zB", "xAtoB", "xBtoA", "xArecon", "xBrecon",
               "zAtoB", "zBtoA"):
        payload["fwd_" + nm] = js.read(nm, (N, L if nm.startswith("z") else D))
    for nm in ("D_A", "D_B", "D", "GAN", "AE", "cos", "LA", "SWD", "G"):
        payload["loss_" + nm] = np.array(got[nm])
    payload["plan"] = js.plan()
    np.savez(out_path, **payload)
    print("port: " + "  ".join(f"{k}={v:.6f}" for k, v in got.items()))
    print(f"port: wrote {out_path}")


# ------------------------------------------------------------------ torch
def side_torch(out_path, in_path):
    src = os.environ.get("STALOCATOR_SRC", DEFAULT_SRC)
    if not os.path.isdir(os.path.join(src, "STALocator")):
        raise SystemExit(f"STALOCATOR_SRC={src!r} does not contain STALocator/")
    sys.path.insert(0, src)
    import STALocator.train as T
    import torch as th
    import torch.nn.functional as F
    from STALocator.networks import discriminator, encoder, generator

    z = np.load(in_path)
    xA, xB, proj = z["xA"], z["xB"], z["proj"]
    margin = 5.0

    def run(dtype):
        th.manual_seed(0)
        upname = {"W1": "W_1", "b1": "b_1", "W2": "W_2", "b2": "b_2",
                  "W3": "W_3", "b3": "b_3"}
        E = {"EA": encoder(D, L), "EB": encoder(D, L),
             "GA": generator(L, D), "GB": generator(L, D)}
        Dn = {"DA": discriminator(D), "DB": discriminator(D)}
        for m in list(E.values()) + list(Dn.values()):
            m.to(dtype)
        # starting weights: the port's numpy init, entry for entry
        for m, net in list(E.items()) + list(Dn.items()):
            p = dict(net.named_parameters())
            for k in ("W1", "b1", "W2", "b2") + (
                    ("W3", "b3") if m in Dn else ()):
                with th.no_grad():
                    p[upname[k]].copy_(th.as_tensor(
                        z[f"{m}_init_{k}"].reshape(
                            p[upname[k]].shape), dtype=dtype))
        for net in list(E.values()) + list(Dn.values()):
            net.train()
        E_A, E_B, G_A, G_B = E["EA"], E["EB"], E["GA"], E["GB"]
        D_A, D_B = Dn["DA"], Dn["DB"]
        optG = th.optim.Adam(
            list(E_A.parameters()) + list(E_B.parameters())
            + list(G_A.parameters()) + list(G_B.parameters()),
            lr=1e-3, weight_decay=0.0)
        optD = th.optim.Adam(list(D_A.parameters()) + list(D_B.parameters()),
                            lr=1e-3, weight_decay=0.0)

        X_A = th.as_tensor(xA, dtype=dtype)
        X_B = th.as_tensor(xB, dtype=dtype)

        # model.py:200-209, in the loop's own order
        z_A, z_B = E_A(X_A), E_B(X_B)
        x_AtoB, x_BtoA = G_B(z_A), G_A(z_B)
        x_Arecon, x_Brecon = G_A(z_A), G_B(z_B)
        z_AtoB, z_BtoA = E_B(x_AtoB), E_A(x_BtoA)

        # model.py:212-228, the post-warm-up branch
        optD.zero_grad()
        loss_D_A = (th.log(1 + th.exp(-th.clamp(D_A(X_A), -margin, margin)))
                    + th.log(1 + th.exp(th.clamp(D_A(x_BtoA), -margin,
                                                 margin)))).mean()
        loss_D_B = (th.log(1 + th.exp(-th.clamp(D_B(X_B), -margin, margin)))
                    + th.log(1 + th.exp(th.clamp(D_B(x_AtoB), -margin,
                                                 margin)))).mean()
        loss_D = loss_D_A + loss_D_B
        loss_D.backward(retain_graph=True)
        optD.step()

        # model.py:230-242
        loss_AE = (th.mean((x_Arecon - X_A) ** 2)
                   + th.mean((x_Brecon - X_B) ** 2))
        loss_cos = ((1 - th.sum(F.normalize(x_AtoB, p=2)
                               * F.normalize(X_A, p=2), 1)).mean()
                    + (1 - th.sum(F.normalize(x_BtoA, p=2)
                                  * F.normalize(X_B, p=2), 1)).mean())
        loss_LA = (th.mean((z_A - z_AtoB) ** 2)
                   + th.mean((z_B - z_BtoA) ** 2))
        orig = T.rand_projections
        T.rand_projections = lambda dim, num, device="cpu": th.as_tensor(
            proj, dtype=dtype)
        try:
            loss_SWD = T.sliced_wasserstein_distance(
                z_A, z_B, num_projections=K, device="cpu")
        finally:
            T.rand_projections = orig

        # model.py:251-258, against the *stepped* discriminators
        loss_GAN = (th.log(1 + th.exp(-th.clamp(D_A(x_BtoA), -margin, margin)))
                    + th.log(1 + th.exp(-th.clamp(D_B(x_AtoB), -margin,
                                                  margin)))).mean()

        # model.py:260-263
        optG.zero_grad()
        loss_G = (LAM["gan"] * loss_GAN + LAM["cos"] * loss_cos
                  + LAM["ae"] * loss_AE + LAM["la"] * loss_LA
                  + LAM["swd"] * loss_SWD)
        loss_G.backward()
        optG.step()

        with th.no_grad():
            out = {"fwd_" + nm: v.detach().cpu().numpy()
                   for nm, v in (("zA", z_A), ("zB", z_B),
                                 ("xAtoB", x_AtoB), ("xBtoA", x_BtoA),
                                 ("xArecon", x_Arecon), ("xBrecon", x_Brecon),
                                 ("zAtoB", z_AtoB), ("zBtoA", z_BtoA))}
            for nm, v in (("D_A", loss_D_A), ("D_B", loss_D_B),
                          ("D", loss_D), ("GAN", loss_GAN), ("AE", loss_AE),
                          ("cos", loss_cos), ("LA", loss_LA), ("SWD", loss_SWD),
                          ("G", loss_G)):
                out["loss_" + nm] = np.array(float(v))
            for m, net in E.items():
                p = dict(net.named_parameters())
                for k, name in (("W1", "W_1"), ("b1", "b_1"),
                                ("W2", "W_2"), ("b2", "b_2")):
                    out[f"{m}_post_{k}"] = p[name].detach().cpu().numpy()
            for m, net in Dn.items():
                p = dict(net.named_parameters())
                for k, name in (("W1", "W_1"), ("b1", "b_1"), ("W2", "W_2"),
                                ("b2", "b_2"), ("W3", "W_3"), ("b3", "b_3")):
                    out[f"{m}_post_{k}"] = p[name].detach().cpu().numpy()
            out["plan"] = T.trans_plan_b(z_A.detach(), z_B.detach(),
                                         metric="correlation", reg=0.1,
                                         numItermax=10).cpu().numpy()
        return out

    out32 = run(th.float32)
    out64 = run(th.float64)
    payload = dict(out32)
    payload.update({"f64_" + k: v for k, v in out64.items()})
    np.savez(out_path, **payload)
    print("torch: " + "  ".join(
        f"{k[5:]}={float(out32[k]):.6f}" for k in out32 if k.startswith("loss_")))
    print(f"torch: wrote {out_path}")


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
    rows = [("fwd " + nm, "fwd_" + nm) for nm in
            ("zA", "zB", "xAtoB", "xBtoA", "xArecon", "xBrecon", "zAtoB",
             "zBtoA")]
    rows += [("loss " + nm, "loss_" + nm) for nm in
             ("D_A", "D_B", "D", "GAN", "AE", "cos", "LA", "SWD", "G")]
    for mod in MLPS:
        rows += [(f"step {mod} {k}", f"{mod}_post_{k}")
                 for k in ("W1", "b1", "W2", "b2")]
    for mod in ("DA", "DB"):
        rows += [(f"step {mod} {k}", f"{mod}_post_{k}") for k in DPARAMS]
    rows.append(("OT plan", "plan"))

    bad = 0
    worst = (0.0, "")
    for label, key in rows:
        if "_post_" in key:
            # parameter delta: the optimiser's decision, not the two rounded
            # parameters (same convention as check_stamapper.py)
            init = p[key.replace("_post_", "_init_")]
            got = p[key] - init
            want = t[key] - init
            floor_q = t["f64_" + key] - init
        else:
            got, want = p[key], t[key]
            floor_q = t["f64_" + key]
        err = rel(got, want)
        floor = rel(want, floor_q)
        bar = max(32.0 * floor, 2e-6)
        ok = err <= bar
        bad += not ok
        ratio = err / bar
        if ratio > worst[0]:
            worst = (ratio, label)
        print(f"{label:<34}{err:>14.3e}{bar:>11.3e}   {'ok' if ok else 'FAIL'}"
              f"   (torch f32 vs f64 {floor:.1e})")
    print(f"\n{len(rows)} quantities")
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
