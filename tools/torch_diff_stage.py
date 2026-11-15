"""stage: the vendored torch model against the port, from identical weights.

`tests/check_stage.py` compares the port to a float64 transcription of the
formulae. This compares it to the upstream code itself -- the vendored
`Encoder`, `Decoder`, `loss1`, `loss2` and `sliced_wasserstein_distance` -- on
the same batch, one Adam step each, and then compares the latent, the
reconstruction and every parameter delta.

Both sides start from identical float32 bytes: the port writes its initial
parameters (and the batch, the coordinates and the projection matrix) into the
`.npz`, and the torch side copies those exact arrays into the vendored
`nn.Linear` / `nn.BatchNorm1d` parameters. The port's initialiser, not torch's
uniform draw, is the common starting point.

Two things are pinned so the step is comparable:

* the projection matrix. Upstream's `_sliced_wasserstein_distance` calls
  `rand_projections`, which draws from numpy's ambient RNG; the torch side
  checks that ``np.random.seed(11); rand_projections(2, 1000)`` reproduces the
  port's matrix byte for byte, then feeds that same matrix to the vendored
  function (in float64 for the f64 run). The port draws it with
  ``Stage.proj(RandomState(11))``, which is the same draw;
* the learning-rate schedule. Upstream's `StepLR(step_size=500, gamma=1)`
  cannot change the rate in one step, so both sides use the base lr (1e-3).

The optimizer is upstream's pair of Adam optimisers (encoder and decoder
separately, no weight decay), which is the same as one Adam over all
parameters at step 1 because every parameter belongs to exactly one of them
and every moment estimate starts at zero.

The bar is torch's own float32-versus-float64 gap for the same quantity, times
32, with a 2e-6 floor. The two head layers (`e4`/`d4`, encoder/decoder output)
have no batch norm upstream; the port still carries unused gamma/beta buffers
there, whose delta must stay exactly zero, so they are compared against a zero
delta.

    python tools/torch_diff_stage.py --side port --out /tmp/g_port.npz
    STAGE_SRC=/path/to/stage/STAGE torch-env/bin/python tools/torch_diff_stage.py \\
        --side torch --out /tmp/g_torch.npz --in /tmp/g_port.npz
    python tools/torch_diff_stage.py --side compare --out /tmp/g_port.npz \\
        --b /tmp/g_torch.npz

STAGE_SRC is the directory containing `STAGE/`.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# the same batch check_stage.py uses, but with 300 genes so one full run stays
# quick: 440 is deliberately not a power of two, so the padded sort branch of
# the sliced-Wasserstein term is exercised
B, G, XD, K, SEED, PROJ_SEED = 440, 300, 2, 1000, 3, 11

# (port tag, encoder/decoder attribute for Linear, attribute for BatchNorm)
ENC = [("e0", "fc1", "fc1_bn"), ("e1", "fc2", "fc2_bn"),
       ("e2", "fc3", "fc3_bn"), ("e3", "fc4", "fc4_bn"),
       ("e4", "fc5", None)]
DEC = [("d0", "fc6", "fc6_bn"), ("d1", "fc7", "fc7_bn"),
       ("d2", "fc8", "fc8_bn"), ("d3", "fc9", "fc9_bn"),
       ("d4", "fc10", None)]


# ------------------------------------------------------------------- port
def side_port(out_path):
    from statools.kernels.stage import Stage

    rng = np.random.RandomState(SEED)
    x = rng.rand(B, G).astype(np.float32)
    co = rng.rand(B, XD).astype(np.float32)
    st = Stage(B, G, xd=XD, seed=SEED, n_proj=K)
    proj = st.proj(np.random.RandomState(PROJ_SEED))
    p0 = {k: st.dev.read(k, st.shape[k]).copy() for k in st.shape}
    st.set_batch(x, co)
    st.step(proj=proj, update=True)
    p1 = {k: st.dev.read(k, st.shape[k]) for k in st.shape}
    total, lat, rec_loss = st.loss()
    payload = {f"p0_{k}": v for k, v in p0.items()}
    payload.update({f"p1_{k}": v for k, v in p1.items()})
    payload.update(
        z=st.dev.read("z", (B, XD)),
        rec=st.dev.read("rec", (B, G)),
        x=x, co=co, proj=proj,
        loss_total=np.array(total), loss_latent=np.array(lat),
        loss_recon=np.array(rec_loss))
    np.savez(out_path, **payload)
    print(f"port: {B} spots x {G} genes, wrote {out_path}")


# ------------------------------------------------------------------ torch
def _collect(enc, dec):
    """The port's parameter names, read back out of the vendored modules."""
    out = {}
    for tag, lin, bn in _pairs_encdec(enc, dec):
        out[f"{tag}_W"] = np.ascontiguousarray(
            lin.weight.detach().cpu().numpy().T)
        out[f"{tag}_b"] = lin.bias.detach().cpu().numpy().copy()
        if bn is not None:
            out[f"{tag}_gamma"] = bn.weight.detach().cpu().numpy().copy()
            out[f"{tag}_beta"] = bn.bias.detach().cpu().numpy().copy()
        else:
            # no batch norm upstream; the port's buffers must not move
            out[f"{tag}_gamma"] = np.ones(lin.out_features, np.float32)
            out[f"{tag}_beta"] = np.zeros(lin.out_features, np.float32)
    return out


def _pairs_encdec(enc, dec):
    return [(tag, getattr(enc, lin), None if bn is None else getattr(enc, bn))
            for tag, lin, bn in ENC] + \
           [(tag, getattr(dec, lin), None if bn is None else getattr(dec, bn))
            for tag, lin, bn in DEC]


def _load(enc, dec, z, dtype):
    import torch
    with torch.no_grad():
        for tag, lin, bn in _pairs_encdec(enc, dec):
            lin.weight.copy_(torch.as_tensor(z[f"p0_{tag}_W"].T, dtype=dtype))
            lin.bias.copy_(torch.as_tensor(z[f"p0_{tag}_b"], dtype=dtype))
            if bn is not None:
                bn.weight.copy_(torch.as_tensor(z[f"p0_{tag}_gamma"], dtype=dtype))
                bn.bias.copy_(torch.as_tensor(z[f"p0_{tag}_beta"], dtype=dtype))


def side_torch(out_path, in_path):
    src_dir = os.environ.get("STAGE_SRC")
    if not src_dir:
        raise SystemExit("set STAGE_SRC to the directory containing STAGE/")
    sys.path.insert(0, src_dir)

    import STAGE.loss as lossmod
    import torch
    from STAGE.model import Decoder, Encoder

    z = np.load(in_path)
    x = z["x"]
    co = z["co"]
    _, genes = x.shape

    # tie the projection source before it is pinned below
    np.random.seed(PROJ_SEED)
    drawn = lossmod.rand_projections(XD, K).numpy()
    if not np.array_equal(drawn, z["proj"]):
        raise SystemExit("projection draw differs from the port's matrix")

    def run(dtype):
        torch.set_default_dtype(
            torch.float64 if dtype == torch.float64 else torch.float32)
        enc = Encoder(genes, XD).to(dtype)
        dec = Decoder(genes, XD).to(dtype)
        enc.train()
        dec.train()
        _load(enc, dec, z, dtype)
        p0 = _collect(enc, dec)

        # the same projection matrix on both sides, in this run's precision
        proj = torch.as_tensor(z["proj"], dtype=dtype)
        lossmod.rand_projections = (
            lambda embedding_dim, num_samples=50, device="cpu": proj)

        x_t = torch.as_tensor(x, dtype=dtype)
        co_t = torch.as_tensor(co, dtype=dtype)
        enc_optim = torch.optim.Adam(enc.parameters(), lr=1e-3)
        dec_optim = torch.optim.Adam(dec.parameters(), lr=1e-3)

        enc_optim.zero_grad()
        dec_optim.zero_grad()
        latent = enc(x_t, True).view(-1, XD)
        latent_loss = (lossmod.loss1(latent, co_t)
                       + 0.1 * lossmod.sliced_wasserstein_distance(
                           latent, co_t, K))
        rec = dec(latent, True)
        recon_loss = (lossmod.loss2(rec, x_t)
                      + 0.1 * lossmod.loss1(rec, x_t))
        total = 0.1 * latent_loss + 0.1 * 0.1 * recon_loss
        total.backward()
        enc_optim.step()
        dec_optim.step()

        p1 = _collect(enc, dec)
        out = {f"p0_{k}": v for k, v in p0.items()}
        out.update({f"p1_{k}": v for k, v in p1.items()})
        out.update(z=latent.detach().cpu().numpy(),
                   rec=rec.detach().cpu().numpy(),
                   loss_total=np.array(float(total.detach())),
                   loss_latent=np.array(float(latent_loss.detach())),
                   loss_recon=np.array(float(recon_loss.detach())))
        return out

    out32 = run(torch.float32)
    out64 = run(torch.float64)
    np.savez(out_path, **out32, **{f"f64_{k}": v for k, v in out64.items()})
    print(f"torch: total {float(out32['loss_total']):.6f} "
          f"(f64 {float(out64['loss_total']):.6f})")


# ---------------------------------------------------------------- compare
def rel(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    scale = np.abs(b).max()
    return float(np.abs(a - b).max() / (scale if scale > 0 else 1.0))


def side_compare(port_path, torch_path):
    p = np.load(port_path)
    t = np.load(torch_path)

    p0 = {k[3:]: p[k] for k in p.files if k.startswith("p0_")}
    mismatch = [k for k in p0 if not np.array_equal(p0[k], t["p0_" + k])]
    if mismatch:
        print("weights differ before the step:", ", ".join(sorted(mismatch)))
        print("WORST OVERALL infx its bar  FAIL  (p0 mismatch)")
        return 1

    rows = [("forward z", "z"), ("forward rec", "rec")]
    rows += [(f"delta {k}", k) for k in sorted(p0)]

    print(f"{'quantity':<22}{'port vs torch':>14}{'bar':>11}   verdict")
    bad, worst = 0, (0.0, "")
    for label, key in rows:
        if key in ("z", "rec"):
            got, ref, ref64 = p[key], t[key], t["f64_" + key]
        else:
            # one number per parameter covering forward + backward + optimizer
            got = p["p1_" + key].astype(np.float64) - p0[key]
            ref = t["p1_" + key].astype(np.float64) - p0[key]
            ref64 = t["f64_p1_" + key].astype(np.float64) - p0[key]
        err = rel(got, ref64)
        # torch's own f32-vs-f64 disagreement for this quantity, times 32
        floor = rel(ref, ref64)
        bar = max(32.0 * floor, 2e-6)
        ok = err <= bar
        bad += not ok
        ratio = err / bar
        worst = max(worst, (ratio, label))
        print(f"{label:<22}{err:>14.3e}{bar:>11.3e}   "
              f"{'ok' if ok else 'FAIL'}   (torch f32 vs f64 {floor:.1e})")

    print(f"\nbatch {B} (sort width 512) x {G} genes; "
          f"loss port {float(p['loss_total']):.6f} vs torch "
          f"{float(t['loss_total']):.6f}")
    print(f"WORST OVERALL {worst[0]:.3g}x its bar  "
          f"{'PASS' if not bad else 'FAIL'}  ({worst[1]})")
    return 0 if not bad else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", choices=("port", "torch", "compare"), required=True)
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
