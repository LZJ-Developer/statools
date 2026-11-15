"""STAVelo: torch's vendored model against the port, from identical weights.

`tests/check_stavelo.py` compares the port to a float64 transcription of the
formulae. This compares it to the upstream code itself: `STAVelo.forward`
(STAVelo/STAVelo.py:27) on the same `Parameter` objects torch optimises, the two
`cosine_loss` terms (STAVelo/utils.py:167) composed the way the training loop
composes them (STAVelo/Train_STAVelo.py:87-100), one `clip_grad_norm_(..., 5.0)`
and one Adam step -- then the four forward tensors, the six gradients actually
differentiated and all six parameters after the step.

Every parameter is compared, including the three that carry no attention: the
port keeps w2, w3, w4 as full matrices, and upstream's conv2/conv4 reach them
through `attention=False` (gat_conv.py:155), so a step that mislaid a gradient
anywhere in the four passes would show up in one of them.

The `(p0)` rows are the forward at the starting weights, before any step. They
separate a forward disagreement from one that only appears after the optimiser
has moved: a failure that begins at h2 while h1 stays inside its bar is in
conv2's pass, not in conv1's attention.

The starting weights are the port's own numpy initialisation
(kernels/stavelo.py:58-67), copied into torch as float32, so the two sides start
bit-identical; nothing is drawn on the torch side. With identical p0, comparing
p1 is comparing the step's delta.

The bar is torch's own float32-versus-float64 gap for the same quantity, times
32, with a 2e-6 floor: the tolerance is the backend's rounding rather than a
number chosen to pass.

Two interpreters, because no environment holds both stacks: the port needs
`wgpu` (python >= 3.11), upstream needs torch + torch_geometric. Only raw
float32 arrays in an `.npz` cross between them.

    python -m tools.torch_diff_stavelo --side port  --out /tmp/v_port.npz
    STAVELO_SRC=/path/to/STAVelo torch-env/bin/python \\
        tools/torch_diff_stavelo.py --side torch --out /tmp/v_torch.npz \\
        --in /tmp/v_port.npz
    python -m tools.torch_diff_stavelo --side compare --out /tmp/v_port.npz \\
        --b /tmp/v_torch.npz

STAVELO_SRC is the directory containing `STAVelo/`.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


N, F, HID = 150, 60, (20, 16, 24)


def synthetic(seed=3, n=N, F=F):
    """The shape `check_stavelo` uses: spliced|unspliced and the observed rates."""
    rng = np.random.RandomState(seed)
    x = rng.rand(n, 2 * F).astype(np.float32)
    obs = {k: rng.rand(n, F) for k in ("s", "u", "ds", "du")}
    return x, obs


# ------------------------------------------------------------------- port
def side_port(out_path):
    from statools.kernels.stavelo import Veloc
    from tools.run_stagate import graph

    x, obs = synthetic()
    n = x.shape[0]
    src, dst = graph(n)
    print(f"{n} spots, 2F={2 * F}, hidden {HID}, {src.size} edges")

    vel = Veloc(x, src, dst, obs, (F, *HID), seed=9)
    print("adapter:", vel.dev.adapter.info.get("device"))
    init = {k: vel.init[k].copy() for k in vel.init}
    vel.forward()                              # the forward at p0, before any step
    fw0 = read_fw(vel, n, "p0")
    loss = vel.step()
    stat = vel.dev.read("stat", (4,))
    print(f"port: |grad| {stat[1]:.3f}, clip factor {stat[2]:.3f}")
    grads = vel.grads()
    p1 = {k: vel.dev.read(k, sh) for k, sh in vel.shape.items()}
    vel.forward()                              # the same tensors at p1
    fw1 = read_fw(vel, n, "p1")

    payload = {f"p0_{k}": v for k, v in init.items()}
    payload.update({f"p1_{k}": v for k, v in p1.items()})
    payload.update({f"g_{k}": v for k, v in grads.items()})
    payload.update(fw0)
    payload.update(fw1)
    payload.update({"x": x, "src": src, "dst": dst, "loss": np.array(loss, np.float32)})
    for k, v in obs.items():
        payload[k] = v.astype(np.float32)
    np.savez(out_path, **payload)
    print(f"port: loss {loss:.6f}, wrote {out_path}")


def read_fw(vel, n, tag):
    """The four forward tensors and the two rates, as `<name>_<tag>`."""
    return {f"{k}_{tag}": vel.dev.read(k, sh) for k, sh in
            (("h1", (n, HID[0])), ("h2", (n, HID[1])), ("h3", (n, HID[2])),
             ("out", (n, 3 * F)), ("ds", (n, F)), ("du", (n, F)))}


# ------------------------------------------------------------------ torch
def side_torch(out_path, in_path):
    src_dir = os.environ.get("STAVELO_SRC")
    if not src_dir:
        raise SystemExit("set STAVELO_SRC to the directory containing STAVelo/")
    sys.path.insert(0, src_dir)
    import torch
    from STAVelo.STAVelo import STAVelo
    from STAVelo.utils import cosine_loss

    npz = np.load(in_path)
    x = npz["x"]
    edge_index = torch.as_tensor(np.stack([npz["src"], npz["dst"]]), dtype=torch.long)
    H1, H2, H3 = HID

    def forward_tensors(model, xt, ei, u, s):
        h1, h2, h3, out = model(xt, ei)
        alpha, beta, gamma = out[:, :F], out[:, F:2 * F], out[:, 2 * F:]
        return {"h1": h1, "h2": h2, "h3": h3, "out": out,
                "ds": beta * u - gamma * s, "du": alpha - beta * u}

    def run(dtype):
        model = STAVelo([F, H1, H2, H3]).to(dtype)
        with torch.no_grad():
            model.conv1.lin_src.copy_(torch.as_tensor(npz["p0_w1"], dtype=dtype))
            model.conv1.att_src.copy_(
                torch.as_tensor(npz["p0_a1s"], dtype=dtype).view(1, 1, H1))
            model.conv1.att_dst.copy_(
                torch.as_tensor(npz["p0_a1d"], dtype=dtype).view(1, 1, H1))
            model.conv2.lin_src.copy_(torch.as_tensor(npz["p0_w2"], dtype=dtype))
            model.conv3.lin_src.copy_(torch.as_tensor(npz["p0_w3"], dtype=dtype))
            model.conv4.lin_src.copy_(torch.as_tensor(npz["p0_w4"], dtype=dtype))
        # conv2, conv3 and conv4 carry attention vectors that nothing reads
        # (conv3 is tied to conv1's, conv2/conv4 run attention=False); they
        # exist, so they sit in the optimiser, but they reach no other
        # parameter and carry no gradient into the clip.
        u = torch.as_tensor(npz["u"], dtype=dtype)
        s = torch.as_tensor(npz["s"], dtype=dtype)
        ds_obs = torch.as_tensor(npz["ds"], dtype=dtype)
        du_obs = torch.as_tensor(npz["du"], dtype=dtype)

        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        xt = torch.as_tensor(x, dtype=dtype)
        with torch.no_grad():
            fw0 = forward_tensors(model, xt, edge_index, u, s)
        opt.zero_grad()
        _h1, _h2, _h3, out = model(xt, edge_index)
        alpha, beta, gamma = out[:, :F], out[:, F:2 * F], out[:, 2 * F:]
        ds = beta * u - gamma * s
        du = alpha - beta * u
        # Train_STAVelo.py:94, w1 = w2 = 1
        loss = cosine_loss(ds_obs, ds) + cosine_loss(du_obs, du)
        loss.backward()
        with torch.no_grad():
            grads = {"w1": model.conv1.lin_src.grad.clone(),
                     "a1s": model.conv1.att_src.grad.reshape(H1).clone(),
                     "a1d": model.conv1.att_dst.grad.reshape(H1).clone(),
                     "w2": model.conv2.lin_src.grad.clone(),
                     "w3": model.conv3.lin_src.grad.clone(),
                     "w4": model.conv4.lin_src.grad.clone()}
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        print(f"torch: |grad| {float(gnorm):.3f} ({dtype})")
        opt.step()
        with torch.no_grad():
            p1 = {"w1": model.conv1.lin_src.clone(),
                  "a1s": model.conv1.att_src.reshape(H1).clone(),
                  "a1d": model.conv1.att_dst.reshape(H1).clone(),
                  "w2": model.conv2.lin_src.clone(),
                  "w3": model.conv3.lin_src.clone(),
                  "w4": model.conv4.lin_src.clone()}
            fw1 = forward_tensors(model, xt, edge_index, u, s)

        def arr(t):
            return t.detach().cpu().numpy()

        return {"loss": np.array(loss.detach().item()),
                **{f"{k}_{tag}": arr(v) for tag, fw in (("p0", fw0), ("p1", fw1))
                   for k, v in fw.items()},
                **{f"g_{k}": arr(v) for k, v in grads.items()},
                **{f"p1_{k}": arr(v) for k, v in p1.items()}}

    out32 = run(torch.float32)
    out64 = run(torch.float64)
    np.savez(out_path, **out32, **{f"f64_{k}": v for k, v in out64.items()})
    print(f"torch: loss {float(out32['loss']):.6f} "
          f"(f64 {float(out64['loss']):.6f})")


# ---------------------------------------------------------------- compare
def rel(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    scale = np.abs(b).max()
    return float(np.abs(a - b).max() / (scale if scale > 0 else 1.0))


def side_compare(port_path, torch_path):
    p = np.load(port_path)
    t = np.load(torch_path)
    rows = [("loss", "loss"),
            ("forward h1 (p0)", "h1_p0"), ("forward h2 (p0)", "h2_p0"),
            ("forward h3 (p0)", "h3_p0"), ("rates out (p0)", "out_p0"),
            ("forward h1 (p1)", "h1_p1"), ("forward h2 (p1)", "h2_p1"),
            ("forward h3 (p1)", "h3_p1"), ("rates out (p1)", "out_p1"),
            ("velocity ds", "ds_p1"), ("velocity du", "du_p1")]
    rows += [(f"grad w{k}", f"g_w{k}") for k in (1, 2, 3, 4)]
    rows += [("grad a1s", "g_a1s"), ("grad a1d", "g_a1d")]
    rows += [(f"param w{k}", f"p1_w{k}") for k in (1, 2, 3, 4)]
    rows += [("param a1s", "p1_a1s"), ("param a1d", "p1_a1d")]

    print(f"{'quantity':<18}{'port vs torch':>14}{'bar':>11}   verdict")
    bad, worst = 0, (0.0, "")
    for label, key in rows:
        err = rel(p[key], t[key])
        # torch's own f32-vs-f64 disagreement for this quantity, times 32
        floor = rel(t[key], t["f64_" + key])
        bar = max(32.0 * floor, 2e-6)
        ok = err <= bar
        bad += not ok
        ratio = err / bar
        worst = max(worst, (ratio, label))
        print(f"{label:<18}{err:>14.3e}{bar:>11.3e}   {'ok' if ok else 'FAIL'}"
              f"   (torch f32 vs f64 {floor:.1e})")

    moved = max(rel(p[f"p0_w{k}"], p[f"p1_w{k}"]) for k in (1, 2, 3, 4))
    gmax = max(float(np.abs(t[f"g_w{k}"]).max()) for k in (1, 2, 3, 4))
    print(f"\n{int(p['x'].shape[0])} spots, {int(p['src'].size)} edges; "
          f"the Adam step moved the weights by {moved:.2e} of their own scale, "
          f"largest gradient element {gmax:.3e}")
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
