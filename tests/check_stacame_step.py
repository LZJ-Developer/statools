"""stacame's joint step against a float64 reference of the same epoch.

The two models, their reconstruction backward and the joint clip are already
covered piece by piece (``check_epoch``, ``check_stacame``, ``check_staligner``).
What is new here is the *assembly*, and assembly errors are exactly the ones
that still train: a term with the wrong weight, a GAN gradient read through the
classifier from before its updates, a clip applied per model instead of to the
concatenation. So the reference is a second implementation of
``STACAME_trainer.joint_train`` in numpy float64, written from the vendored
source, and it runs the same three epochs from the same initial parameters.

The checks, in the order a mistake would appear:

1. the five loss terms (reconstruction, GAN, MMD, MNN triplet, cross-species
   triplet);
2. ``dzA``/``dzB`` -- the summed objective on each embedding, before the
   encoder is differentiated -- ``dzCA``/``dzCB``, the discriminator's own
   ``gan_epoch`` backwards through the live embedding, which upstream keeps in
   the generator's graph (``STACAME_trainer.py:721-733``) at weight 1.0, and
   ``dzTA``/``dzTB``, their sum, which is what the backward consumes;
3. the two classifiers' parameters after their three updates;
4. the joint clip: one norm over both models, not one per model;
5. both models' parameters after three whole epochs.

Two witnesses keep the test honest: the GAN gradient the step uses differs
measurably from the one the *initial* classifier would give (so the update
order is actually exercised), and the joint clip factor differs from either
model's own (so the joint reduction is actually exercised). A third
(`check_resample`) runs with ``resample_mmd`` and asserts the scatter's row
indices are the epoch's own draw, not the constructor's: the MMD value and the
``srow`` that backpropagates it have to describe the same rows, and a stale
index buffer still trains, so only the buffer comparison can see it.
"""
import numpy as np

from statools.kernels import staligner
from statools.kernels.stacame_step import JointStep
from tests.check_epoch import graph_for
from tests.check_epoch import reference as epoch_reference
from tests.check_stacame import adam_step, disc_reference, mmd_reference

BARS = {"term": 2e-5, "dz": 2e-4, "disc": 5e-3, "norm": 5e-3, "clip": 5e-4,
        "params": 5e-3}


def make_data(n=48, G=12, Ga=8, seed=11):
    rng = np.random.RandomState(seed)
    src, dst = graph_for(n, dim=3, k=6, seed=1)
    x = rng.rand(n, G).astype(np.float32)
    aux = rng.rand(n, Ga).astype(np.float32)
    labels = np.array([0] * (n // 2) + [1] * (n - n // 2), np.uint32)
    half = n // 2
    T = 16
    a = rng.randint(0, half, T)
    mnn = (a, rng.randint(0, half, T), rng.randint(0, half, T))
    cross = (a, rng.randint(half, n, T), rng.randint(half, n, T))
    return x, aux, src, dst, labels, mnn, cross


def ref_state(step):
    """The float64 state, seeded from the parameters the GPU actually holds."""
    st = {}
    for m, ep in (("A", step.A), ("B", step.B)):
        p = {k: v.astype(np.float64) for k, v in ep.pinit.items()}
        st[m] = {"p": p, "m": {}, "v": {}, "t": 0, "init": dict(p)}
    for name, D in (("Dz", step.Dz), ("Da", step.Da)):
        p = {k: v.astype(np.float64) for k, v in D.params().items()}
        # the classifier's live state, moments included, so the reference can
        # pick up wherever the device left it
        m = {k: D.dev.read("m_" + k, D.init[k].shape, D.b).astype(np.float64)
             for k in p}
        v = {k: D.dev.read("v_" + k, D.init[k].shape, D.b).astype(np.float64)
             for k in p}
        st[name] = {"p": p, "m": m, "v": v, "t": D.t, "init": dict(p)}
    return st


def storage_grads(grads):
    """The port's gradient layout: w4 and w3 share their partner's storage."""
    dw1, da1s, da1d, dw2, dw3, dw4 = grads
    return {"g_w1": dw1, "g_w4": dw4.T, "g_w2": dw2, "g_w3": dw3.T,
            "g_a1s": da1s, "g_a1d": da1d}


def ref_epoch(st, data, cfg, dz_out=None, fwd_out=None, dz_in=None):
    """One joint epoch in float64. Returns the terms; mutates ``st``."""
    x, aux, src, dst, labels, mnn, cross, blocks = data

    def params(m):
        p = st[m]["p"]
        return (p["w1"], p["a1s"], p["a1d"], p["w2"], p["w2"].T, p["w1"].T)

    x64, aux64 = x.astype(np.float64), aux.astype(np.float64)
    lossA, fwdA, _ = epoch_reference(x64, src, dst, params("A"))
    lossB, fwdB, _ = epoch_reference(aux64, src, dst, params("B"))
    z, uz = fwdA["z"], fwdB["z"]
    dzA, dzB = np.zeros_like(z), np.zeros_like(uz)
    # The discriminator's own backwards run through the live z with
    # retain_graph upstream (STACAME_trainer.py:721-733), so their gradient
    # also lands on the generator; it is kept apart from the objective's dz
    # because only the sum reaches the parameters.
    dzCA, dzCB = np.zeros_like(z), np.zeros_like(uz)
    terms = {"mse": lossA + lossB}
    # -- classifiers: gan_epoch updates each, then the generator reads them
    for name, Z, dz, dzc in (("Dz", z, dzA, dzCA), ("Da", uz, dzB, dzCB)):
        D = st[name]
        for _ in range(cfg["gan_epoch"]):
            r = disc_reference(Z, D["p"], labels)
            dzc += r["dz"]          # loss_D is a plain CE: weight 1
            D["t"] += 1
            for k in D["p"]:
                q = r[k]
                D["p"][k], D["m"][k], D["v"][k] = adam_step(
                    D["p"][k], q, D["m"].get(k, np.zeros_like(q)),
                    D["v"].get(k, np.zeros_like(q)), D["t"], 1e-3, 1e-3)
        r = disc_reference(Z, D["p"], labels)
        terms[name] = -r["loss"]
        dz -= cfg["gan_beta"] * r["dz"]
    terms["gan"] = terms["Dz"] + terms["Da"]
    # -- triplets
    for key, Z, dst_dz, w, margin, idx in (
            ("z_mnn", z, dzA, cfg["tri_beta"], cfg["margin"], mnn),
            ("a_mnn", uz, dzB, cfg["tri_beta"], cfg["margin"], mnn),
            ("z_cross", z, dzA, cfg["species_beta"], cfg["margin_species"],
             cross)):
        loss, d = staligner.reference(Z, *idx, margin=margin)
        terms[key] = loss
        dst_dz += w * d
    # -- MMD blocks
    terms["mmd"] = 0.0
    for i1, i2 in blocks:
        for Z, dz in ((z, dzA), (uz, dzB)):
            v, gx, gy, _, _ = mmd_reference(Z[i1], Z[i2])
            terms["mmd"] += v
            dz[i1] += cfg["mmd_beta"] * gx
            dz[i2] += cfg["mmd_beta"] * gy
    if dz_out is not None:
        dz_out["A"], dz_out["B"] = dzA.copy(), dzB.copy()
        dz_out["CA"], dz_out["CB"] = dzCA.copy(), dzCB.copy()
    if dz_in is not None:
        # the embedding gradient as the device summed it: the assembly is
        # checked on its own above, so the backward+optimiser checks below see
        # only their own error and not a float32 waver amplified by the
        # sign-like first Adam step. The caller hands in the *total* (objective
        # plus discriminator steps), so the accumulation is not added twice.
        dzA, dzB = dz_in["A"], dz_in["B"]
        dzCA, dzCB = np.zeros_like(dzA), np.zeros_like(dzB)
    if fwd_out is not None:
        fwd_out["A"], fwd_out["B"] = fwdA, fwdB
    # -- one backward per model
    _, _, gA = epoch_reference(x64, src, dst, params("A"), dz_extra=dzA + dzCA)
    _, _, gB = epoch_reference(aux64, src, dst, params("B"), dz_extra=dzB + dzCB)
    G = {"A": storage_grads(gA), "B": storage_grads(gB)}
    if not cfg["update"]:
        return terms, G, None
    # -- one clip over both models, then one Adam step each
    nA = np.sqrt(sum(float((q ** 2).sum()) for q in G["A"].values()))
    nB = np.sqrt(sum(float((q ** 2).sum()) for q in G["B"].values()))
    nrm = np.sqrt(nA * nA + nB * nB)
    scale = min(1.0, cfg["max_norm"] / (nrm + 1e-6))
    for m in ("A", "B"):
        M = st[m]
        M["t"] += 1
        for gname, pname in (("g_w1", "w1"), ("g_w4", "w1"), ("g_w2", "w2"),
                             ("g_w3", "w2"), ("g_a1s", "a1s"),
                             ("g_a1d", "a1d")):
            q = G[m][gname]
            M["p"][pname], M["m"][gname], M["v"][gname] = adam_step(
                M["p"][pname], q * scale,
                M["m"].get(gname, np.zeros_like(q)),
                M["v"].get(gname, np.zeros_like(q)),
                M["t"], cfg["lr"], cfg["wd"])
    return terms, G, (scale, nrm, nA, nB)


def main(n=48, G=12, Ga=8, H=8, Ha=4, L=4, epochs=3):
    x, aux, src, dst, labels, mnn, cross = make_data(n, G, Ga)
    step = JointStep(x, aux, src, dst, labels, mnn, cross=cross, H=H, Ha=Ha,
                     L=L, seed=42, mmd_batch=24)
    print("adapter:", step.dev.adapter.info.get("device"))
    data = (x, aux, src, dst, labels, mnn, cross, step.mmd_pairs)
    cfg = {"gan_epoch": 3, "gan_beta": 5.0, "mmd_beta": 5.0, "tri_beta": 5.0,
           "species_beta": 0.5, "margin": 1.0, "margin_species": 1.0,
           "max_norm": 5.0, "lr": 1e-3, "wd": 1e-4, "update": False}
    st = ref_state(step)
    init_D = {k: v.copy() for k, v in st["Dz"]["p"].items()}
    worst = 0.0

    def show(label, got, want, bar):
        nonlocal worst
        got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
        d = np.abs(got - want).max() / max(np.abs(want).max(), 1e-30)
        worst = max(worst, d / bar)
        print(f"  {label:<22} {d:9.2e}  (bar {bar:.0e})  "
              f"{'ok' if d < bar else 'FAIL'}")
        return d

    # ---- 1-3: no update, so dz, the terms and the classifiers can be read
    step.step(update=False)
    dz_ref, fwd_ref = {}, {}
    terms_ref, _, _ = ref_epoch(st, data, cfg, dz_out=dz_ref, fwd_out=fwd_ref)
    # the classifier as the generator's GAN term faced it: after its three
    # updates. Captured before the injected-dz call below runs three more.
    used_D = {k: v.copy() for k, v in st["Dz"]["p"].items()}

    print("\nloss terms:")
    got_terms = dict(step.terms)
    got_terms["mse"] = step.stats()[0]
    for k in ("mse", "gan", "mmd", "z_mnn", "a_mnn", "z_cross"):
        show(k, got_terms[k], terms_ref[k], BARS["term"])

    print("\ndz on each embedding, before the encoder:")
    dz_gpu, dz_tot = {}, {}
    for m in ("A", "B"):
        dz_gpu[m] = step.dev.read("dz" + m, (n, L)).astype(np.float64)
        # the discriminator's three backwards through the live embedding, kept
        # apart from the objective's; upstream adds them to the generator's
        # gradient (STACAME_trainer.py:721-733)
        dz_disc = step.dev.read("dzC" + m, (n, L)).astype(np.float64)
        # the total the device's backward sees: the objective's dz plus the
        # discriminator steps' contribution
        dz_tot[m] = step.dev.read("dzT" + m, (n, L)).astype(np.float64)
        show(f"dz{m}", dz_gpu[m], dz_ref[m], BARS["dz"])
        show(f"dzC{m}", dz_disc, dz_ref["C" + m], BARS["dz"])
        # the sum is what the backward consumes, so a wrong composition of the
        # two (a dropped or double-counted discriminator term) fails here even
        # though every later row injects this buffer as the device computed it
        show(f"dzT{m}", dz_tot[m], dz_ref[m] + dz_ref["C" + m], BARS["dz"])

    print("\nclassifiers after their three updates:")
    for name, D in (("Dz", step.Dz), ("Da", step.Da)):
        for k, v in D.params().items():
            show(f"{name}.{k}", v, st[name]["p"][k], BARS["disc"])

    print("\nparameter gradients, the device's own dz injected:")
    _, G, _ = ref_epoch(st, data, cfg, dz_in=dz_tot)
    for m in ("A", "B"):
        for k in G[m]:
            got = step.grads(m)[k].astype(np.float64)
            show(f"{m}.{k}", got, G[m][k], BARS["dz"])

    # ---- witness: the ordering is exercised, not bypassed
    r0 = disc_reference(fwd_ref["A"]["z"], init_D, labels)
    r3 = disc_reference(fwd_ref["A"]["z"], used_D, labels)
    w = np.abs(r3["dz"] - r0["dz"]).max() / max(np.abs(r3["dz"]).max(), 1e-30)
    print(f"\nwitness: GAN dz through the updated classifier differs from the "
          f"initial one by {w:.3f} relative  {'ok' if w > 1e-2 else 'BLIND'}")
    worst = max(worst, 1e-2 / w)

    # ---- 4-5: three epochs, parameters and the clip compared each time
    cfg["update"] = True
    st = ref_state(step)
    print("\nparameter changes after each epoch (relative to their own max):")
    blind = 0.0
    for e in range(epochs):
        before = {m: step.params(m) for m in ("A", "B")}
        was = {m: {k: v.copy() for k, v in st[m]["p"].items()} for m in ("A", "B")}
        step.step(update=True)
        # the embedding gradient as the device summed it -- objective plus the
        # discriminator steps -- so the backward+optimiser rows below see only
        # their own error and not a float32 waver amplified by the sign-like
        # first Adam step
        dz_tot = {m: step.dev.read("dzT" + m, (n, L)).astype(np.float64)
                  for m in ("A", "B")}
        _, _, clipinfo = ref_epoch(st, data, cfg, dz_in=dz_tot)
        scale, nrm, nA, _ = clipinfo
        got_scale, got_nrm, _ = step.clip()
        per = min(1.0, cfg["max_norm"] / (nA + 1e-6))
        show(f"e{e+1} norm", got_nrm, nrm, BARS["norm"])
        show(f"e{e+1} scale", got_scale, scale, BARS["clip"])
        # the update, not the parameter: a first Adam step is sign-like, so
        # the change is what carries the clip factor and the learning rate
        for m in ("A", "B"):
            for k in before[m]:
                show(f"e{e+1} d{m}.{k}",
                     step.params(m)[k] - before[m][k],
                     st[m]["p"][k] - was[m][k], BARS["params"])
        if abs(per - scale) < 1e-3:
            blind = 1.0
        print(f"    (per-model scale {per:.4f} vs joint {scale:.4f})")
    print(f"\nwitness: the joint clip and a per-model clip differ  "
          f"{'ok' if not blind else 'BLIND'}")
    worst = max(worst, blind)
    print(f"\nworst deviation is {worst:.2f}x its bar")
    worst = max(worst, check_resample(step.dev))
    return worst


def check_resample(dev, n=48, G=12, Ga=8, H=8, Ha=4, L=4):
    """The scatter must read the epoch's own MMD draw, not the constructor's.

    With ``resample_mmd`` the (own, rest) blocks are redrawn every epoch, and
    the ``srow`` that scatters the MMD gradient reads its row indices from the
    device. Value and scatter then have to describe the same draw. Uploading
    the indices once at construction sends every later epoch's gradient to the
    *first* epoch's rows -- and the run still trains, so the loss cannot show
    it; only the index buffers can.
    """
    x, aux, src, dst, labels, mnn, cross = make_data(n, G, Ga)
    step = JointStep(x, aux, src, dst, labels, mnn, cross=cross, H=H, Ha=Ha,
                     L=L, seed=42, mmd_batch=24, dev=dev, resample_mmd=True)
    first = [(i1.copy(), i2.copy()) for i1, i2 in step.mmd_pairs]
    print("\nresampled MMD rows reach the scatter:")
    stale = 0
    for e in range(2):
        step.step(update=False)
        for k, (i1, i2) in enumerate(step.mmd_pairs):
            m = step.mmd[(len(i1), len(i2))]
            for tag, want in ((f"i1_{k}", i1), (f"i2_{k}", i2)):
                got = dev.read(tag, (len(want),), m.b).view(np.uint32)
                same = np.array_equal(got, want)
                stale += not same
                print(f"  e{e + 1} {tag:<19} "
                      f"{'matches the draw' if same else 'STALE'}")
    moved = any(not np.array_equal(a[0], b[0]) or not np.array_equal(a[1], b[1])
                for a, b in zip(first, step.mmd_pairs))
    print(f"  witness: the draw moved between epochs  "
          f"{'ok' if moved else 'BLIND'}")
    return 2.0 if (stale or not moved) else 0.0


if __name__ == "__main__":
    worst = main()
    print(f"\nWORST OVERALL {worst:.2f}x its bar  "
          f"{'PASS' if worst <= 1.0 else 'FAIL'}")
    raise SystemExit(0 if worst <= 1.0 else 1)
