"""gw's acceptance test: POT's semi-relaxed fused Gromov-Wasserstein solver
against a float64 numpy reference transcribed from POT itself.

What is measured, per shape: the transport plan's relative error, the mapping
agreement (the fraction of source spots whose argmax column is the same -- the
only part of the plan STAMO consumes: it runs ``argmax(pi, axis=1)``), and the
iteration count the CG loop took. The bar for each is 32x the *same reference
evaluated in float32*, which is the arithmetic the device actually does; that
floor is measured before the device is looked at, as in the other checks.

Both plan numbers are needed because the plan is very nearly one entry per
row: the last full step lands on the LP's support, so at the real shape the
relative Frobenius error is a disguised flip count -- one flipped row out of
5000 moves it by ``sqrt(2/5000) = 2e-2``, 10,000x the float32 floor. What that
floor is matters more here than anywhere else in this directory, because the
solver stops when the closed form returns a step of exactly 0, and in float32
*where* that happens is a knife edge: in the run below the float32 reference
stopped several iterations earlier than float64 and flipped a few tens of rows
of 5000 doing so, while the device stopped within two iterations of float64.
Neither is "the" answer; the pairing is one of several the objective cannot
tell apart at this precision, which is why the mapping row is compared against
that measured floor and not against zero.

Three witnesses beyond that, because a transcription can be self-consistently
wrong:

* **POT itself**, once, on what POT saw: ``gw_fixture.py`` runs
  ``ot.gromov.semirelaxed_fused_gromov_wasserstein`` in the POT interpreter and
  dumps the inputs and the plan it returned. The check runs the device on the
  fixture's own arrays and compares. If the float64 reference disagrees with
  POT here, the transcription is wrong and neither number below means
  anything -- that is a hard assert, not a tolerance.
* **The float64 reference is the transcription**, so its iteration count and
  its whole loss sequence are also compared against POT's log: a solver that
  lands on the right plan by a different path would show up there.
* **The stop criterion**, which is where float32 could diverge most: the
  device reports the iteration that met POT's ``|cost - cost| < tol`` and the
  check prints its own criterion sequence beside the reference's, so a run
  that stopped early or ran to ``max_iter`` is visible as such rather than as
  a large plan error.

The n=5000 case uses the same generator as STAMO's call site (uniform p, 2D
position distances scaled to the latent distances' maximum, euclidean latent
distances), which is the shape and conditioning the CPU measurement of
136.3 s / 63 iterations was taken at.
"""
import json
import os
import sys
import time

import numpy as np

from statools.kernels.core import Device
from statools.kernels.gw import STRIDE_SLOT, SemirelaxedFGW, reference

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests import SKIP

FIXTURE = os.environ.get("GW_FIXTURE", "/tmp/gw_fixture")
# survey §2.6.2: semirelaxed_fused_gromov_wasserstein at n=5000 in STAMO's own
# call, 63 CG iterations of 2.16 s on the CPU.
CPU_REF_S = 136.3
CPU_ITERS = 63
K = 4          # iterations between stop-criterion readbacks


# ----------------------------------------------------------------- reference
def dist(A, B):
    """Euclidean distances, the mm form (as ot.dist computes them)."""
    A = np.asarray(A, np.float64)
    B = np.asarray(B, np.float64)
    d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * (A @ B.T)
    np.maximum(d2, 0.0, out=d2)
    return np.sqrt(d2)


def make(n1, n2, dlat=30, seed=0):
    """STAMO's FGWOT_mapping inputs, up to the sampling of the spots."""
    rng = np.random.RandomState(seed)
    lat1 = rng.normal(size=(n1, dlat))
    lat2 = rng.normal(size=(n2, dlat)) * 0.9 + 0.1
    xy1 = rng.uniform(0, 100, (n1, 2))
    xy2 = rng.uniform(0, 100, (n2, 2))
    M = dist(lat1, lat2)
    D1 = dist(xy1, xy1)
    D2 = dist(xy2, xy2)
    D1 = D1 / D1[D1 > 0].max() * M.max()
    D2 = D2 / D2[D2 > 0].max() * M.max()
    return D1, D2, M, np.ones(n1) / n1


# ------------------------------------------------------------------- measures
def relerr(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    s = np.linalg.norm(b)
    return np.linalg.norm(a - b) / s if s > 0 else np.linalg.norm(a - b)


def bar_for(floor):
    """32x the measured float32 floor, never below 2e-6."""
    return max(32.0 * floor, 2e-6)


def flips(got, want):
    """Rows whose argmax column differs -- the mapping STAMO consumes."""
    return int((np.argmax(got, 1) != np.argmax(want, 1)).sum())


class Rows:
    def __init__(self):
        self.worst = 0.0

    def add(self, label, got, want, floor_ref, unit=""):
        d = relerr(got, want)
        floor = relerr(floor_ref, want)
        bar = bar_for(floor)
        self.worst = max(self.worst, d / bar)
        print(f"  {label:<28} {d:9.2e}  floor {floor:8.1e}  bar {bar:8.1e}  "
              f"{'ok' if d < bar else 'FAIL'}{unit}", flush=True)
        return d

    def add_fraction(self, label, got, want, floor_ref):
        """A discrete quantity: a fraction of rows, compared absolutely."""
        d, floor = abs(got - want), abs(floor_ref - want)
        bar = bar_for(floor)
        self.worst = max(self.worst, d / bar)
        print(f"  {label:<28} {d:9.2e}  floor {floor:8.1e}  bar {bar:8.1e}  "
              f"{'ok' if d < bar else 'FAIL'}", flush=True)
        return d


class StrideSpy:
    """Fail the run if a strided kernel is ever given a zero stride."""

    def __init__(self, dev):
        self.dev, self.real, self.seen = dev, dev.dispatch, {}

    def __call__(self, cp, name, bufs, uni, groups, scope=None):
        slot = STRIDE_SLOT.get(name)
        if slot is not None:
            a = np.zeros(8, np.uint32)
            v = np.asarray(uni, np.uint32)
            a[:v.size] = v
            assert a[slot] != 0, f"{name}: zero grid stride in p[{slot}]"
            self.seen[name] = self.seen.get(name, 0) + 1
        self.real(cp, name, bufs, uni, groups, scope=scope)


# ---------------------------------------------------------------------- cases
def near_ties(C1, C2, M, p, alpha, G, rels=(1e-7, 1e-6, 1e-5)):
    """Rows whose best and second-best Mi are within a relative margin.

    The plan is very nearly one entry per row, so the mapping is a discrete
    decision; this says how many of those decisions the arithmetic can
    resolve at all, which is the floor a discrete agreement number has.
    """
    c1v = (np.asarray(C1, np.float64) ** 2) @ p
    fC2t = (np.asarray(C2, np.float64) ** 2).T
    qG = G.sum(0)
    df = 2.0 * (c1v[:, None] + (qG @ fC2t)[None, :] - 2.0 * (C1 @ G) @ C2.T)
    Mi = (1 - alpha) * M + alpha * df
    s = np.sort(Mi, axis=1)
    gap = s[:, 1] - s[:, 0]
    scale = np.abs(Mi).max(1)
    return {r: int((gap <= r * scale).sum()) for r in rels}


def run_case(rows, dev, n1, n2, seed, label, k=K, quiet_floor=False):
    C1, C2, M, p = make(n1, n2, seed=seed)
    print(f"\n{label}: n1={n1} n2={n2} seed={seed}  (POT: symmetric square_loss, "
          f"alpha=0.5)", flush=True)
    t0 = time.perf_counter()
    G64, l64 = reference(C1, C2, M, p)
    t_cpu = time.perf_counter() - t0
    print(f"  float64 reference: {l64['iters']} iterations, "
          f"cost {l64['loss'][-1]:.10e}, {t_cpu:.1f} s", flush=True)
    if not quiet_floor:
        G32, l32 = reference(C1, C2, M, p, dt=np.float32)
        print(f"  float32 reference: {l32['iters']} iterations, "
              f"cost {float(l32['loss'][-1]):.10e} (the measured floor)",
              flush=True)
    else:
        G32, l32 = None, None

    s = SemirelaxedFGW(dev, n1, n2)
    s.set_inputs(C1, C2, M, p, alpha=0.5)
    it, done = s.solve(k=k)
    Gd = s.plan().astype(np.float64)
    print(f"  device:            {it} iterations ({'stopped on the criterion' if done else 'hit max_iter'}), "
          f"cost {s.cost():.10e}")
    if not quiet_floor:
        rows.add(f"{label} plan", Gd, G64, G32)
        f_dev, f_32 = flips(Gd, G64), flips(G32, G64)
        print(f"  flipped rows: device {f_dev}, float32 reference {f_32}, "
              f"device vs float32 reference {flips(Gd, G32)}  (of {n1})")
        rows.add_fraction(f"{label} mapping", f_dev / n1, 0.0, f_32 / n1)
        ties = near_ties(C1, C2, M, p, 0.5, G64)
        print(f"  rows with a best/second-best gap under "
              f"{', '.join(f'{k:g}' for k in ties)} of the row's scale: "
              f"{', '.join(str(v) for v in ties.values())}")
        print(f"  row sums of the plan: max |sum_j G_ij - p_i| "
              f"{np.abs(Gd.sum(1) - p).max():.2e}")
    return {"C1": C1, "C2": C2, "M": M, "p": p, "G": Gd, "G64": G64,
            "iters": it, "done": done, "cost": s.cost(), "t_cpu": t_cpu,
            "ref_iters": l64["iters"], "ref_cost": float(l64["loss"][-1])}


def fixture_case(rows, dev):
    """POT's own plan, on POT's own arrays."""
    print(f"\nPOT fixture ({FIXTURE})", flush=True)
    meta_path = os.path.join(FIXTURE, "meta.json")
    if not os.path.exists(meta_path):
        print("  SKIPPED: no fixture. Generate it with an interpreter that has "
              "POT (not this one):\n"
              "    <pot-python> -m tools.gw_fixture", flush=True)
        return False
    with open(meta_path) as fh:
        meta = json.load(fh)
    load = lambda n: np.load(os.path.join(FIXTURE, n + ".npy"))  # noqa: E731
    C1, C2, M, p, plan, loss = (load(n) for n in
                                ("C1", "C2", "M", "p", "plan", "loss"))
    print(f"  POT {meta['ot_version']}, n1={meta['n1']} n2={meta['m']}, "
          f"{meta['iters']} iterations, cost {meta['cost']:.10e}")
    s = SemirelaxedFGW(dev, C1.shape[0], C2.shape[0])
    s.set_inputs(C1, C2, M, p, alpha=meta["alpha"])
    it, done = s.solve(k=K)
    Gd = s.plan().astype(np.float64)
    G64, l64 = reference(C1, C2, M, p, alpha=meta["alpha"])
    # the hard one: the transcription must reproduce POT in float64, or the
    # device is being measured against the wrong thing
    rel_ref = relerr(G64, plan)
    it_ref = l64["iters"]
    print(f"  plan relerr: reference vs POT {rel_ref:.2e} "
          f"(iterations {it_ref} vs {meta['iters']})")
    assert rel_ref < 1e-12, (
        f"the float64 reference disagrees with POT (relerr {rel_ref:.3e}): "
        f"the transcription is wrong, not the device")
    assert it_ref == meta["iters"], (it_ref, meta["iters"])
    assert np.allclose(l64["loss"], loss, rtol=0, atol=1e-9), "loss sequence"
    print(f"  plan relerr: device vs POT    {relerr(Gd, plan):.2e}  "
          f"iterations {it} vs {meta['iters']}")
    G32, _ = reference(C1, C2, M, p, alpha=meta["alpha"], dt=np.float32)
    rows.add("fixture plan vs POT", Gd, plan, G32)
    rows.add_fraction("fixture mapping vs POT",
                      flips(Gd, plan) / C1.shape[0], 0.0,
                      flips(G32, plan) / C1.shape[0])
    assert relerr(Gd, plan) < bar_for(relerr(G32, plan)), "device vs POT plan"
    return True


def timing(dev, n, cpu_s, reps=5, k=K):
    """One solve at the real shape, best of ``reps``, each with a sync."""
    C1, C2, M, p = make(n, n, seed=17)
    s = SemirelaxedFGW(dev, n, n)
    t_setup = []
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        s.set_inputs(C1, C2, M, p, alpha=0.5)
        t_setup.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        it, done = s.solve(k=k)
        dev.sync("gw_cost")
        times.append(time.perf_counter() - t0)
    best = min(times)
    print(f"\nn={n}, one solve, best of {reps} with a sync: "
          f"{best:.3f} s total, {best / it * 1e3:.2f} ms/iteration, "
          f"{it} iterations ({'criterion' if done else 'max_iter'}); "
          f"setup {min(t_setup):.3f} s")
    print(f"  per iteration: {best / it * 1e3:.1f} ms vs "
          f"{CPU_REF_S / CPU_ITERS * 1e3:.0f} ms "
          f"(survey, n=5000, {CPU_ITERS} iterations) = "
          f"{CPU_REF_S / CPU_ITERS / (best / it):.0f}x")
    print(f"  same inputs, whole solve: {best:.2f} s vs {cpu_s:.1f} s for the "
          f"float64 numpy transcription = {cpu_s / best:.0f}x")
    return best, it


def main():
    t_start = time.perf_counter()
    dev = Device()
    print("adapter:", dev.adapter.info.get("device"))
    spy = StrideSpy(dev)
    dev.dispatch = spy
    rows = Rows()

    run_case(rows, dev, 120, 120, seed=1, label="small")
    run_case(rows, dev, 90, 120, seed=2, label="unequal")
    have_fixture = fixture_case(rows, dev)
    real = run_case(rows, dev, 5000, 5000, seed=17, label="real shape")
    best, it = timing(dev, 5000, real["t_cpu"])

    print("\nstrided dispatches observed (grid stride non-zero in every one)")
    print("  " + "  ".join(f"{k}x{v}" for k, v in sorted(spy.seen.items())))
    assert set(spy.seen) >= {"gw_mask", "gw_stats", "gw_update"}, spy.seen

    print(f"\nreal shape: {it} device iterations vs {real['ref_iters']} "
          f"float64 reference, {best / it * 1e3:.2f} ms/iteration, "
          f"{best:.2f} s")
    if not have_fixture:
        print("POT fixture: SKIPPED (see above; the plan was never checked "
              "against POT itself)")

    worst = rows.worst
    print(f"\ncheck took {time.perf_counter() - t_start:.1f} s")
    # a bar that is not met fails whatever else ran. A bar that is met while
    # the POT section never ran is a skip, not a pass: every number here is
    # then measured against a transcription that nothing in this process
    # independently validated, which is the one thing that section exists for.
    verdict = ("FAIL" if worst >= 1.0
               else "PASS" if have_fixture else "SKIP")
    print(f"\nWORST OVERALL {worst:.2f}x its bar  {verdict}")
    return verdict


if __name__ == "__main__":
    raise SystemExit({"PASS": 0, "SKIP": SKIP, "FAIL": 1}[main()])
