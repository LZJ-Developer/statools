"""stamapper: where one whole-graph step goes, module by module and then by
the two kernel families that carry the edge list.

Golden shape (runs/run-stamapper-1792947879519): 32,340 obs nodes (31,340
spots + 1,000 reference cells), 152 genes, express 1,890,723 / similar_to
220,196 (the run's DGL-Heterograph summary), h_dim 512, 12 heads, 12 classes.

The step is five calls: embed.forward, hidden.forward, head.run (forward and
backward), hidden.backward, embed.backward, then one Adam per module. The
edge-carried work is `sm_rsum` (one pass per relation per application) and the
head's attention over the 1.89M expressed_by edges; the node-carried work is
a (32,340 x 512 x 512) GEMM per relation per application. This times both
families on their own so the budget is measured, not inferred.

    python -m tools.ablate_stamapper
"""
import time

import numpy as np

from statools.kernels.core import Device, U
from statools.kernels.stamapper import CGGC


def timed(label, fn, reps=3, batches=5):
    for _ in range(2):
        fn()
    dev = timed.dev
    dev.sync()
    xs = []
    for _ in range(batches):
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        dev.sync()
        xs.append((time.perf_counter() - t0) / reps * 1e3)
    xs.sort()
    print(f"  {label:<34}{xs[len(xs) // 2]:9.2f} ms", flush=True)
    return xs[len(xs) // 2]


def count(label, fn, dev):
    d, s = dev.dispatch, dev.submit
    n_d, n_s = [0], [0]

    def dispatch(*a, **k):
        n_d[0] += 1
        return d(*a, **k)

    def submit(*a, **k):
        n_s[0] += 1
        return s(*a, **k)

    dev.dispatch, dev.submit = dispatch, submit
    try:
        fn()
        dev.sync()
    finally:
        dev.dispatch, dev.submit = d, s
    print(f"  {label:<34} {n_d[0]:4d} dispatch  {n_s[0]:3d} submit")


def build():
    n_cell, n_gene, n_class, H, heads = 32340, 152, 12, 512, 12
    rng = np.random.RandomState(0)
    X = rng.rand(n_cell, n_gene).astype(np.float32)
    n_obj = 1890723
    c = rng.randint(0, n_cell, n_obj).astype(np.int64)
    g = rng.randint(0, n_gene, n_obj).astype(np.int64)
    src = rng.randint(0, n_cell, 220196).astype(np.uint32)
    dst = rng.randint(0, n_cell, 220196).astype(np.uint32)
    keep = src != dst
    loop = np.arange(n_cell, dtype=np.uint32)
    src = np.concatenate([src[keep], loop])
    dst = np.concatenate([dst[keep], loop])
    loop_g = np.arange(n_gene, dtype=np.int64)
    edges = {
        "express": ("cell", "gene", c, g),
        "self_loop_cell": ("cell", "cell", np.arange(n_cell), np.arange(n_cell)),
        "expressed_by": ("gene", "cell", g, c),
        "similar_to": ("cell", "cell", src.astype(np.int64),
                       dst.astype(np.int64)),
        "self_loop_gene": ("gene", "gene", loop_g, loop_g),
    }
    y = rng.randint(0, n_class, n_cell).astype(np.uint32)
    w = np.full(n_class, 1.0 / n_class, np.float32)
    dev = Device()
    m = CGGC(dev, n_cell, n_gene, n_gene, H, heads, n_class, edges,
             seed=1234, eps=0.1, slope=0.05, lr=3e-4, wd=1e-2)
    m.set_inputs(X, y, w)
    return m, dev, (n_cell, n_gene, n_obj, H, heads)


def main():
    m, dev, (nc, ng, e, H, NH) = build()
    timed.dev = dev
    m.run()
    dev.sync()

    print("phase (one whole-graph step)")
    t_embed = timed("embed.forward", m.embed.forward)
    t_hidden = timed("hidden.forward (2 apps, 5 rels)", m.hidden.forward)
    t_head_f = timed("head.run(stop='forward')",
                     lambda: m.head.run(stop="forward"))
    t_head = timed("head.run() forward+backward", m.head.run)
    t_hb = timed("hidden.backward", lambda: m.hidden.backward(
        dout_gene="sm_dh_gene", dout_cell="sm_dh_cell"))
    t_eb = timed("embed.backward", lambda: m.embed.backward(
        dout_gene=m.hidden.din_gene, dout_cell=m.hidden.din_cell))
    t_up = timed("update (3 Adam)", m.update)
    timed("full run()", m.run)
    print(f"  {'sum of phases':<34}"
          f"{t_embed + t_hidden + t_head + t_hb + t_eb + t_up:9.2f} ms")
    print(f"  head backward (run - forward)       {t_head - t_head_f:9.2f} ms"
          f"   [difference, diagnostic only]")

    print("\ndispatches per phase")
    count("embed.forward", m.embed.forward, dev)
    count("hidden.forward", m.hidden.forward, dev)
    count("head.run()", m.head.run, dev)
    count("hidden.backward", lambda: m.hidden.backward(
        dout_gene="sm_dh_gene", dout_cell="sm_dh_cell"), dev)
    count("embed.backward", lambda: m.embed.backward(
        dout_gene=m.hidden.din_gene, dout_cell=m.hidden.din_cell), dev)

    print("\nmicro: the node-side GEMM (32,340 x 512 x 512) and the edge-side "
          "aggregation")
    hb = m.hidden.b

    def gemm():
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        dev.gemm(cp, "h0_agg_eb", "h_W_eb", "h0_aw_eb", nc, H, H,
                 A=(H, 1), B=(H, 1), scope=hb)
        cp.end()
        dev.submit(enc)

    tg = timed("gemm 32340x512x512 (one rel, one app)", gemm)
    fl = 2.0 * nc * H * H / 1e12
    print(f"  -> {fl / (tg / 1e3):6.1f} TFLOP/s")

    def gemm_dw():
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        # dW = agg^T @ daw: the contraction is over the 32,340 nodes, and A is
        # read transposed -- the shape the survey's 2.9 GEMM found at
        # 1.9 TFLOP/s.
        dev.gemm(cp, "h0_agg_eb", "h0_daw_eb", "gh_W_eb", H, H, nc,
                 A=(1, H), B=(H, 1), scope=hb)
        cp.end()
        dev.submit(enc)

    tdw = timed("gemm dW 512x512x32340 (A transposed)", gemm_dw)
    print(f"  -> {fl / (tdw / 1e3):6.1f} TFLOP/s")

    def gemm_dagg():
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        dev.gemm(cp, "h0_daw_eb", "h_W_eb", "h0_dagg_eb", nc, H, H,
                 A=(H, 1), B=(1, H), scope=hb)
        cp.end()
        dev.submit(enc)

    tda = timed("gemm dAgg 32340x512x512", gemm_dagg)
    print(f"  -> {fl / (tda / 1e3):6.1f} TFLOP/s")

    for rel, n_dst in (("ex", ng), ("eb", nc)):
        def agg(rel=rel, n_dst=n_dst):
            enc = dev.create_command_encoder()
            cp = dev.pass_(enc)
            gr, stride = dev.grid(n_dst * H)
            dev.dispatch(cp, "sm_rsum",
                         [f"h_{rel}_SRC", f"h_{rel}_SD", f"h_{rel}_ED",
                          "e_out_cell" if rel == "ex" else "e_out_gene",
                          f"h0_agg_{rel}"], U(n_dst, H, stride, 0), gr,
                         scope=hb)
            cp.end()
            dev.submit(enc)
        ta = timed(f"sm_rsum {rel} ({e} edges -> {n_dst} nodes)", agg)
        print(f"  -> {e * H / 1e9 / (ta / 1e3):6.1f} Gedgecol/s")

    hbd = m.head.b

    def score():
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        gr, stride = dev.grid(e * NH)
        dev.dispatch(cp, "sm_score", ["EL", "ER", "SRC", "DST", "S"],
                     U(e, NH, stride), gr, scope=hbd)
        cp.end()
        dev.submit(enc)

    tsc = timed(f"sm_score ({e} edges x {NH} heads)", score)
    print(f"  -> {e * NH / 1e9 / (tsc / 1e3):6.1f} Gedge/s")


if __name__ == "__main__":
    main()
