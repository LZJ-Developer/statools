"""The dispatch guard: an over-cap or zero-stride dispatch must raise, not hang.

Two failures this port has hit at tutorial scale, neither visible at the
scale the numeric checks use:

* more than 65,535 workgroups in one dimension -- WebGPU's cap. The kernels
  sized at ``(elements + 63) // 64`` only break past 4,194,240 elements;
* a grid-strided kernel dispatched with the stride left at zero. WebGPU
  reports that as nothing at all: the queue simply stops, and a check run by
  hand looks like a slow one.

``Device.dispatch`` now names the kernel and refuses both. This checks that it
does, for the generic kernels and for a module shader whose stride lives in a
non-default uniform slot (``sd_tr``), and that the same dispatch goes through
when the stride is real -- a guard that refuses everything is not a guard.

The last case is the kernel that strided *itself* rather than making its
callers do it: ``tri`` runs one workgroup per triplet, so its stride counts
workgroups and sits in slot 4. A 200,000-triplet set (3x the cap) must come
back with the same gradient as the float64 reference.

Then the one hazard ``dispatch`` cannot refuse, only avoid: one bind group
dispatched twice in a pass with different uniforms. Every uniform write lands
before the pass runs, so the second dispatch would silently apply to both; the
per-pass pool in ``Device._bind`` is what stops that, and ``dw_reduce``'s
``acc`` flag makes the difference observable with the buffers held fixed.

The last case is the cache key itself: a throwaway scope per call must not
leave the bind group keyed on a dict address that CPython will hand to the
next dict.
"""
from statools.kernels.core import Device, U

CAP = 65535


def _raises(dev, name, bufs, uniform, groups, want):
    try:
        dev.dispatch(None, name, bufs, uniform, groups)
    except ValueError as exc:
        if want not in str(exc):
            raise AssertionError(f"{name}: raised {exc!r}, wanted {want!r}")
        return str(exc)
    raise AssertionError(f"{name}: dispatched {groups} groups without raising")


def main():
    dev = Device()
    ln = 4_200_000                      # the first size whose groups exceed CAP
    dev.register({"ta": dev.buf(ln), "tb": dev.buf(ln)})
    a, b = "ta", "tb"
    print(f"{ln} elements -> {(ln + 63) // 64} groups, cap {CAP}")

    # 1. over the cap
    msg = _raises(dev, "vadd", [a, b], U(ln, 0, 65536), (ln + 63) // 64, "cap")
    print(f"  over-cap vadd refused: {msg}")

    # 2. at the cap, with the stride left at zero
    groups = CAP
    msg = _raises(dev, "vadd", [a, b], U(ln, 0, 0), groups, "zero grid stride")
    print(f"  zero-stride vadd refused: {msg}")

    # 3. and it goes through when both are right
    stride = groups * 64
    enc = dev.create_command_encoder()
    cp = dev.pass_(enc)
    dev.dispatch(cp, "vadd", [a, b], U(ln, 0, stride), groups)
    cp.end()
    dev.submit(enc)
    print(f"  vadd at {groups} groups, stride {stride}: dispatched")

    # 4. a module shader whose stride is in slot 3 (sd_tr: a = total, b = M,
    #    c = N, d = stride) -- STRIDED's source scan cannot see p.d
    from statools.kernels import stadiffuser
    stadiffuser.attach(dev)
    m, n = 2048, 2048
    total = m * n
    dev.register({"sa": dev.buf(total), "sb": dev.buf(total)})
    src, dst = "sa", "sb"
    msg = _raises(dev, "sd_tr", [src, dst], U(total, m, n, 0),
                  (total + 63) // 64, "zero grid stride")
    print(f"  zero-stride sd_tr refused: {msg}")

    # 5. the other side of the guard: `tri` takes one workgroup per triplet and
    #    strided itself (slot 4), so a triplet set above the cap runs in passes
    #    instead of raising. Twelve DLPFC sections at k=100 give ~470k triplets
    #    (7.2x the cap) and used to die on the dispatch.
    import numpy as np

    from statools.kernels.staligner import Triplets, reference

    rng = np.random.RandomState(0)
    n, L, T = 64, 8, 200_000
    z = rng.randn(n, L).astype(np.float32)
    a_i = rng.randint(n, size=T)
    p_i = rng.randint(n, size=T)
    n_i = rng.randint(n, size=T)
    tri = Triplets(dev, z, a_i, p_i, n_i, tag="tri_probe")
    tri.grad(z)
    worst = float(np.abs(tri.dz() - reference(z, a_i, p_i, n_i)[1]).max())
    print(f"  tri swept {T} triplets ({T / CAP:.1f}x the cap) over "
          f"{min(CAP, T)} groups: |dz - reference| {worst:.2e}")
    if worst > 1e-5:
        print(f"\nWORST OVERALL {worst:.2e}  FAIL")
        return 1

    # 5b. stamo's gather is one workgroup per row, so its row stride is the
    #     workgroup count -- not `grid()`'s element stride. Both get past the
    #     cap check; only one fills every row. The first attempt at the
    #     striding change used the element stride and left every row past the
    #     first zero, which no cap guard can see: the values are the check.
    import numpy as np

    from statools.kernels import stamo as stamo_kernels

    stamo_kernels.attach(dev)
    rows, cols, n_src = 111_648, 2, 64       # 1.7x the cap in rows
    src = np.random.RandomState(1).randn(n_src, cols).astype(np.float32)
    idx = (np.arange(rows) % n_src).astype(np.uint32)
    dev.register({"ga": dev.up(idx), "gs": dev.up(src),
                  "go": dev.buf((rows, cols))})
    groups, _ = dev.grid(rows)
    enc = dev.create_command_encoder()
    cp = dev.pass_(enc)
    dev.dispatch(cp, "gath", ["ga", "gs", "go"], U(rows, cols, groups), groups)
    cp.end()
    dev.submit(enc)
    worst = float(np.abs(dev.read("go", (rows, cols)) - src[idx]).max())
    print(f"  gath swept {rows} rows ({rows / CAP:.1f}x the cap) over "
          f"{groups} groups: |O - S[IDX]| {worst:.2e}")
    if worst > 0:
        print(f"\nWORST OVERALL {worst:.2e}  FAIL")
        return 1

    # 6. one bind group, two uniforms, one pass. `queue.write_buffer` is a
    #    queue operation, so every uniform written while an encoder is open
    #    lands before that encoder runs; a key dispatched twice with different
    #    values needs two uniform buffers or both see the last write. That
    #    held stamapper's LayerNorm gamma gradient at "previous step + this
    #    step's second application" for every step of training, and a single
    #    call could not see it. dw_reduce is the probe because its `acc` flag
    #    changes the answer with the buffers held fixed: from 1.0, a store of
    #    2.0 then an add of 2.0 gives 4.0, where both-add gives 5.0 and
    #    both-store gives 2.0.
    import numpy as np

    rm, rn = 64, 64
    dev.register({"pr": dev.buf(2 * rm * rn), "cr": dev.buf(rm * rn)})
    dev.queue.write_buffer(dev.get("pr"), 0,
                           np.ones(2 * rm * rn, np.float32).tobytes())
    dev.queue.write_buffer(dev.get("cr"), 0,
                           np.ones(rm * rn, np.float32).tobytes())
    groups, stride = dev.grid(rm * rn)
    enc = dev.create_command_encoder()
    cp = dev.pass_(enc)
    dev.dispatch(cp, "dw_reduce", ["pr", "cr"], U(rm * rn, 2, 0, stride), groups)
    dev.dispatch(cp, "dw_reduce", ["pr", "cr"], U(rm * rn, 2, 1, stride), groups)
    cp.end()
    dev.submit(enc)
    got = float(dev.read("cr", (rm * rn,)).max())
    print(f"  store then add in one pass: {got:.1f} (4.0 is per-dispatch "
          f"uniforms; 5.0 is both-add, 2.0 is both-store)")
    if abs(got - 4.0) > 1e-5:
        print(f"\nWORST OVERALL {abs(got - 4.0):.2e}  FAIL")
        return 1

    # 7. a throwaway scope per call, which is what every tools/ probe does.
    #    The bind-group cache must key on the resolved buffers and not on
    #    `id(scope)`: CPython reuses a freed dict's address, and a stale entry
    #    then binds the previous call's buffers. A loop over one shape used to
    #    come back zero for two calls in three. vadd is O += E, so the answer
    #    is `a8 + 1` into the same buffer every time.
    a8 = np.arange(64, dtype=np.float32)
    want = a8 + 1.0
    bad = 0
    for _ in range(16):
        scope = {"va": dev.up(a8), "vb": dev.up(np.ones(64, np.float32))}
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        dev.dispatch(cp, "vadd", ["va", "vb"], U(64, 0, 64), 1, scope=scope)
        cp.end()
        dev.submit(enc)
        if np.abs(dev.read("va", (64,), scope) - want).max() > 0:
            bad += 1
    print(f"  16 calls through throwaway scopes: {bad} wrong")
    if bad:
        print(f"\nWORST OVERALL {bad}  FAIL")
        return 1

    print(f"\nWORST OVERALL {worst:.2e}  PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
