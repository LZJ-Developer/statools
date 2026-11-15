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

    print(f"\nWORST OVERALL {worst:.2e}  PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
