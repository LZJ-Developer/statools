"""POT's semi-relaxed fused Gromov-Wasserstein solver on the wgpu path.

Upstream is POT 0.9.7: ``gromov/_semirelaxed.py``
``semirelaxed_fused_gromov_wasserstein``, ``optim.py`` ``semirelaxed_cg`` ->
``generic_conditional_gradient``, ``gromov/_utils.py`` ``tensor_product`` /
``gwggrad`` / ``gwloss`` / ``init_matrix_semirelaxed`` and
``solve_semirelaxed_gromov_linesearch``. It is what STAMO's ``FGWOT_mapping``
calls once per run: 136.3 s of float64 BLAS at n=5000, 63 CG iterations. Here
one iteration is 25.8 ms at that shape (23.2 of it the two n^3 products), a
solve of 121 iterations is 3.36 s, and the float64 transcription of the same
call on the same inputs takes 183.8 s in ``check_gw.py``.

The transcription, with ``square_loss`` and symmetric C1/C2 (POT's own test):

    c1v[i] = sum_k C1[i,k]**2 p[k]            constC = outer(c1v, ones_n2)
    r(G)   = (sum_i G[i,:]) @ fC2t            the marginal product's row
    f(G)   = sum((c1v_i + r_j - 2 P_ij) G_ij)      P = (C1 @ G) @ C2.T
    df(G)  = 2 (c1v_i + r_j - 2 P_ij)
    Mi     = (1-alpha) M + alpha df(G)
    Gc     = row-min mask of Mi, each row holding p_i/|row's minimisers|
    a      = alpha sum((r(dG)_j - 2 (C1 dG C2.T)_ij) dG_ij)
    b      = sum(M dG) + alpha (sum((r(dG)-2 C1 dG C2.T)_ij G_ij)
                                + sum((r(G)-2 P_ij) dG_ij))
    step   = argmin_{x in [0,1]} a x^2 + b x          cost += a step^2 + b step
    G      += step (Gc - G)

Two things this module decides, both forced by the device having no float64:

* **The cost is followed through the increment, not by differences.** POT
  sets ``cost_G = cost_G + a*alpha**2 + b*alpha`` and then reads
  ``abs(cost_G - old_cost_G)``. In float64 that difference *is* the increment;
  in float32 it is a difference of two numbers of size ``|cost|``, whose own
  rounding (6e-8 relative) is 60x ``tol_abs`` and larger than ``tol_rel``. So
  the criterion is evaluated on the increment itself -- the same quantity,
  computed the way POT's arithmetic makes it available -- and the running
  cost is only the relative test's denominator. When the closed form returns
  step 0 (which is how these runs actually stop, in float64 too) the increment
  is exactly 0 and the stop is exact.

* **The plan's product ``P = (C1 @ G) @ C2.T`` is carried by the step, not
  recomputed.** ``G`` and ``P`` share the same convex combination, so
  ``P_new = P + step (C1 (Gc-G) C2.T)`` needs one axpy over an array that was
  just computed for the line search instead of a second pair of n^3 products.
  That is 2 products per iteration rather than 4: measured at n=5000, 23.2 ms
  of the 25.8 ms iteration instead of 45 ms. The price is that ``P`` carries
  the roundings of its own update (121 steps at 6e-8 is 7e-6 relative, below
  the 5000-term f32 dot product's own 1e-5) rather than being re-rounded each
  iteration. ``r`` is *not* carried: it is a 25M-flop vector product, cheap
  enough to recompute from ``G`` exactly every iteration.

A fourth difference is the readback: the stop criterion needs a scalar, and
one sync per iteration would be one pipeline flush per iteration. The criterion
is computed on the device, one slot per iteration, and read every ``k``
iterations (``solve(k=...)``). Iterations are honoured exactly at the chunk
boundary, so the plan can be up to k-1 iterations past the one that met the
criterion. In practice it is not: these runs meet the criterion on a step of
exactly 0 -- the closed form's clamp to the interval -- and a zero step is
absorbing (the next iteration sees the same ``df``, the same ``Gc`` and the
same coefficients), so the extra iterations are exact no-ops. Measured at
n=5000: k = 1, 2, 3, 4, 8 all return the same plan, bit for bit. The *reported*
iteration count is the iteration that met the criterion, so it stays
comparable to POT's.

Everything resident: buffers are allocated once per shape, one encoder per CG
iteration, no host sync inside an iteration.
"""
