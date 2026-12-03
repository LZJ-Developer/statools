"""stacame's two numeric pieces on the wgpu path: the RBF-kernel MMD that
contrasts one species' cells with the cells outside it, and the multi-class
discriminator of the GAN domain-confusion term.

Upstream is ``STACAME/STACAME.py`` ``RBF``, ``MMDLoss`` (lines 13-46) and
``MultiClassDiscriminator`` (lines 305-325), called from ``joint_train`` (lines
620-738). Both are cast to float32 and resident: buffers are allocated once,
one call is one encoder, and nothing is read back inside a call.

MMD.  For X (n x d) and Y (m x d), Z = vstack([X, Y]) and N = n + m::

    d2      = clamp(norms_i + norms_j - 2 z_i.z_j, min=0)      (cdist, mm form)
    bw      = sum(d2) / (N^2 - N)                              (a constant)
    K_ij    = sum_k exp(-d2_ij / (bw * 2**(k-2))),  k = 0..4
    value   = mean(K[:n,:n]) - 2 mean(K[:n,n:]) + mean(K[n:,n:])

and the gradient flows to both X and Y. Three decisions the upstream text does
not spell out, all of them upstream's own:

* **The bandwidth is detached.**  ``RBF.get_bandwidth`` reads
  ``L2_distances.data``, so autograd sees a constant: no derivative runs
  through ``bw``. This port computes ``bw`` on the device and treats it the
  same way. A real MMD bandwidth is a hyperparameter, not a parameter, so this
  is also the mathematically intended reading -- but it *is* a choice, and the
  check's central-difference witness freezes ``bw`` at the base point to
  differentiate the same function autograd does.
* **The clamp is torch's.**  ``cdist`` takes the mm form above ~25 samples, so
  ``d2`` is a difference of two big positive numbers and comes out negative
  (by a rounding step) for points that nearly coincide -- the diagonal is the
  common case. ``clamp(min=0)`` fixes the *forward*, and its backward is zero
  wherever it fired; that is what this port does: the gradient coefficient
  matrix is zeroed wherever the clamped ``d2`` is exactly 0. Two consequences
  are worth stating. A clamped pair contributes ``K = 5`` to the value but no
  gradient, and at the exact boundary ``d2 == 0`` the two conventions (torch's
  ``>= min`` and this ``> 0``) differ only on pairs whose difference vector is
  itself zero, i.e. by roundoff.
* **The gradient's two coefficients, and the value's asymmetry.**  The value
  is not symmetric between the two cross halves: ``MMDLoss.forward`` writes
  ``K[:n, n:]`` and ``mean``s it once, so the ``(n:, :n)`` half is in no term.
  Differentiating then gives, for a row p in X and summing over q,
  ``c = -4/n^2`` for q in X and ``c = +4/(n m)`` for q in Y -- and the same
  ``+4/(n m)`` for p in Y, q in X, because each endpoint of a cross pair moves
  in its own half of one term. So the coefficient matrix is symmetric where
  the value's weight matrix is not, and both blocks of the gradient must be
  filled. The factor 4 on a same-block pair is likewise the *two* endpoints of
  two terms. Since ``dx_p = sum_q c_pq G_pq (z_p - z_q)`` is
  ``S_p z_p - (C @ z)_p`` with ``S_p = sum_q c_pq G_pq``, the diagonal of
  ``C`` is written as ``-S_p`` and ``-C @ z`` *is* ``dx``: one strided GEMM
  instead of a second reduction pass.

Discriminator.  ``h = relu(x @ W1.T + b1)``, ``logits = h @ W3.T + b3`` with
``W1`` (256, n_in) and ``W3`` (n_classes, 256), both drawn ``normal(0, 0.1)``
in upstream's order (W then b, layer 1 then layer 3). The loss is
``F.cross_entropy``'s mean over rows and the optimiser is Adam(lr=1e-3,
weight_decay=1e-3). ``step`` runs all of it in one encoder.

``dz`` is the other half of the trainer's contract: upstream backprops the
discriminator loss through the *live* ``z`` with ``retain_graph=True`` and then
applies that same gradient with the *generator's* optimiser (``joint_train``
lines 721-726 -- the comment there records that detaching was tried and
reverted). So the backward leaves ``dL/dz`` in the ``dz`` buffer, at the
parameter gradients' own scope, for the generator's backward to consume; it is
overwritten on each call and the caller accumulates it where it wants the
gradient to land.
"""
