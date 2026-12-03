"""stalocator: the adversarial domain-translation core, slice by slice.

Vendored (``STALocator/networks.py``, ``model.py``, ``train.py``). The pieces
ported here are the three the integration branch is built out of:

* ``discriminator`` (networks.py:46-65): x(20) -> 512 relu -> 512 relu -> 1,
  every W and b N(0, 0.1), and ``torch.clamp(score, -50, 50)`` *inside* the
  forward -- so the tensor the loss sees is post-clamp and its backward is
  exactly zero outside ``[-50, 50]``.
* the two GAN regimes of ``model.py:215-225``: warm-up (j <= 5) is
  ``mean(log(1 + exp(-s))) + mean(log(1 + exp(+s)))`` with no margin; after
  that each score is first clamped to ``[-5, 5]`` and the clamp's backward is
  again zero outside the band. This module drives one D on two inputs, which
  is exactly ``loss_D_A`` (``D_A(x_A)`` and ``D_A(x_BtoA)``).
* the ordering ``model.py:227-228`` then ``252-260``: D takes its Adam step,
  and the generator's term re-forwards the *updated* D. The check's witness
  measures how far the post-step score and input gradient move, so a port
  that evaluated the generator's term against the pre-step D cannot pass.

Two more independent slices, forward-only, because their kernels are new
wiring rather than new math:

* ``trans_plan_b`` (train.py:30-73): scipy's correlation/cosine cost in
  float64, cast to float32, ``P = exp(-cost/reg)``, then *exactly* ten
  alternating normalisations in the linear domain, ``p_t`` before ``p_s``.
  Not a converged Sinkhorn and not a log-domain one; both would be a
  different (more correct, wrong) plan.
* ``sliced_wasserstein_distance`` (train.py:75-138): 500 projections from
  numpy's ambient RNG, sort each projection's two point clouds, mean of the
  squared differences over ``K * batch``. The gradient rides back through
  both sorts' permutations.

The generator half is ``MLP`` plus ``JointStep``:

* ``encoder`` and ``generator`` (networks.py:10-44) are one net shape --
  ``relu(x @ W1.T + b1) @ W2.T + b2``, W then b N(0, 0.1), 512 hidden, no
  activation on the output. One ``MLP`` class serves all four (E_A, E_B, G_A,
  G_B) because ``n_latent == npcs``.
* ``JointStep`` is one iteration of ``Model.train``'s integration phase
  (model.py:194-263): the eight generator-side forwards, ``loss_D`` backwards
  and stepped, then ``loss_G = lamGAN*GAN + lamcos*cos + lamAE*AE +
  lamLA*LA + lamSWD*SWD`` backwards through the *updated* discriminators and
  stepped by the second Adam. Every per-element kernel it needs (MSE, cosine,
  colsum, wadd) is core's; the two modules it drives are ``Discriminator`` and
  ``SlicedW``/``OTPlan`` above, unchanged.

The float64 reference lives in ``check_stalocator.py``; nothing here imports
torch, scipy or POT.
"""


SITE_ENC = (1000, 500, 50, 10)     # networks.py:73-75
SITE_DEC = (10, 50, 500, 1000)     # networks.py:100-103
