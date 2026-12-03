"""STAMO's training step on the wgpu path.

Upstream is ``STAMO/models/stamo.py`` ``STAMOTrainer.compute_losses`` (349),
``train_step`` (495) and ``fit`` (948), with the layers in ``models/sc.py`` and
the distributions in ``models/prob.py`` / ``num.py``.  One call is
``STAMOTrainer.train_step``: the modality discriminator takes one step on its
own adversarial loss, and the generator then reads the discriminator it now
faces -- so the discriminator is computed, stepped, and computed again.

The model, float32, for modality ``k`` (``x2u[k] = sc.STAGATE``)::

    xp0  = rep @ W0
    a    = softmax over j of sigmoid(a1h[i] + a2h[j]), masked to adj[i, j] > 0
    out0 = a @ xp0 ;  h = dropout(bn(leaky0.2(out0)))
    loc  = attn_loc(h) ;  pre = attn_std(h) ;  std = softplus(pre) + EPS
    z    = loc + std * eps ;  usamp = z[:batch] ;  l = x.sum(1)

    mu   = softmax(scale * (usamp @ v_sub.T) + bias, dim=1) * l
    nll  = -mean NegativeBinomial(theta, logits=log(mu + EPS) - log theta)
    kl   = KL(N(loc, std) || N(0, 1)).sum(1).mean() / n_features

    vsamp = guidance graph encoder ;  g_nll = Bernoulli on the guidance edges
    cos   = 1 - cosine(usamp_k, the paired mean over modalities)
    gate  = -log sigmoid(<z_s, z_t>) on the spatial edges, and the negatives

    vae = lam_data * sum_k w_k (nll_k + lam_kl kl_k)
        + lam_graph * K * (g_nll + lam_kl g_kl)
        + lam_cos * cos + lam_gate_rec * sum_k gate_k
    gen = vae - lam_align * dsc
    two RMSprop updates: one for the discriminator, one for everything else

Per call, in upstream's order:

* ``forward`` -- every encoder, both NB decoders, the guidance graph encoder,
  the guidance/spatial edge losses, the paired cosine and the discriminator's
  first pass.  Nothing is read back;
* ``dsc_step`` -- the adversarial loss's backward and the discriminator's
  RMSprop update;
* ``backward`` -- the discriminator's second pass on its updated weights (the
  source of the gradient that reaches the encoders), the generator backward,
  and the RMSprop update of every other parameter.

Everything resident: buffers are allocated once, a step is a handful of submits
over them, and there is no gradient norm to reduce -- torch's ``RMSprop`` has no
clip and the trainer passes no ``max_norm``.

What is *not* ported, and why:

* ``u2c`` / ``sup_loss`` / ``lam_sup`` -- a linear cell-type classifier on the
  latents whose target labels are data.  ``u2c is None`` in the tutorial (no
  ``use_cell_type``), so the term is 0 there; it is not ported at all;
* ``normalize_u`` -- an L2 normalisation of the latents before the decoder, off
  by default (``compile`` passes ``False``);
* ``lam_joint_cross`` / ``lam_real_cross`` -- upstream's terms are commented
  out inside ``compute_losses`` and never added to ``vae_loss``;
* BatchNorm's *running* statistics: training reads batch statistics, which is
  what the loss and every gradient use; ``running_mean``/``running_var`` are
  eval-only buffers and are not updated here;
* the random draws.  torch draws dropout masks and the reparameterisation noise
  from its ambient RNG, and redraws them for the discriminator's second pass;
  this port holds one resident set of masks and one noise array, drawn on the
  host and passed in, so a step is reproducible and the backward reads the eps
  its forward used.  ``resample`` replaces them;
* the ``align_burnin`` noise draw.  The burn-in factor itself *is* applied:
  ``anneal`` and ``noise`` reproduce ``compute_losses`` 400-411 when the
  caller supplies the draw.

The host side of the trainer is ported below (numpy, no torch), because it is
the same code for every dataset: ``rna_anchored_guidance_graph`` builds the
guidance graph the graph encoder reads; ``Guidance``/``edge_triplets`` turn it
into the edge triplets ``GraphDataset`` samples from; ``AnnDataset`` and
``GraphDataset`` are the minibatch collate -- the one-hop neighbour expansion,
the graph's negative sampling, the shared view with its paired mask; ``fit`` is
``Trainer.fit`` with STAMO's plugins -- the epoch order, the graph loader's
cycling, the ``anneal_at`` schedule, the learning-rate reductions and the
early-stopping checkpoint/restore; and ``Trainer`` is the per-step half a loop
drives -- the parameters and the two RMSprop moments carried across step
objects, with each step's host draws taken from ``step_noise``, keyed by the
step index.  What stays the caller's is data preparation: HVG selection,
LSI/PCA, the spatial neighbour graph, and (for a caller driving ``Step``
directly) the per-step random draws.

The one split inside a step: upstream encodes the guidance graph over *all*
its edges (``self.eidx``/``self.enorm``, installed by ``fit``) while the graph
loss scores only the minibatch's edges (``format_data``), and its comment at
stamo.py 402-403 says so.  ``Step`` keeps the two apart: ``guidance`` is the
encoder's set, ``loss_edges`` the loss's, each with its own reverse graph.
``Trainer`` is what a loop drives: ``set_graph`` stores the whole graph,
``train_step`` builds a step from a data fetch and a graph fetch, and the
parameters and RMSprop moments it reads back seed the next step.  A one-step
check may hand one set to both (``loss_edges`` defaults to ``guidance``), which
is correct only when the minibatch is the whole graph.

``anchor_pairs`` is the stage-2 piece between pretrain and fine-tune: STAMO's
``utils.FGWOT_mapping`` (1186) builds the semi-relaxed fused
Gromov-Wasserstein problem from the spatial coordinates and the pretrain
embeddings, solves it, and pairs each source spot with the argmax target,
dropping repeated targets.  It is composed from ``gw.SemirelaxedFGW``.

``check_stamo.py`` is the acceptance test for the step: every loss term, every
forward tensor, every parameter gradient and one whole update's parameter
deltas against a float64 reference written from the upstream source.
``check_stamo_loop.py`` is the acceptance test for the host side: the guidance
graph and the collate against upstream's own functions, the schedule and the
epoch loop against a float64 transcription, and one full epoch's parameter
trajectory.
"""


EPS = 1e-7          # STAMO/num.py EPS


# The STAMOModel class attributes that turn a protocol into epochs
# (stamo.py 777-780).  They are "effective optimization progress", so the
# AUTO formulas divide them by the learning rate and the epoch's batch count.
GRAPH_BATCHES = 32
ALIGN_BURNIN_PRG = 8.0
MAX_EPOCHS_PRG = 48.0
PATIENCE_PRG = 4.0
REDUCE_LR_PATIENCE_PRG = 2.0
