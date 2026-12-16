"""SEAREG's two-layer LightGCN and its sampled, grouped BPR.

Upstream, read from ``seareg/``:

* ``model.py:LightGCN.propagate`` -- two sparse matmuls over the
  symmetric-normalised spot/peak block adjacency, plus two additive terms:
  ``u += r_spatial * S u`` on the spot half and ``p += r_dna * (D [p; k])`` on
  the peak half, where ``S`` is the spatial graph, ``D`` the peak/motif block
  adjacency of the motif matrix and ``k`` the motif table. There are no
  weights, no activations and no norm layers: the parameters are three
  embedding tables, so the backward is the same matmuls in the transposed
  order.
* ``loss.py:_edge_sums`` -- the sampler lays triplets out group-major, ``pn_r``
  triplets sharing one (user, positive) pair; the loss sums
  ``-log sigmoid(<u, p+> - <u, p->) * w`` plus the weighted ego L2 on the
  *initial* tables and a motif-degree-weighted L2 on the motif table.
* ``train.py`` -- Adam on all three tables, global gradient clip 0.5, and
  ``clip_motif_rows`` after the step.
* ``_cuda_scoring.py`` -- the fused Triton kernel the tutorial run uses. It is
  the bar for the scoring kernel here, and it needs
  ``torch.are_deterministic_algorithms_enabled()`` to be false because its peak
  gradients are float atomics.

What is different here, and why. The four BPR gradients are not four scatter
kernels: each is a weighted sum over rows,

    dp-  += -ds_t        * u[user_t]
    dp+  += (sum_r ds_r) * u[user_g]
    du   += (sum_r ds_r) * p[pos_g]  -  sum_r ds_t * p[neg_t]

so they are four sparse matmuls over edge lists of the triplets themselves,
through the same kernel as the forward propagation. That kernel owns each
destination row in exactly one workgroup, so no float atomics are needed and a
run repeats bit for bit -- unlike the Triton path, whose peak gradients are
atomics. The gradient clip is a two-pass sum of squares on the device; nothing
but the final embedding export is read back.

Not covered yet: the multislice model (``multislice/``) and the
streamed/checkpointed loss backends. They are different passes, not different
arithmetic.

Measured at P22 tutorial scale (32.8M positives, 6M triplets per epoch, d=64):
see ``tools/microbench/bpr_bench.py`` for the standalone numbers and
``tests/check_seareg.py`` for the diff test against float64 numpy.
"""

HDR = r"""
struct P { a: u32, b: u32, c: u32, d: u32,
           e: u32, f: u32, g: u32, h: u32 };
fn ff(v: u32) -> f32 { return bitcast<f32>(v); }
"""
