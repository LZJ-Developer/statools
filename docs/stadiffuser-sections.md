# STADiffuser whole-section experiment on Vulkan

This is a research driver at statools 8bf9e34, following the [Metal pilot](stadiffuser-metal.md).
The registered tool retains its defaults and its original graph batching semantics.
Selecting the public MLP alone will not reproduce this protocol.

## Reproduce

Use an empty private directory containing the T4 fly.h5ad file with SHA-256
`08ca243627557665b1dd7b8cc1cf3d71d4d5f56f47ec3dba3739cf9108bbe623`.
Use the statools source environment and h5py for the file reader. Tested with
Python 3.12.11, NumPy 2.5.5, h5py 3.16.0 and wgpu 0.33.0. No torch.
Set TOOLS to the absolute statools tools directory. GPU indexes the discrete
Vulkan adapters in the order wgpu discovers them. Check the mapping before use.

```sh
for STADI_GAP in standard wide; do
  export STADI_GAP
  for seed in 2024 2025 2026; do
    python "$TOOLS/stadi_suite.py" "$GPU" "$seed"
  done
  python "$TOOLS/stadi_freeze.py" "$GPU"
  python "$TOOLS/stadi_score.py" "$GPU" 7 '*' "s7-$STADI_GAP.csv"
done
export STADI_GAP=standard
for t in 4 11; do
  python "$TOOLS/stadi_score.py" "$GPU" "$t" '*' "s$t-standard.csv"
done
python "$TOOLS/profile_stadi_sections.py" "$GPU"
```

The suite lists the same stages run independently on the server. Each fit starts
from its own seed. Use fresh directories for repeats. The freeze process decodes
the sampled latent arrays on each query graph without reading query expression.
It records row order and hashes the input, code, frames, parameters, latents and
expression arrays. Score checks this inventory before reading query expression.
S07 was used for development. The panel, registration and historical evaluation
results were already exposed. These are same-specimen interpolation experiments.

## Protocol

* Train on S01/02/03/05/06/08/09/13/14 in that order, 8,996 spots.
  Retain all 2,000 genes. Library-size normalize counts to 10,000 and log1p.
  Remove S06/08 in the wider S07 gap, leaving 6,789 spots.
* Keep the graph, dense attention and input buffers separate per section.
  Use XY radius 1.4 with self loops and share the SpaAE weights, transposes,
  AdamW moments and global step. Apply 0.1 edge dropout at the outer GATs only
  while training. Save epoch 30, 100 and 200 states.
* Reset AdamW after pretraining. At epochs 0, 50, ..., 250, form mutual
  top-15 matches between adjacent available sections using evaluation latents.
  Take one closest mutual positive and a random distinct within-section negative.
  Average the two reconstruction losses, add mean margin-one triplet loss,
  clip the combined gradient at five, then update once. Weight zero follows
  the same two-section schedule. Epochs 10 and 50 are intermediate checkpoints
  of the 300-epoch schedule. All stages use initial LR 1e-4, cosine decay
  by epoch and weight decay 1e-6.
* Fit the latent midpoint and half range per dimension on training data only.
  Learn epsilon with an MLP of width 256 on shuffled batches of 256,
  dropping the tail. The three budgets have independent cosine cycles.
  Each standard epoch is 35 updates. A wider-gap epoch is 26 updates.
  Keep the sample order, initialization, timestep and noise streams matched
  across direct and scaled latents. Restore latent units before decoding.
* XYZ is in the original registered frame including missing sections.
  Continuous features repeat the training-range coordinates to 64 entries.
  A native XY input repeats 32 times. The experimental quantized control uses
  divisions 1, 1, 0.1 and a 10/10/12 table repeated twice. An unpadded trial
  rejected S11 below the Y minimum. The rerun centered training XY spans
  in the 1,000-row table with 473 and 485 rows of left padding before fitting.
  It leaves Z unchanged. No clipping or query-specific recentering.
* The primary arm uses aligned epoch 300, scaled continuous features and
  17,500 updates. Use three AE seeds, three diffusion seeds (41–43) and
  three DDIM100 draws per model. Other comparisons use seed 41 across the
  three AEs. The sampler replay uses ten draws each, including the original
  first three DDIM draws. It checks exact equality after loading the weights.
* Score each draw separately. Keep bins with at least five spots in a side-four
  XY grid starting at the training minima. Average gene-wise spatial Pearson
  over genes varying in measured data. Use the same mask for own and fixed
  references. The fixed decoder is the aligned 2024 AE of that split, distinct
  from Next's D3. The constant training mean has zero spatial score by convention.
  CSV run suffix 1 permutes input positions with noise and graph fixed.
  Shuffled profile and bin columns instead permute predictions after decoding.
  Residual profiles subtract per-gene spatial means. Energy uses RMS distances
  to observations minus half the mean between distinct draws. Diversity is
  the RMS population SD across draws. Split controls reconstruct from one
  binomial half of each count and score the other half after normalization.

## Engineering checks

Run `python -m tests.check_stadiffuser_alignment` and
`python -m tests.check_stadiffuser_sections` along with existing STADiffuser checks.
The first compares triplet losses, repeated-index gradients, the encoder affine
gradient increment, decoder invariance and parameter averaging to float64
references. The second covers scaling, quantization, XY, ties and evaluation masks.

RTX PRO 5000 Blackwell 48 GB, Vulkan. Matched inputs, both execution orders,
one warm-up group then median of five groups. Final parameters and last-step
statistics agreed bit for bit. S05 AE steps with input reuse and deferred reads
took 12.66–12.67 ms versus 14.98–15.62 ms. MLP steps with one statistics read
per 35 updates took 3.60–3.65 ms versus 7.92–8.02 ms with synchronous reads.
The deferred statistic is the final batch. It does not estimate the epoch mean.
This optimization is confined to the research path.

## T4 results, 2026-12-16

Mean of per-draw correlations against observed expression. The first three
rows use 27 draws each. S07 wide uses nine draws. Spot is the per-gene
spatial correlation before binning. Profile correlates genes within a spot.
The position control shuffles conditional codes before sampling.

| Section | Bins | Bin | Spot | Nearest bin | Shuffled position bin | Profile | Centered profile | Own bin | Fixed bin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S07 | 73 | .16250 | .06725 | .13693 | .00257 | .69747 | .30957 | .61184 | .52308 |
| S04 | 79 | .16894 | .06629 | .12527 | −.00522 | .72132 | .25323 | .62247 | .54022 |
| S11 | 81 | .09061 | .03430 | .06762 | .00365 | .62525 | .15312 | .37381 | .31453 |
| S07 wide | 73 | .14180 | .05960 | .10942 | .00574 | .68720 | .28492 | .52798 | .47080 |

Next AE4 E0 historical bin scores were .1652, .1664 and .0943.
Different random number generators, initialization and fixed references
preclude claims of numerical equivalence. The S07 pilot used 36 central
query spots and yielded only two valid full-grid bins. Its spot score
cannot be substituted for the whole-section bin score.

| Diffusion seed 41, nine draws per cell | S07 | S04 | S11 |
|---|---:|---:|---:|
| Direct, 875 updates | .10828 | .10971 | .05785 |
| Scaled, 875 | .12524 | .12457 | .07145 |
| Direct, 3500 | .13277 | .13423 | .06863 |
| Scaled, 3500 | .14805 | .14960 | .08574 |
| Direct, 17500 | .14857 | .15217 | .08041 |
| Scaled, 17500 | .16284 | .16912 | .09184 |
| Scaled, quantized positions, 17500 | .16375 | .16511 | .08936 |
| Pretrained AE only, scaled, 17500 | .14522 | .14170 | .07916 |
| Aligned epoch 10, scaled, 17500 | .14828 | .14703 | .08318 |
| Aligned epoch 50, scaled, 17500 | .15395 | .15887 | .08733 |
| Zero triplet weight at epoch 300, scaled, 17500 | .16772 | .16732 | .09253 |

At full budget scaling improved bin correlation for every paired AE seed on
each section. It also reduced diversity and worsened the energy score on
all three sections. On S07, direct and scaled energy scores were .59174 and
.60469, with RMS diversity .06604 and .04480. Optimize calibration separately.
Continued training helped even with zero triplet weight. Adding the loss
lowered S07 bin correlation in all three AE seeds. S04 and S11 showed mixed
signs. S07 wide also had fewer training examples and 13,000 updates, so its
drop cannot be assigned solely to distance.

S07 sampler replay yielded .16240 with DDIM100 and .16301 with DDPM1000.
Ten draws including sampler setup took 1.92–2.30 and 17.36–17.56 seconds
respectively under concurrent GPU load. These are latent generation times.
The three model seeds and repeated draws do not provide independent specimens.
