# STADiffuser E0 platform replay and E5 point queries

2026-12-16. Research drivers for the [whole-section protocol](stadiffuser-sections.md).
The public tool retains its previous model and input contract. Runtime kernels
use NumPy and wgpu. The offline score and differential check also use SciPy.

## E0 cross-platform replay

Frozen E0 manifest SHA-256
`90701e6f1aff054ea70cafe49cda50418c2839718e0391272017b38c647c4f39`.
Use the original run directory, or copy just fly.h5ad, exp/freeze.json,
exp/2024/{pre200,w1_300}.npz and the frame.json, dn.npz and
{7,4,11}_0.npy files under exp/2024/w1_300-scaled-41-500. The replay
checks the subset it reads. The full freeze also covers the original
source tree, so keep that tree intact. Run from the data directory.

```sh
python "$TOOLS/replay_e0_platform.py" samples.npz
python "$TOOLS/profile_stadi_sections.py"
# On a server select the discrete Vulkan index explicitly.
python "$TOOLS/replay_e0_platform.py" vk.npz --gpu "$GPU"
python "$TOOLS/profile_stadi_sections.py" "$GPU"
```

Apple M2 Max Metal versus RTX PRO 5000 Blackwell 48 GB Vulkan. Same E0 AE
seed 2024, diffusion seed 41 and DDIM100 streams 410000–410002. Warm up
once per section. Median milliseconds over three draws, including readback.
Device creation, model loading and graph construction excluded.

| Section | Metal sampling / decode | Vulkan sampling / decode |
|---|---:|---:|
| S07 | 326.92 / 7.86 | 83.91 / 2.60 |
| S04 | 334.84 / 8.27 | 87.12 / 2.74 |
| S11 | 344.55 / 7.63 | 88.05 / 2.79 |

Across nine draws the largest absolute differences were 2.75e-6 or less
on all latent components and 1.24e-8 or less on the two spatial correlations
computed on whole sections. Every 37th expression row was checked for both
local and original latents, maximum absolute error 1.91e-6. Vulkan repeated
the saved latents exactly. This checks inference on one trained model.
Independent optimization runs can diverge between backends.

On Metal, matched AE steps went from 40.22–42.32 to 37.32–37.69 ms and
MLP steps from 11.40–11.42 to 8.84–8.92 ms. Within-device parameter and
final statistic equality held in both benchmark orders.

## E5 design and reproducibility

Use a separate subdirectory of the E0 run, with the same fly.h5ad linked
inside. Keep the parent E0 2024 aligned checkpoint for the fixed reference.
Set TOOLS to the absolute directory containing these scripts. Use the standard
gap and select a free adapter. The AE reads raw integer counts. Its log1p
stem has 512 units, layer normalization, SiLU and 0.1 dropout. A single
within-section GAT maps to 32 features. Two projections parameterize a
diagonal Gaussian. During pretraining beta ramps from 0 to 1. Then reset
AdamW, use beta 1 and set the triplet weight to one quarter of the last
pretraining epoch mean reconstruction NLL divided by 0.33. This is about
0.1584 for these three seeds. Use 200 × 9 and 300 × 8 updates, respectively.
Training uses a sampled latent for NB loss and the posterior mean for MNN
and diffusion. The decoder maps 32 to 512 to 2000, with row normalization,
SiLU and softmax. Observed library sizes enter the likelihood. Inference
reports log1p of 10000 times the predicted composition, with no depth input.

```sh
export STADI_GAP=standard
for ae in 2024 2025 2026; do
  python "$TOOLS/train_stadi_e5.py" "$GPU" "$ae"
  for s in 41 42 43; do
    python "$TOOLS/stadi_diffusion.py" "$GPU" "$ae" e5 scaled "$s" 500
    python "$TOOLS/replay_stadi_e5.py" "$GPU" "$ae" "$s"
  done
done
python "$TOOLS/score_stadi_e5.py" freeze
for t in 7 4 11; do
  python "$TOOLS/score_stadi_e5.py" "$GPU" "$t"
done
# Place AE4's per-seed {hundred,uniform,ddpm}{7,4,11}.csv under archive/<ae>/
python "$TOOLS/compare_e5.py"
```

E5 freeze SHA-256
`8b455c97cec2f85ee2d54811a41d96729e88f3e09498efcac5cb6babbeb296b2`.
All predictions were decoded and sealed before this run's target scoring.
The panel, registration and previous scores on this specimen were known.
The same integer seeds identify each experiment. Numerical RNG streams and
initial weights differ from the Next PyTorch archive at 5a65fd5.

## Observed performance

Each cell averages 27 per-draw scores, matching Next AE4 hundred CSVs,
with the same raw mask, bin origin and support. A spot score correlates
one gene across unbinned spots. Own uses each model's own reconstruction.
The fixed statools 2024 E0 reference differs from the unavailable Next D3
weights, so cross-implementation comparisons exclude fixed scores.

| Section | Next E5 bin / spot | statools E5 bin / spot | statools E0 bin / spot | Next / statools E5 own bin |
|---|---:|---:|---:|---:|
| S07 | .16513 / .05987 | .16498 / .05964 | .16250 / .06725 | .74509 / .73865 |
| S04 | .17313 / .05438 | .17231 / .05433 | .16894 / .06629 | .69751 / .69592 |
| S11 | .10543 / .03100 | .10114 / .03018 | .09061 / .03430 | .59677 / .56452 |

S11 E5 AE-seed means were .09989, .10258 and .10096 versus .10464, .10563
and .10603 in Next. A shortfall also appears in reconstruction for two
seeds. It persists under DDPM1000 (.10145 versus .10565). These data do
not isolate the cause. The E5 position-permuted bin scores were .00921,
−.00680 and −.00035. Gene-centered profiles were .23125, .17996 and
.11858, below E0 on all sections. E5 is useful for point queries, while
E0 retains an advantage on spot-level metrics.

The archived convention for diversity takes the square root of the mean
sample variance across three draws (ddof 1). E5 values were .17979, .19147
and .18745 versus .18063, .19310 and .19042 in Next. The earlier statools
E0 CSV uses population variance instead. Under training-depth resampling
the simulated / measured total count ratios were 1.77, .79 and 2.36,
close to Next's 1.77, .79 and 2.37. This discrepancy limits absolute count
interpretation. Target-conditioned NLL is a separate post-hoc diagnostic.

| Sampler | Median sampling ms per draw | Lowest raw retention | Lowest own retention |
|---|---:|---:|---:|
| DDPM1000 | 853.1 | 100% | 100% |
| DDIM100 | 88.7 | 99.56% | 98.31% |
| DDIM50 | 44.2 | 99.42% | 98.39% |

These are medians of three-draw batch times divided by three across models
and sections. The ratios use the same denoiser with DDPM1000 as reference.
Both schedules met the exploratory 98% threshold here. Next E5 DDIM50
retained only 97.10% on S11 own, so use DDIM100 for the query driver.

## Frozen point query

```sh
python "$TOOLS/query_e5.py" exp/2024/e5-scaled-41-500 points.npz result.npz \
    --seed 410000 --draws 3 --gpu "$GPU"
```

Supply unique ids and registered xyz in the T4 training units. The output
stores the IDs, coordinates, generated expression by draw and row, and
JSON provenance including model hashes. The decoder needs no neighbors.
Across 108 first-draw subset checks, re-decoding half the latent rows
matched the corresponding full output exactly. Changing batch shape or order
changes noise assignment during sampling. Decoder independence applies
to fixed latent rows. An isolated query does not establish accuracy on
an arbitrary unobserved path or outside the training volume.

On 233 the median of three warm calls took 44.43 + 0.32 ms for one point,
57.33 + 0.41 ms for 17 points and 83.28 + 2.52 ms for 1096 points
(sampling + decoding). The 1096-point run reproduced all three frozen
S07 predictions exactly. The float64 test independently checks NB likelihood,
42 parameter directional derivatives, repeated points and reordered queries.
