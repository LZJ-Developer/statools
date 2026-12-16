# STADiffuser E0 platform replay and E5 point queries

2026-12-16. Research drivers for the [whole-section protocol](stadiffuser-sections.md).
The public tool keeps its fitting defaults and adds explicit frozen queries. Runtime kernels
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

## Fit a new panel, then query it

`statools.stadiffuser` defaults to the legacy fit-and-sample path. For the
section models, fit once with `method="e5"` for independent point decoding
or `method="e0"` for dense graph decoding. Both use continuous coordinates,
MLP256 and latent min–max scaling. Sampling options belong to the query call.

```python
from statools import stadiffuser

common = dict(denoiser="mlp256", conditioning="continuous")
fit = stadiffuser(
    {"x": counts, "coords": xyz, "genes": gene_names},
    method="e5", save_bundle="my-model", radius=1.4,
    n_epochs=200, alignment_epochs=300, diffusion_epochs=500,
    seed=2024, diffusion_seed=41, **common,
)
result = stadiffuser(
    {}, frozen_bundle="my-model", source_sha256=fit.summary["source_sha256"],
    sample_coords=query_xyz, query_ids=ordered_ids,
    seed=410000, sampler="ddim", n_sampling_steps=100, **common,
)
expression = result.query["sampled"]
panel = result.query["genes"]
```

- Supply raw integer counts on the complete panel, at least 100 rows
  overall, positive library sizes and 2–8192 columns. Names are optional.
  Choose the XY radius in the data's units. The example uses T4 units.
  The graph requires median degree 2–30 and no isolated rows.
- For one XY plane, use two columns for both calls and set
  `alignment_epochs=0`. For XYZ stacks, equal Z values define sections.
  Training sorts sections by Z and restores the original row order for
  latent and reconstruction. Graphs stay inside each section.
  Allow 3–3431 rows per section, at least 15 with alignment. All sections
  reside on the device together. A large stack can exhaust device memory.
- Alignment uses adjacent-section MNNs refreshed every 50 epochs. Each
  diffusion epoch shuffles all rows, using complete batches of 256 or
  one smaller batch when fewer rows exist. Inspect the recorded updates.
  The legacy `n_denoise_steps` budget does not control this mode.
- The fit returns only latent, reconstruction, gene order, summary and
  provenance. A new directory holds ae.npz, dn.npz and manifest.json.
  Existing directories are refused. Keep the manifest digest and source
  digest separately. By default source identity covers the training arrays.
  To bind a registered file, pass its SHA-256 during fitting and verify
  that file before querying. The two weight files are checked on load.
  Only use trusted manifests. No checkpoints or expression data ship here.
- With AnnData read the fit summary from `uns["STADIFFUSER_summary"]`.
  A frozen query replaces this tool's previous outputs. Pass an empty
  dict for queries to preserve training fields on the original object.
  Predictions depend on row order and batch shape through the noise stream.
  E0 additionally depends on the complete query graph.
- Run `python -m tests.check_stadiffuser_portable` for a small round trip
  with both models, both coordinate dimensions and interleaved sections.

## Frozen T4 queries through the public tool

Use the original trusted manifest and preserve the relative directory layout.
The manifest binds the training file and model inputs by SHA-256. A checksum
does not authenticate a manifest obtained from an unknown source. Verify the
manifest against the published digest above before deploying it. The caller
must supply the digest of the actual registered T4 file. The caller also
owns the mapping from objects to XYZ and panel columns.

```python
from statools import stadiffuser

result = stadiffuser(
    {}, frozen_bundle=run_dir, source_sha256=registered_sha256,
    query_ids=ordered_ids, sample_coords=registered_xyz,
    denoiser="mlp256", conditioning="continuous", sampler="ddim",
    n_sampling_steps=100, seed=410000,
)
expression = result.query["sampled"]
```

Point the run directory at exp/2024/e5-scaled-41-500 for E5 or
exp/2024/w1_300-scaled-41-500 under the E0 freeze. Both runs use the
stored 3D frame even on a constant-Z section. E0 builds a radius-1.4 XY
graph on a single dense plane and uses attention across its rows. E5
can query a single location. Neither branch fits a new model, substitutes
a decoder or writes measured expression. Keep all 2,000 source columns.
The four training fields of the dict result are None. On an object,
the tool replaces its previous training outputs with the uns query,
summary and provenance. Run `python -m tests.check_stadiffuser_frozen`.

### Metal replay and public call costs

Frozen E5 AE 2024, stream 41, DDIM100 seeds 410000–410002. Across
S07, S04 and S11 the maximum absolute change in bin or spot Pearson
versus the 233 Vulkan replay was 2.85e-8. Comparing every 37th expression
row gave a maximum absolute change of 2.86e-6. Decoding 1 or 17 fixed
latent rows on Metal reproduced the full decode subset exactly.

Median of three warm M2 Max calls, wall milliseconds with readback.
The resident test uses S07 for small batches. Public calls use S11 rows,
reload and verify the bundle, construct the device and models, sample,
decode and digest the result. These timings exclude H5AD I/O and ACP.
Only the first public call in the process was cold (E5 one point, 685.5 ms).
Peak process RSS across the public series was 416 MiB.

| Model | Rows | Resident sample + decode | Public median | Public min–max |
|---|---:|---:|---:|---:|
| E5 | 1 | 127.01 + 1.79 | 190.09 | 186.43–192.88 |
| E5 | 17 | 137.35 + 1.77 | 210.46 | 206.16–212.83 |
| E5 | 1193 | 339.64 + 4.78 | 415.83 | 412.16–418.75 |
| E0 | 1193 | 344.55 + 7.63 | 434.22 | 430.52–440.36 |

A second public API replay on 233 selected H200 NVL through Vulkan. On
S11 draw 0, E0 and E5 raw bin scores were .08857057 and .10087911.
Every 37th generated row differed from Metal by at most 1.91e-6.

## S11 differential diagnosis

Use the training XY minimum, width 4 and at least 5 spots per bin.
Average log-normalized expression within each bin, correlate across
bins per gene, exclude constant measured targets and average across
genes. Average the resulting scalar over draws. Reconstruction and
generation refer to separate tasks. The table uses measured targets.

On 233 an isolated PyTorch oracle used the Next AE4 initializer,
the Next variational autoencoder, MLP256 and the historical scheduler.
For each comparison both implementations read identical tensors.
Checkpoints were either initial weights or frozen statools AE 2024
and denoiser 41. The diagnostic forward and backward pass used S11
counts, a shared dropout mask, posterior noise and beta .73. Its updates
were discarded. The diffusion step used 256 training rows with common
positions, clean latents, timesteps and Gaussians. All diagnostic inputs
were kept separate from training for the scores below.

| Maximum absolute difference | Initial | Frozen |
|---|---:|---:|
| GAT | 1.79e-6 | 2.15e-6 |
| Posterior mean | 9.09e-7 | 1.13e-6 |
| AE expression | 1.19e-6 | 2.86e-6 |
| Fourier embedding | 7.74e-4 | 5.42e-4 |
| Predicted noise | 6.79e-6 | 2.12e-5 |
| Predicted noise with identical noisy latent and embedding | 1.67e-6 | 3.34e-6 |

The graph edge sets matched. Across the AE and MLP the maximum gradient
difference was 4.47e-8 and the maximum parameter difference after one
AdamW update was 3.28e-5. With identical initial noise and per-step
innovations, frozen DDIM100 differed by at most 3.81e-6 in latent space
and 8.82e-6 in expression. The resulting bin scores were .10087910995
and .10087911198. This bounds the discrepancy for this draw.

### Retraining controls

Consume the native AE initialization draws, replace only the initial
tensors with the historical Next values, and rerun the same 200 + 300
AE epochs and 500 diffusion epochs (17,500 updates). Recompute MNNs.
Their counts can change subsequent RNG consumption. The layer check
fixes stochastic inputs exactly. Full retraining controls the starting
stream and budget, with no guarantee of identical stochastic trajectories.

| Slice | AE seeds | Diffusion seeds | Draws per pair | Native | Next AE initialization | Archived Next |
|---|---|---|---:|---:|---:|---:|
| S11 | 2024–26 | 41–43 | 3 | .101143 | .104648 | .105432 |
| S07 | 2024–26 | 42–43 | 3 | .164718 | .164850 | .164855 |
| S04 | 2024–26 | 42–43 | 3 | .172253 | .173049 | .172439 |

S11 improved for each AE seed. With stream 41 alone, replacing only
the time projection changed the per-AE scores by at most .00015.
Replacing the entire initial denoiser changed them by −.001090,
+.000751 and +.000027. Retraining the AE in the Next environment and
fitting the statools denoiser gave .105487, .106679 and .106146.

The particular AE initial tensors account for about 82% of the mean
S11 gap in this comparison. Three AE starts and correlated draws on
one specimen do not establish a superior initialization distribution.
Additional seeds and new held-out specimens are needed before changing
the training default. Keep the original sealed E5 for deployment tests.

### Public fit parity check

For both models, call the section fit with the original nine T4 training
planes in increasing Z order (8,996 by 2,000), radius 1.4, seed 2024,
diffusion_seed 41, n_epochs 200, alignment_epochs 300 and diffusion_epochs
500. On RTX PRO 5000 Blackwell Vulkan, the largest absolute difference
from the corresponding frozen research tensors was zero across all
44 E0 AE tensors, 21 E5 AE tensors and 46 diffusion tensors per model
(including latent scaling). The device was selected by the test harness.
After reloading, DDIM100 draw 410000 gave S11 measured bin Pearson
0.08857057 for E0 and 0.10087911 for E5. This is one paired seed check.
