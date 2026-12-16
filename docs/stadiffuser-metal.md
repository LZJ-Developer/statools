# STADiffuser on Metal, 2026-12-16

## Scope and migration

Spatia 10c6914 pins statools c69d8ca. These changes are local to statools.
Use that pin to reproduce historical runs on compatible devices. For Metal,
c4fbf1b is the first runnable revision here. Eight AdamW tensors need 34
storage bindings. Seven still overflow with a uniform and Metal's size table.
Six fit. The adapter reports Apple M2 Max, Metal, integrated GPU, empty driver
string. Python 3.12.12, numpy 2.5.5, wgpu 0.33.0. No uv.lock at this pin.

Historical training ignored z_division, and each query re-centered itself.
For identical XY, constant z=10 and z=20 both encoded as zero. This
demonstrates loss of position information only. Rerun both training and
queries before comparing new results. Look for training-origin-v2 in spatial
metadata. Each code is nearest-even round((position - training minimum) /
axis divisor), checked before integer conversion. No negative indexing or
wrapping. Only codes 0 through 999 are supported. Use one physical unit for
every axis. The radius acts on original distances, including Z. It can
connect different sections. Quantization does not rescale the graph.

Use sample_coords in the training coordinate frame. Input order is preserved.
Keep object ID, ordered point IDs, transform to input units and gene names
alongside each dataset. Match by row index and validate coordinates and
record digests. Each query builds its own graph. The graph must have median
degree 2–30 before self-loops, with no isolated query points. A singleton
cannot be decoded. Dense attention also spans spots, so a common code does
not imply a common decoded value in a different context.

The public default is SpaAE, quantized U-Net, DDPM1000. Shortening the
schedule alone selects leading DDPM. Set sampler="ddim" for trailing DDIM
(eta=1). Each previous time is the next grid entry, with terminal alpha=1.
Epsilon is recomputed from clipped x0 by expanding the direction into two
coefficients on x and clipped x0. This recovers the DDPM posterior on the
same grid at eta=1. Grid choice matters. At 100 steps the DDIM times are
999,989,...,9 and DDPM uses 990,980,...,0. All variants keep the original
statools latent scale, without the min/max transform used in Next.

Set denoiser="mlp256" to use four residual blocks with LayerNorm,
conditional scale and shift, SiLU and 256 hidden units. The 16 Fourier time
features join 64 spatial features. The quantized control duplicates the
original 32 features (16/16 or 10/10/12). conditioning="continuous" repeats
training-range-scaled XY or XYZ to 64 features, truncated, with constant
axes mapped to zero and linear extrapolation. No renumbering of sections.
Uniform noise-prediction training uses the same loss, scheduler, clipping and
AdamW machinery. This is an experimental architecture inspired by
STADiffuser-Next 5a65fd5. No alignment, count likelihood, NB-VAE or
pointwise decoder is part of this method.

## Timing protocol

Use one fresh process per row. All values below are wall seconds, three
calls per setting, first process call and two warm calls. Every public call
creates a Device and fits both models. Queue synchronization at phase ends,
no kernel timestamps. Host RSS is the process high-water mark in MiB across
three calls. No dedicated VRAM reading. Allocation totals count requested
buffer bytes cumulatively. Queue reads include waiting. Nested phases overlap
their parent and medians need not sum. Input loading outside the API is
excluded. Dict output includes both reconstructions and generated profiles,
all digests and the query when requested. Seed 1234, 10 AE epochs, 2 denoiser
updates. These are profiling budgets. No comparison to the historical
218.7 s run is valid.

DLPFC tutorial matrix 3431 × 3000, radius 150, division 125. T4 timing ROI
uses |X|,|Y| < 4 on S06 and S08 (128 × 2000 before HVG selection), S07
query (64), all coordinates multiplied by 100, radius 155, divisors 100/10,
500 training HVGs. B means 64 seed spots and [5,3] neighbors. The 10-step
rows test effects of weight reuse before later numerical changes.

| input and revision | first / warm / warm | median | AE incl eval | denoiser training | sampling incl query | reads / submits | RSS |
|---|---|---:|---:|---:|---:|---:|---:|
| DLPFC c4fbf1b DDPM10 | 11.108 / 10.753 / 10.668 | 10.753 | 1.204 | 5.403 | 3.755 | 16 / 77 | 776 |
| T4 old frame DDPM10 | 1.629 / 1.336 / 1.376 | 1.376 | .141 | .263 | .237 | 378 / 451 | 167 |
| T4 old frame B | 2.717 / 2.430 / 2.378 | 2.430 | .600 | .820 | .290 | 748 / 863 | 209 |
| T4 corrected 23ea776 | 1.739 / 1.327 / 1.353 | 1.353 | .146 | .268 | .244 | 378 / 451 | 167 |
| T4 reuse 9ae5440 | 1.025 / .649 / .692 | .692 | .145 | .253 | .223 | 18 / 91 | 147 |
| T4 corrected B | 2.700 / 2.244 / 2.359 | 2.359 | .565 | .826 | .295 | 748 / 863 | 207 |
| T4 reuse B | 1.520 / 1.117 / 1.088 | 1.117 | .487 | .342 | .240 | 28 / 143 | 153 |

Before reuse, reading and merging fitted parameters took .588 s and 1.031 s
(full and B, nested in denoiser training for B). After reuse there are no
weight reads. Same six-output SHA256 prefixes before/after reuse, 0aa8dbdaf7
and 3acd0461a6 respectively, on every repeat. Read volume went from 5.82
and 10.96 MB to .68 MB. For B, CPU neighbor sampling took .015 s and model
construction .142 s before reuse. Defer changing the sampler or graph. The
new path still allocates per-subgraph buffers and reads step statistics.
Release evicts bindings for retired buffers.

Later tests found a resident/rebuild discrepancy and two AdamW delta rows
outside the existing L0 tolerance. Synchronizing scratch reuse and summing
convolution products in four partial sums fixed these checks. Treat this
floating-point revision separately from the byte-identical comparison.

| input and method | first / warm / warm | median | AE | denoiser | in-place / query sampling | reads / submits | RSS |
|---|---|---:|---:|---:|---:|---:|---:|
| DLPFC U-Net DDPM10 | 11.409 / 11.154 / 11.221 | 11.221 | 1.288 | 5.824 | 3.715 / – | 16 / 77 | 868 |
| DLPFC continuous MLP DDIM10 | 2.084 / 1.837 / 1.772 | 1.837 | 1.251 | .106 | .079 / – | 16 / 76 | 835 |
| T4 U-Net DDPM1000 bounded | 21.829 / 21.215 / 21.453 | 21.453 | .146 | .282 | 13.259 / 7.691 | 18 / 2071 | 302 |
| T4 U-Net DDPM100 | 2.865 / 2.450 / 2.489 | 2.489 | .145 | .265 | 1.271 / .753 | 18 / 271 | 252 |
| T4 U-Net DDIM100 | 2.826 / 2.512 / 2.504 | 2.512 | .155 | .261 | 1.291 / .761 | 18 / 271 | 246 |
| T4 quantized MLP DDIM100 | .898 / .541 / .542 | .542 | .149 | .047 | .149 / .148 | 18 / 271 | 207 |
| T4 continuous MLP DDIM100 | .910 / .536 / .533 | .536 | .144 | .047 | .151 / .151 | 18 / 269 | 206 |
| T4 U-Net DDIM100 B | 3.388 / 2.955 / 3.003 | 3.003 | .528 | .356 | 1.306 / .758 | 28 / 323 | 239 |
| T4 continuous MLP DDIM100 B | 1.331 / .937 / .924 | .937 | .523 | .060 | .155 / .150 | 28 / 319 | 209 |

DDPM1000 spent 98% in sampling. The unbounded stream took 21.098 s median
at 1101 MiB RSS. Limiting pending submissions to 128 cut peak RSS with the
same e22ca53a08 output digest prefix, at a small wall-time cost. On T4
DDIM100, U-Net vs continuous MLP, prepare/graph took .002/.0003 s, queue
writes .012 vs .010 s, decoding .009 vs .008 s and cumulative allocation
177 vs 66 MB. On DLPFC, preparation/graph took .11/.06 s and the fast
model spent 68% in AE. DLPFC U-Net did not speed up. The initial timing
harness counted some initialized buffers twice, so only later allocation
totals are compared. Profile traces are local.

## Held-out fly pilot

T4 panel, registered XYZ and numeric feature IDs were already available,
including prior S07/S11 exploration. This is an internal pilot. It cannot
establish performance on new organisms or identify E7–9h genes. The central
ROI uses |X|,|Y| < 3 and the same scale and graph as above. Train S01/02/03/
05/06/08/09/13/14, 322 spots. For paired S07 wide gap omit S06 and S08
(250 spots). S10/12 excluded. Physical flanking distance is 1.4 for S04
and S07, 2.8 for S11 and wide S07. Each target has 36 distinct XY bins.

Fit 500 features from training counts only, library size 10000 and log1p on
the 2000-column input before subsetting. Use one frozen SpaAE per split and
training seed across all three arms, 30 epochs and 20 full denoiser updates
(6440 or 5000 row exposures). The initialization RNG restarts at the same
post-AE state. Architectures consume different initialization draws, so
training noise is paired between MLP conditions only. Ten DDIM100 draws
per fixed model and plane use independent seeds 41000–41009, paired across
models. Each plane has its own coordinate graph. No target expression was
loaded by the freeze driver. After checking all six archive hashes, evaluate
against normalized observations, the corresponding fitted AE reconstruction,
and one common frozen seed-2024 AE per split. Only scoring runs the encoder
on target expression. Three fits (2024–26), 360 generated profiles of whole
ROIs. On standard S07, seed 2024, the first query after model construction
and later queries averaged .153/.147 s for continuous MLP. These exclude
training and in-place sampling.

The table averages seed-level scores of ten-draw means. Each r pair is
mean within-spot across-gene Pearson / mean per-gene across-bin Pearson,
excluding constant vectors. Centered subtracts each gene's spatial mean
from each matrix before within-spot correlation. Shuffle reassigns predicted
rows using seed 890. SD is RMS of sample SD over draws. Energy uses RMS
distance to observation minus half the mean pairwise RMS over all draws,
including the diagonal. Lower energy is better. Individual seed, draw,
reference and shuffle scores are emitted by the scoring command.

| plane | model | observed r | own AE r | fixed AE r | centered observed | shuffled spatial | SD | energy |
|---|---|---|---|---|---:|---:|---:|---:|
| S07 standard | U-Net | 0.1198 / 0.0003 | 0.4326 / -0.0760 | 0.2372 / 0.0009 | -0.0025 | 0.0015 | 0.0599 | 1.6914 |
| S07 standard | MLP quantized | 0.2552 / -0.0057 | 0.8476 / 0.0300 | 0.5168 / -0.0026 | -0.0076 | 0.0016 | 0.0648 | 1.6671 |
| S07 standard | MLP continuous | 0.2523 / -0.0049 | 0.8401 / 0.0248 | 0.5152 / 0.0006 | -0.0062 | -0.0000 | 0.0647 | 1.6678 |
| S07 wide | U-Net | 0.0822 / 0.0107 | 0.2902 / -0.0943 | 0.1228 / -0.0403 | 0.0036 | -0.0028 | 0.0598 | 1.6905 |
| S07 wide | MLP quantized | 0.2525 / 0.0141 | 0.7326 / -0.0608 | 0.4344 / -0.0339 | 0.0084 | 0.0069 | 0.0666 | 1.6689 |
| S07 wide | MLP continuous | 0.2508 / 0.0132 | 0.7265 / -0.0618 | 0.4296 / -0.0278 | 0.0085 | 0.0061 | 0.0665 | 1.6692 |
| S04 standard | U-Net | 0.1582 / 0.0106 | 0.5575 / -0.0961 | 0.3009 / -0.0429 | 0.0087 | -0.0111 | 0.0609 | 1.6307 |
| S04 standard | MLP quantized | 0.2598 / 0.0130 | 0.8429 / -0.0773 | 0.5091 / -0.0494 | 0.0113 | -0.0070 | 0.0654 | 1.6112 |
| S04 standard | MLP continuous | 0.2572 / 0.0157 | 0.8339 / -0.0935 | 0.5053 / -0.0519 | 0.0105 | -0.0084 | 0.0653 | 1.6123 |
| S11 standard | U-Net | 0.1464 / 0.0030 | 0.4233 / 0.0039 | 0.2101 / 0.0039 | 0.0005 | 0.0043 | 0.0594 | 1.7324 |
| S11 standard | MLP quantized | 0.2587 / -0.0044 | 0.8559 / -0.1066 | 0.5148 / -0.0481 | -0.0045 | 0.0029 | 0.0645 | 1.7087 |
| S11 standard | MLP continuous | 0.2539 / -0.0017 | 0.8393 / -0.0840 | 0.5097 / -0.0354 | -0.0037 | 0.0026 | 0.0646 | 1.7098 |

For S11 the continuous MLP's high agreement with its own AE coexists with
near-zero spatial correlation to observed measurements. Removing gene means
also removes most of the apparent agreement. Neither conditional MLP reliably
recovers held-out spatial variation at this budget. Do not infer a spatial
advantage from throughput, own reconstruction or across-gene correlations.
Changing HVG selection between gaps and the small ROI further limit inference.

A post-hoc schedule check reused the standard S07 setting, one U-Net fit
(seed 2024) and ten matched initial draws. Replaying the ten DDIM draws
matched the frozen predictions exactly. Mean prediction vs observations,
303 nonconstant genes for spatial r, with the same evaluation protocol:

| sampler | spot r | spatial r | shuffled spatial r | RMS SD | energy |
|---|---:|---:|---:|---:|---:|
| DDPM1000 | .1353 | .0020 | -.0012 | .0620 | 1.6923 |
| DDPM100 | .1215 | -.0159 | -.0032 | .0607 | 1.6956 |
| DDIM100 | .1437 | -.0136 | -.0024 | .0605 | 1.6936 |

## Reproduction

Use an editable install. h5py and scipy are for data drivers. scikit-learn
enables extra quick checks. Set A to the tutorial adata_raw.h5ad (SHA256
83c00a4d963dfe3403c7992c0771d60e69dca7d305af10a1a9626c0c704776b3),
F to registered T4 fly.h5ad (SHA256
08ca243627557665b1dd7b8cc1cf3d71d4d5f56f47ec3dba3739cf9108bbe623)
and OUT to a new local directory. The profile arguments are fly flag,
batch (0 for full), reverse steps, repetitions and optional JSON overrides.
For early revisions copy the profiling driver outside the checkout before
switching code. It also handles the older single-module entry.

```sh
uv venv --python 3.12
uv pip install -e . numpy==2.5.5 wgpu==0.33.0 h5py==3.16.0 scipy==1.18.1 scikit-learn==1.10.0
source .venv/bin/activate
python -m statools doctor
python -m statools schema
python -m statools skill --check
python -m tests.quick
python -m tests.check_codes
for suite in stadiffuser stadiffuser_api stadiffuser_resident stadiffuser_ddim stadiffuser_mlp
do
  python -m tests.check_"$suite" || exit 1
done
uvx ruff@0.17.6 check src tests tools
python tools/torch_diff_stadiffuser_mlp.py "$NEXT_PYTHON"
export A F
python tools/profile_stadiffuser.py 0 0 10 3
python tools/profile_stadiffuser.py 0 0 10 3 '{"denoiser":"mlp256","conditioning":"continuous","sampler":"ddim"}'
python tools/profile_stadiffuser.py 1 0 1000 3
python tools/profile_stadiffuser.py 1 0 100 3
for b in 0 64
do
  python tools/profile_stadiffuser.py 1 "$b" 10 3
  python tools/profile_stadiffuser.py 1 "$b" 100 3 '{"sampler":"ddim"}'
  python tools/profile_stadiffuser.py 1 "$b" 100 3 '{"sampler":"ddim","denoiser":"mlp256"}'
  python tools/profile_stadiffuser.py 1 "$b" 100 3 '{"sampler":"ddim","denoiser":"mlp256","conditioning":"continuous"}'
done
python tools/run_stadiffuser_gap.py freeze "$F" "$OUT"
python tools/run_stadiffuser_gap.py score "$F" "$OUT" > "$OUT/scores.json"
python tools/run_stadiffuser_samplers.py "$F" "$OUT" > "$OUT/samplers.json"
```

The optional Next interpreter is a separate environment with the research
package installed. The oracle transfers explicit tensors through a temporary
NPZ. No torch dependency was added to statools. The original
torch_diff_stadiffuser.py covers the upstream model, not the new MLP or
held-out generation. run_l2_stadiffuser.py measures reconstruction and
noise loss without the public sampling path. The T4 scoring driver uses
kernel-level fixed fits to separate draw variation from retraining.
The profile driver separately exercises the public sample_coords API.

The default U-Net and MLP were checked on Metal. Vulkan, E7–9h with verified
gene names, and a user-confirmed ACP selection with audit readback remain
unverified. The Spatia probes exercise fixtures. They cannot certify a real
scientific selection. No production runner or product dependency was added.
