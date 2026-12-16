# The acceptance ladder

Four levels, each answering a different question. A tool is "ported" at the
highest level it has reached and no higher; the L2 table below says where each
tool stands.

| Level | Question it answers | Where it lives |
| --- | --- | --- |
| **L0 — arithmetic** | Does this implementation compute the same function as a second, independently written float64 implementation of the same formulae? | `tests/check_*.py`, discovered by `python -m tests.check_all` |
| **L0t — torch** | Does it compute what the authors' own torch model computes, from identical weights, through one optimizer step? | `tools/torch_diff_<tool>.py` |
| **L1 — module** | Can each kernel be tested on its own, in seconds, without the model it belongs to? | `tests/` quick tier |
| **L2 — tutorial** | Given the same data and seed as the tool's own tutorial, does this reproduce the result the paper reports? | the `tools/run_l2_*.py` drivers; each row of the L2 table below records the data, parameters and measured number |

L0 is a strong test of the arithmetic — a wrong backward, a transposed operand,
a clip applied to the wrong quantity all fail it — but it cannot see three
classes of error:

1. **initialisation** — a reference seeded from the port's own weights agrees
   with the port whatever those weights are;
2. **a formula copied into both sides** — the port and its transcription share
   a derivation in a few places (documented in the check that does it);
3. **the task itself** — a model that computes the right loss for the wrong
   problem still passes.

L0t closes (2) and most of (1): the reference is the vendored torch code, which
nobody in this repository wrote. Both sides start from the same float32 bytes,
take one optimizer step, and the *parameter deltas* are compared, so forward,
backward, clipping and optimizer are covered by one number per tensor. The bar
is 32× torch's own float32-versus-float64 disagreement for that same quantity —
the backend's rounding, not a tolerance chosen to pass.

Two things it still cannot see. A weight shared wrongly between two layers (or a
transposed view read in the wrong place) passes if both implementations alias it
the same way — and one of them does alias it deliberately, because upstream
does. And it says nothing about whether the objective is the paper's objective;
that is L2's question.

It also has one instrument limit, and STASCAN is where it shows. A max pool
and a ReLU are both discontinuous: when a window's two largest values are close,
or an activation sits near zero, the argmax or the mask can land differently on
the two sides and one whole gradient entry moves — a quantity a relative-error
bar cannot gate. `tools/torch_diff_stascan.py` therefore runs two cases and
**counts at-risk entries before judging**: a window is at risk when its top-two
gap is within 2× the sides' measured disagreement on that window, an activation
when `|torch| <= |torch - port|` (the only way its mask can flip).

- **224² — undecidable, reported as a witness.** Upstream's `STASCANNet`
  verbatim: 11 pooling windows at risk with 2 argmax differences, 4 pre-ReLU
  activations at risk with 2 masks differing. Those rows read up to 20.4x their
  bar and are printed, not counted.
- **32² — decidable, and the verdict.** Upstream's `keras_vgg16_features` (the
  exact function `STASCANNet` calls) verbatim, plus a head rebuilt with the
  fan-in the smaller map produces instead of the hard-coded 512·7·7 — so the
  conv stack, which is what these rows test, is still the authors' code. Zero
  at-risk windows, zero at-risk activations; all eight counted rows pass, worst
  `0.47x` its bar (conv kernels 0.15x).

The port's own conv backward, checked against an f64 recombination of its own
f32 activations, is 2.6–5.6e-7. What the 224 case shows is that the port's conv
stack carries ~5× torch's float32 noise — enough to move a window whose top two
values differ by 3e-8 relative — not that a formula is wrong.

**What it has already caught — five real defects**, each of which the float64
checks could not see because the reference transcribed the same reading:

1. **STAX, the KL term.** The port's `PG` shader regularised the
log-variance with `dKL/dvar = 0.5(1 - 1/var)` where the network emits
`mv = log var`, so the term needed its factor `var`: `0.5(var - 1)`. Every
parameter upstream of the `v` heads then took the wrong sign under Adam
(`e1_W` at one element: port +1.0e-3, torch -1.0e-3 — Adam normalises any
non-zero gradient to ±lr, so a sign error is a full-lr flip). `check_stax.py`
passed because its float64 reference transcribed the same expression, which is
exactly the failure class L0t exists for. After the fix the torch diff reads
`0.0746x its bar` (was `3.8e+05x`, FAIL) and `check_stax.py` — whose reference
now carries the corrected term — still passes at `8.47e-07`.

2. **STAVelo, two layers that do not propagate.** `GATConv.forward` returns
`x[0].mean(dim=1)` *before* `propagate` when `attention=False`
(`gat_conv.py:155-156`), and STAVelo calls conv2 and conv4 that way. The port
summed each node's neighbours at both layers — `h2` off by 4.7× the array's own
scale, the objective 24.6% off. `check_stavelo.py` had transcribed the sum.
Fix: a copy instead of a message pass, and the same in its transpose. Diff
`5.33e+06x` FAIL -> `0.0392x` PASS; the check passes at `5.29e-07`.

3. **The triplet anchor gradient.** `TripletMarginLoss`'s `dL/da` is
`w(ea/dap - en/dan)`; the `TRI` kernel and `staligner.reference` both kept only
`w·ea/dap`, understating it by the negative-distance term (a central difference
on the same `z` reads 0.576 where the port had 0.0856). Fix: both terms.
STAligner's diff `4.27e+04x` FAIL -> `0.0622x` PASS.

4. **STACAME's joint step dropped the discriminator's contribution.** Upstream
backwards each discriminator's cross-entropy through the live `z` with
`retain_graph`, so those gradients also land on the generator and the epoch's
single clip+step applies them (`STACAME_trainer.py:721-733`, whose comment says
the separation was measured and reverted). The port only applied the final
adversarial term. Fix: the step's `dz` now accumulates into a separate buffer
and the backward takes `dz_total` — so the parameter gradient is the one of the
sum while the objective's own `dz` — the quantity a diff test compares — stays
what it was. Diff `5.48e+03x` FAIL -> `0.0727x` PASS.

5. **STAMO, two deviations at once.** The discriminator's backward was missing
its `lam_align` — upstream multiplies the adversarial loss itself
(`stamo.py:375-376`), so the port's `dugrad` was exactly `1/lam_align = 20x`
small and the generator side carried the wrong sign, leaving the
discriminator's RMSprop to step on a 20x-too-small, inverted gradient. And the
adversarial gradient was routed to the sample `z`, while upstream's
discriminator reads `u[k].mean` — the posterior mean `loc` (`stamo.py:364`), with
no `std` dependence; through `dstd = dz*eps` it leaked into the std head and
every layer before it. Fix: the `lam_align` factor and sign on the
discriminator's backward, and the term added to `dloc` after `dloc = dz` but
before the loc attention backward. `51/164` rows over the bar -> `1`, and that
one (seed 7, `grad.k0_a1s`, 1.58x) is the instrument: its absolute difference is
2.3e-8 against a reference of 2e-3, while torch's own f32-vs-f64 floor at that
seed is a fiftieth of what it is at the other four, which is what tightens the
bar to 7.3e-6. Four other seeds report zero rows over.

L0t needs torch, which the port exists to avoid, so it is not part of
`check_all`. It runs the two sides in two interpreters, because no environment
holds both stacks (the port needs `wgpu`, python ≥ 3.11; upstream needs torch):

```bash
.venv/bin/python -m tools.torch_diff_stagate --side port --out /tmp/p.npz
STAGATE_SRC=<...>/STAGATE_pyG <torch-env>/bin/python \
    tools/torch_diff_stagate.py --side torch --out /tmp/t.npz --in /tmp/p.npz
.venv/bin/python -m tools.torch_diff_stagate --side compare --out /tmp/p.npz --b /tmp/t.npz
```

L2 is the level that closes (3), and it is the level a reader of the paper
actually cares about.

**The host side has its own version of this ruler, and it is not a transcription.**
STAMO's guidance graph, its minibatch collate and its epoch loop are pandas and
networkx code, so `check_stamo_loop` runs **upstream's own functions and
classes** — `rna_anchored_guidance_graph`, `AnnDataset`, `GraphDataset`, the
`fit` plugin state machines — inside this interpreter, with stand-ins only for
`pybedtools`' interval stream and the handful of tensor calls
`k_hop_subgraph` makes. The port's `Trainer` then drives the port's `Step`
through the port's `fit` for two epochs, and the parameter trajectory is
compared to a float64 reference driven by the port's own batches. Three rows
keep that section from being vacuous: the fetched edges are a strict subset of
the encoder's graph with every negative absent from it; zeroing the RMSprop
moments between two otherwise identical steps moves the weights by 2.0e-2; and
a reference that feeds the fetch to *both* halves — the single-edge-set
behaviour `Step` had before — misses the bar by 7e4x on step 0. The section
reads 256 quantities, worst 0.07x its bar. From outside,
`tools/mutate_stamo_loop.py` breaks one piece at a time — the neighbour
expansion, the anneal schedule, the edge normalisation, the seed, the graph
loader's order — and each of the five turns a named row red, so the check is
measuring the port rather than agreeing with it. `tools/mutate_hcvvv.py` does
the same for `check_hcvvv` with four perturbations of the criterion (alpha off
by 1e-9, beta 0.999, heights scaled by 1+1e-9, merge sizes off by one); a
mutation counts as caught only when a *claim* goes red, not when the driver
merely exits nonzero.

STAligner's MNN construction gets the same treatment in `check_mnn`: upstream's
`create_dictionary_mnn` runs with a stand-in only for the AnnData container (and
for sklearn's keyword-only `n_neighbors` call), and the comparison is by
**ordered** contents -- pair keys, anchor order, partner-list order -- because
that order decides which partner the triplet loss calls positive. The reference
interpreter has no hnswlib, so it takes upstream's exact branch; the product's
default is the HNSW branch, and the check measures the gap (at 200×200 spots
and k=20, 21 of 2,217 exact mutual pairs do not survive) rather than equating
the two. Its triplet rows run `train_STAligner.py:194-226` on upstream's
dictionary with a seeded stream.

## L1 — module tests

Two different things sit under this level, and only one of them exists.

**The device-free tier exists**: `python -m tests.quick`, no Vulkan, no
pandas/sklearn/scanpy/networkx. The runner prints its own test count, skip count
and wall time, so no number is maintained here — a literal repeated on this page
is the kind that goes stale the next time a test is added. It covers the logic that does not need a card — MNN
pairing, STAMO's schedule, datasets, guidance graph and `fit` driven
by a stub trainer, the error taxonomy, the schema emitter, and STAGATE's radius
derivation (values derived by hand from the code, not compared against a second
copy of it). It is possible because `kernels/core.py` imports `wgpu` lazily, and
`tests/quick/test_import_invariant.py` asserts that property in a fresh
interpreter: a helper that starts constructing a `Device` fails there instead of
turning every unit test into a GPU test.

**The remainder is still to write**: the numeric kernels themselves — the pieces
that are only exercised inside a whole tool — at one small shape each, on the
device. The check suite runs one process per module — the count is in the L0
row above — and takes several minutes (`check_gw` alone is ~300 s at the real
5000×5000 shape), so these are worth having for the inner loop:

| Piece | Now tested by | Quick test to add |
| --- | --- | --- |
| `core.gemm` (strided, vec4 NN path) | inside every tool check | shape sweep vs float64, one call each |
| `core` Adam / SGD | inside `check_epoch` | one step vs the closed form `lr·sign(g)` |
| batch norm | inside `check_stax` | forward/backward at one shape |
| reductions (MSE, sums) | inside `check_epoch` | `sum`, `dot`, `max` at a grid-stride boundary |
| per-edge passes | inside `stacame`/`stalocator` | a synthetic graph with 1 edge, 1 node, and > 65 535 edges |

`STATOOLS_QUICK=1` skips the real-shape cases; `slow` marks anything that takes
more than ~10 s. Both are for the developer loop, not for the acceptance claim.

## L2 — tutorial reproduction, tool by tool

Method: take the tool's own tutorial (its repository's notebook or README demo),
same input data, same seed, same parameters; run upstream and this package; then
compare the **output the paper reports**, not the tensors. For clustering tools
that is the embedding plus an ARI against the tutorial's own labels; for
imputation that is a correlation on held-out spots; for gene tools that is the
ranked gene list.

Every card carries the resulting class (`exact` / `close` / `within_spread` /
`structural` / `partial`) with a one-line note; `python -m statools acceptance`
prints that table. The numbers stay here -- the card is the claim, this page is
the evidence.

The protocol is the driver plus the row below. ADR 0005 proposed a
`docs/tutorials/<tool>.md` page per tool, but those pages were never written,
so they are not the record; the driver and its row are.

Two rules that make the comparison meaningful:

- the tutorial's parameters and seed are fixed by the `tools/run_l2_<tool>.py`
  driver (command line or pinned default) before the run, and the row below
  records the data and protocol it used, so the comparison is not tuned into
  agreement;
- the reference result is the **tutorial's committed output** (or a rerun of the
  upstream code at a named commit), never a rerun of this package.

| Tool | Upstream entry point | Blocking input | Port | L2 status |
| --- | --- | --- | --- | --- |
| STAGATE | `Train_STAGATE.py` | h5ad + spatial graph | whole epoch | **done** on DLPFC 151673: ARI 0.5814 vs upstream 0.5147; the measurement is the 151673 section below |
| STAligner | `train_STAligner.py` | 4 sections + MNN pairs | whole epoch + triplet | **measured, re-run 2026-11-25 after the `_prepare` order fix** (`run_l2_staligner.py`, 14,364 spots in four sections, `seurat_v3` 5000 per section -> 1,125 shared genes, radius-150 graph of 97,560 directed edges, 1000 epochs = 500 plain + 500 triplet, 90.0 s): ARI **0.6080** against the tutorial's 0.6260, both clustered by mclust EEE. The same latent under k-means scores 0.3241, which is why the engine and the port's numbers are quoted together. The pre-fix 0.5743 was measured on the subset-normalised matrix and is superseded |
| STACAME | `train_STACAME.py` | two species/modalities + MNN triples (MNN construction is now `kernels/mnn.py`) | joint round | **T4 reproduced within seed spread** (`run_l2_stacame.py`, MERFISH human1 + mouse1, 1500 epochs, 59-61 s per seed): the assembly matches the tutorial's own printed structure -- mouse graph 540 radius edges and human 108, both exact -- and the joint latent clusters at the tutorial's mclust(9) to **mouse 0.6973-0.8098 (mean 0.7532) / human 0.4459-0.5456 (mean 0.5000)** over seeds 666/0/1 against the tutorial's **mouse 0.644 / human 0.423** -- all six runs above their reference, +0.11 on mouse and +0.08 on human at the means. These are the numbers after the 2026-12-03 MNN fix: the pairing now runs in the homolog block's PCA(50) (upstream's `if_pca_before_mnn=True`, default `mnn_pca_dim=50`) instead of the raw 127-gene block. The controlled A/B on the same driver and seeds puts the raw-block arm (`--mnn-pca 0`) at **mouse 0.6575-0.6942 (0.6767) / human 0.3911-0.5126 (0.4507)** with **58** mutual pairs against **60**; the human arms overlap inside the seed spread, the mouse PCA arm clears the raw arm's maximum at every seed. The pre-fix row's 0.6603-0.7766 / 0.3637-0.5964 does not match either arm on today's data, so the same-day A/B is the comparison to quote. The tutorial's mapping was recorded swapped until 2026-11-25: cell 12 of `Tutorial4_Cortex_MERFISH.ipynb` prints 0.644 then 0.423 in Mouse-then-Human order (`species_section_ids` order, confirmed by the UMAP titles it draws), so mouse is 0.644. The notebook's other readout (cell 16, one joint mclust(9), measured on the pre-fix latent) gives mouse 0.6262-0.6967 (mean 0.655) / human 0.2772-0.4460 (mean 0.369) against its own 0.64 / 0.334. **Which code path these rows measure:** they come from this driver, which gives each species its own `max_spec`-wide window (`n_homo + code_of[species] * max_spec`). The packaged entry point (`statools.stacame`) dropped that per-species offset until 2026-12-03, so API-path runs before that date are not comparable to these rows; `tests/quick/test_stacame_blocks.py` now pins the layout without a device |
| STAGE | `model.py` | h5ad + HVG + coords | whole step | **re-run 2026-11-25 after the `_prepare` order fix** (`run_l2_stage.py 200 512 dump.npz` then `STAGE_SRC=upstream/stage run_torch_stage.py --data dump.npz`, 600 steps, the same matrix, split, batches and SWD projection stream, DLPFC_151676.h5ad): the tutorial's readout `decoder(coords)` in eval mode is **0.168** upstream and **0.133** in the port, while the encoder round trip agrees at 0.159 / 0.158 and per-gene agreement between the two recoveries is median 0.729. The pre-fix pair (0.165 / 0.155, batch-statistics deviation costing 0.005 on the upstream side) no longer describes this input: upstream's batch-statistics path now scores the same 0.168 as its eval path. **The 0.035 is the training trajectory, not the decode path** -- a same-weights, same-latent comparison puts the two decoders at per-gene Pearson **1.0** (max |output difference| 1.6e-5), and batch statistics cost 0.0125 against eval-mode running estimates on those weights. Over ten seeds at this budget the port spans 0.0415-0.1638 (median 0.1323) and upstream 0.1108-0.1740 (median 0.1550); at 1,000 epochs upstream reaches 0.255-0.269 against the port's 0.170-0.192. Control, 1-hop spatial mean: 0.061. The tutorial prints no number (it plots a per-gene Pearson boxplot) and trains 10,000 epochs where this comparison runs 200 (600 steps) on both sides, so the pair measures agreement at a 50x smaller budget, not the tutorial's converged fit |
| STAX | `trainer.py` | h5ad + HVG (`seurat_v3`) | whole epoch | **twelve slices on tutorial 1's own protocol** (`run_l2_stax.py all 300 0`, cells 38-39: HVG 5000 by `seurat_v3` on counts, the whole matrix normalised then subset, a Radius-150 graph, 300 epochs at seed 0, five domains for 151669-151672 and seven elsewhere, mclust EEE on the latent mean, plus `mclust_R`'s radius-50 label smoothing): port **0.5143 raw / 0.5407 smoothed** mean against the same twelve slices through upstream's `Model.fit` on the same matrix, graph and engine, **0.5305 / 0.5579**; paired mean delta -0.016 raw, -0.017 smoothed, \|delta\| median 0.054. The tutorial's 0.5763 sits 0.018 above the rerun, and the two sides cross per slice in both directions (151509: 0.462 vs 0.697; 151670: 0.353 vs 0.255) because the optimisation dominates at this budget -- upstream moves 0.02 run to run at one seed and the port 0.055 across seeds 0/1/2 on 151507. The partitions the two implementations produce agree at ARI 0.654 raw / 0.705 smoothed across the twelve (spread 0.506-0.893), so the plan's 0.8 bar holds on two slices, not in general. The earlier 0.4394 came from the STAGATE helper's matrix and defaults (3000 `seurat` genes, derived radius 274, 400 epochs at seed 42, seven domains everywhere, no smoothing) -- five protocol differences, not a port defect. Features are expression, not LSI: LSI is upstream's **epigenomics** input (cells 13-15), where `X` becomes `X_lsi`; `prep.reduce_lsi` reproduces it bit for bit (`tests/check_lsi.py`) for that entry |
| STAMarker | `pipeline.py` | h5ad + config | classifier + saliency | **done, five members** (`run_l2_stamarker.py`, 400 epochs, 5 members, 95.5 s on 151507, re-run 2026-11-25 after the `_prepare` order fix): mean per-member ARI **0.5124** (spread 0.4920–0.5237) against the tutorial's 5-member 0.5282; the members' co-association consensus reaches **0.5229**, above the member mean and inside the spread, so neither ordering is claimed as an improvement. The pre-fix numbers (mean 0.5232, consensus 0.5180, consensus *below* the mean) were measured on the subset-normalised matrix and are superseded. mclust is an optional engine and is installed here; the L2 driver clusters with the tool's own `_cluster`. The marker half has its own driver (`run_l2_stamarker_markers.py`, 5 members, 400 autoencoder + 300 classifier epochs at the tutorial's alpha=1.5), scored against truth-derived top-20 layer markers (Welch's t on the same 3,000-gene matrix the classifier sees, never an input to it). The classifier loss is a fork and both sides are measured: upstream's `marker_loss="batch"` (legacy option) collapses -- each member puts 63-88% of the 4,226 spots in a single class (mean largest-class share 0.763) and the five members use two classes in total -- and its table scores **AUC 0.740 / recall@20 0.40 / own-domain specificity 0.181**, the last barely above the 0.143 chance. `marker_loss="class"` (default since 2026-12-16, class-axis cross-entropy on logits) keeps the **same domains** (ARI between the two partitions 1.0000, consensus 0.5229 on both) and scores **AUC 0.909 / recall@20 0.736 / specificity 0.335**, largest class 27.8%. The fork moves the marker table, not the domain result |
| STASCAN | `run_STASCAN.py` | Space Ranger positions + H&E image | VGG16 stack | **done, within one validation row** (`run_l2_stascan.py`, 200 epochs, 273 s): the split is the tutorial's exactly -- 288 prior spots, four classes (25/76/7/180), 231 train / 57 validation -- and val_accuracy reaches **0.8596 = 49/57** against the tutorial's 0.8772 = 50/57. The earlier 0.7193 was the driver's 50-epoch default, not a defect; the default is 200 now because 231 training crops reach train accuracy 1.000 by epoch 200 either way |
| STAMapper | `pipeline.py` | scRNA + ST pair | whole step, 5 relations + 12 heads, and `train_minibatch`'s schedule | **the transfer task runs on upstream's training schedule** (`run_l2_stamapper_xfer.py`, 18,586 spots + 30,370 reference cells, 154 shared genes, 12 reference classes): the graph is upstream's -- express 1,451,057 edges, `similar_to` 392,090 directed (reference 234,990 restricted to same-label pairs / section 157,100), 5-NN on 30 PCs per block; features are upstream's too -- `normalize_default(target_sum=None)` (median library size per block, then log1p) followed by a per-gene z-score. C is the reference's 12 classes; the section rows carry no training label and a device row mask keeps them out of the loss (`sm_lsce`). `batch_size=8192` is one permutation of the 30,370 training rows per epoch, consumed batch by batch with a shorter tail (`DataLoader(shuffle=True, drop_last=False)`), both loss normalisers taken over each batch: 4 optimizer steps per epoch, while `batch_size=None` is one whole-graph step per epoch. The run returns the best epoch's logits; upstream's early stop (100 epochs without a new best, only after epoch 500) never fires in the four 500-epoch runs (their best epochs are 162-364). Same pair, seed 1234, h_dim 256: **0.8642 / 0.6153** at 500 whole-graph steps and **0.8589 / 0.5374** at 500 minibatch steps (125 epochs). At 2,000 minibatch-8192 steps, h_dim 512 -- 500 epochs, the budget of the upstream measurement -- seed 1234 gives **0.8765 / 0.6096** and seeds 1/2/3 give 0.8756 / 0.6518, 0.8757 / 0.5757 and 0.8742 / 0.6034. The authors' pipeline on the same pair scores **0.86495 / 0.59467** at 500 epochs (measured 2026-11-25 on their own code; the paper reports 0.869 / 0.596): the four 2,000-step runs are 0.005-0.008 above the paper's 0.869 and 0.009-0.012 above the measured accuracy, and, except seed 2 (0.5757), 0.009-0.057 above the measured macro F1; the whole-graph run matches the measured accuracy to 0.0008 and beats the measured macro F1 by 0.021; the 125-epoch minibatch run is below both. The 1e4 feature scaling the port used before was first ablated under the earlier sentinel-class protocol (0.043 accuracy / 0.022 macro F1 at 2,000 steps, seed 1234). 2026-12-09 re-ran that ablation under the current protocol (`tools/ablate_stamapper_norm.py --target=1e4`, same 2,000-step h_dim-512 defaults, seed 1234): **0.8264 / 0.5248**, against **0.8730 / 0.5976** for the default median normaliser at the same settings -- 1e4 costs 0.047 accuracy and 0.073 macro F1, so the default is worth more than the old record suggested. The port's train-mode dropout is upstream's: `dropout_hidden=0.2` after each layer's activation (the embed layer too, since `CGGCNet` passes its `dropout` down to `_build_embed_layer`) and `dropout_attn=0.6` on the head's softmax'd coefficients, with a fresh mask drawn per forward; passing 0 for either is the eval path. The metrics above were measured with both at 0, before dropout existed. 2026-12-09 re-ran the same protocol at the default dropout (0.2 / 0.6): 2,000 minibatch steps, h_dim 512, seeds 1234/1/2/3 give **0.8730 / 0.5976, 0.8676 / 0.5899, 0.8697 / 0.5944, 0.8740 / 0.6002** (accuracy mean 0.8711, macro F1 mean 0.5955 -- the paper reports 0.869 / 0.596 and the authors' measured run 0.86495 / 0.59467, so the headline numbers hold with dropout on); at 500 whole-graph steps, h_dim 256, seeds 1234/0/1/2 give 0.8379 / 0.5560, 0.8478 / 0.5258, 0.8412 / 0.5563, 0.8471 / 0.5194, which is 0.02-0.03 accuracy and 0.06-0.09 macro F1 below the dropout-0 whole-graph record (0.8642 / 0.6153) -- the expected cost of dropout at that shorter budget. What still differs is the `num>1` ensemble (not built) and the default best-step rule. The transductive driver (`run_l2_stamapper.py`, the section's own labels as the target) scores **0.7277 / 0.6056** and is a fit on labels the model saw |
| STALocator | `model.py` | scRNA + ST pair | whole GAN round, 9 losses, OT plan | **runs both halves** (`run_l2_stalocator.py`, human MTG -> DLPFC 151673): 5,000 integration steps (44.5 s) and 5,000 localization steps (20.6 s), then the tutorial's readout -- `map_B` to the nearest spot and the per-cell-type distance table (L2/3 IT 3548.7, L4 IT 2528.8, ... Oligodendrocyte 54.5). The tutorial draws that table as a boxplot and prints no number |
| STADiffuser | `cli.py` | h5ad + spatial net | sampler + one denoiser step + autoencoder | **done against an upstream rerun, and the bar itself was wrong** (`run_l2_stadiffuser.py` for the port; `stadiffuser_inputs.py` writes one `.npz` of matrix and edges, `run_torch_stadiffuser.py` trains the authors' own `SpaAE` on it -- the pair shares a file rather than importing across environments, as the STAGE and SEAREG pairs do). 151676, 3,431 spots x 3,000 genes: the port's radius-150 graph is **edge-for-edge identical** to the tutorial's `uns['spatial_net']` (23,397 directed edges including self-loops), so graph and matrix are not variables. At 2,000 epochs on the port's matrix the authors' model scores per-gene reconstruction Pearson **0.100** and the port **0.111**; at 30 epochs the authors' model scores 0.003 against the port's 0.005. Neither number is high because of the bottleneck, not the training: PCA(32) on the same matrix tops out at **0.132**, and the best linear decoder of the authors' 32-d latent reaches 0.123 -- so the earlier reading ("0.005 is no reconstruction") was a bar no implementation could reach, and the readout is now quoted against that ceiling. Raw counts (`--x tut`, what `cli.py` actually trains on) give 0.057 at 2,000 epochs against a 0.145 ceiling, which is why `get_recon(apply_normalize=True)` normalizes before reading. Denoiser unchanged: loss 1.3336 -> 0.2793 in 100 steps against a predict-zero score of ~1.003. `batch_size` adds the authors' `NeighborLoader` path (`num_neighbors=[5, 3]`, one step per sampled subgraph, cosine learning rate over epochs); the sampler's batches are compared batch-for-batch with torch_geometric 2.7.0's loader on a graph whose degrees do not truncate (`test_neighbor_batches_match_the_recorded_loader_batches`). Two facts came out of wiring it: a per-batch model must be `release()`d or wgpu-native keeps its buffers through the pipeline's bind-group cache (measured 122 MiB per 600-node model, 24 GB after 200 build-and-drop cycles; 481 MiB steady with `release()`), and a batch whose spots are all isolated in the radius graph has no edges to attend over and is skipped (those spots are already in `graph['isolated_spots']`). The per-batch model now hands its weight and optimizer buffers to the next batch (`shared=`), so only the batch's own graph buffers are rebuilt: `tests/check_stadiffuser_resident.py` holds the carried design to the rebuild's losses and parameters, and the controlled A/B at tutorial width reads **105.4 -> 53.2 ms/batch** for the autoencoder and **613 -> 367 ms/step** for the denoiser. The 151676 run (30 autoencoder epochs, 100 denoiser steps) falls from **737.9 s to 218.7 s** in wall (same-day baseline; the baseline ran beside other GPU work, so the controlled A/B is the figure to quote), with `pearson 0.06219821474214371` and `ae loss 0.754583 -> 0.644021` bit-identical |
| STAVelo | `Train_STAVelo.py` | spliced/unspliced layers | rate head + two cosines | **structural bar met exactly; preprocessing now scvelo 0.2.5's** (`run_l2_stavelo.py`, 1000 epochs in 9.4 s of epoch loop): **3,430 spots / 19,954 directed edges / 1,000 genes**, the tutorial's own 3430 / 19954 / 1000. The spot and edge counts need the tutorial's inputs: the file's 3,455 spots include 25 with no layer (the tutorial's loom-and-annotation intersection drops them; keeping them moved the graph to 23,495 edges), and the 19,954 excludes the self-loops `Cal_Spatial_Net` removes before printing. `filter_and_normalize` now follows scvelo 0.2.5 rather than a log1p approximation: the shared-count filter sums spliced+unspliced only on spots where both layers are positive (**6,441** genes pass `min_shared_counts=2`, not the earlier 12,273); each layer is divided by its own pre-filter, full-width library size scaled to that layer's median (1,983 spliced / 191 unspliced), not by 1e4; the 1,000 genes are chosen by scvelo's Seurat dispersion on the **unlogged** scaled spliced matrix (`log(var/mean)`, Bessel variance, 20 equal-width bins over `log1p(mean)`, z-score per bin); and the model receives the layers **unlogged**, because scvelo 0.2.5 logs `adata.X` only. The fit is mean cosine **0.660 on `ds` and 0.942 on `du`**, velocity smoothness **0.618** (the entry itself, on the same preprocessing, graph and 1,000 genes: **0.655 / 0.943 / 0.612** -- the residual is the kernel's float32 training path; the observed moments are float64 edge-wise accumulation now, matching the driver's sparse float64 to 1e-7, and the entry's earlier 0.649 / 0.932 / 0.606 came from its dense float32 weight matrix, which needed 45 GB at 61,605 spots (a float64 n² bincount plus the float32 copy) and was replaced). The tutorial prints no accuracy to compare against |
| STAMO | `stamo.py` | two modalities + guidance graph | the whole step and the host side | the port's step and host objects are checked against upstream's own classes (`check_stamo_loop`). **The historical tutorial run was an upstream baseline**: the old driver executed the **upstream torch package** in a dedicated `omics-stamo-1.0.0` environment (STAMO 1.0.0 + torch 2.7.1+cu128 + anndata 0.10 patch + bedtools) through the historical adapter (now replaced by a standalone driver), `--clustering=tied_gmm`, 300 max epochs, 2026-11-29: ENCODE mouse-brain CUT&Tag reference (`P22_H3K27ac_cuttag.h5ad`) + RNA, **9,370 spots**, modalities **4,527 RNA / 17,391 CUT&Tag** features, `rad_cutoff=1.3` giving **37,084** spatial edges per modality, a **genomic guidance graph of 21,918 nodes / 57,018 edges** (14.3 s), training **1,371 s** with early stopping at checkpoint 91/300 (peak 0.395 GB), then tied-GMM domains **7** (9.7% largest, sizes 166-2,922); RNA-vs-CUT&Tag ARI of the two latent partitions **0.5029**. It shows the upstream package runs on this input. **The port's own tutorial-scale run** (`tools/run_l2_stamo_port.py 300`, 2026-11-30, same two files, same 4,527 / 17,391 column cut) then ran to its own early stop: **225/300 epochs** (best 194, 16,425 steps, learning rate decayed to 2e-6), **3,871.9 s** including the three mclust passes (~290 s), a guidance graph of **21,918 nodes / 36,016 edges** where upstream's was 21,918 / 57,018 (the gap is the peak set, not the graph: upstream builds the graph over the 100,000 high-variance peaks selected out of the file's 125,158 (`n_peak`) and keeps the 17,391 reachable from RNA HVGs -- gene-proximal by construction, about 17,550 gene-peak pairs -- while the port takes the top 17,391 by variance, only 6,928 of which intersect a gene window (7,049 gene-peak pairs)), vae_loss 2.5868 -> 1.0451, **7 domains** in each modality (sizes 630-2,571), and a between-modality latent ARI of **0.7057** against upstream's 0.5029. The ARI gap is **not** a like-for-like comparison: the port runs one fit stage where upstream runs pretrain -> FGW pairing -> fine-tune, represents peaks by log1p counts rather than the tutorial's LSI, cuts domains with mclust EEE rather than a tied GMM, and stopped at 225 epochs rather than 91. What the run establishes is the shape on the tutorial's input and the size of the gap the three deviations leave; it does not establish that the port is better (see the gaps table in `PORTING.md`). The tutorial prints no accuracy for this case, so the run is its shape on its input. The runner seeds torch for determinism; `pybedtools` 0.12 needs the host shim in `tools/run_l2_stamo.py`. The `.statools/src` copy of STAMO imports `anndata.abc` and does not load under anndata 0.10 -- the patched installed package in the env is what ran |
| STAVAG | `STAVAG.py` | AnnData + coordinates | the whole fit: LightGBM's gain importance per axis, the shuffled baseline, the empirical null, modules | **tutorial Case I runs** (`run_l2_stavag.py`, 666 spots x 17,138 genes, 17.6 s): 78 DVGs on x and 67 on y from 2000 HVGs, their 134 distinct union feeding the modules pass, complete-linkage cut at 6 giving sizes [5, 11, 17, 23, 32, 46] (sum 134), export columns `Feature, Importance`. The tutorial prints no number (a dendrogram and the module count), so this is its shape on its input; the statistic itself is compared against upstream's own `DVG_detection` / `TVG_detection` / `gene_modules` in-process by `check_stavag` at a pinned seed |
| SEAREG | `train.py`, `multislice/balanced.py` | counts + motifs → graph (`tools/seareg_graphs.py`) | whole epoch: single-slice group sampler, and T6's four-slice loop with the adaptive depth gate | **T6 measured** (500 epochs, bpr 0.15536 vs recorded 0.15345; a 2026-11-29 rerun after the `r_dna` fix reproduces it at 0.155355, so that fix does not move T6; domains inside the recipe's run-to-run envelope, below the proposed 0.8 bar — see below). T1 300 epochs 0.46474 vs 0.44455, and the gap is initialization: from the same epoch-1 weights (the kernel's `--save-init`), the authors' torch code and the kernel both land on 0.464743 at epoch 300, so what separates 0.46474 from the recorded 0.44455 is where the run started, not the port. The motif readout is the authors' own: `kout = k1 + k2` is exported with the trained motif table and every motif's cosine contrast to each domain (`analysis.py`'s motif branch), and `check_seareg` now holds the device's `kout` and its gradient against the float64 transcription. The DNA term's `r_dna` had been folded into the adjacency, which squared it on the second pass and scaled the motif table's gradient by it; it now weights the peak half of each `D` application only. On T1 `rd` is 0.0366, so that correction moves the unpaired 300-epoch bpr by 2.4e-04 (0.46498 -> 0.46474) -- a fidelity fix, not the explanation of the T1 gap. T2–T5 run for timing; the downstream analyses beyond the motif contrast are now host-side: every run exports the propagated peak table and each peak's cosine contrast to every domain (`uns['seareg_peaks']`), `seareg_regulatory.take_distal` keeps a region's top 10 % of usable positive-contrast peaks, and `interval_support` gates them by >= 50 bp and >= 10 % of the candidate's length. The measured-count readouts Figs. 6b/6d need — per-region CPM-log peak contrast, shared-interval domain-profile matching with a permutation null, cross-section Spearman, and similarity registration with a coherence null — are now in `seareg_regulatory` as well (`peak_contrast`, `match_domains`, `rank_agreement`, `register_sections`), and the historical external P22 comparison matched the recorded numbers (17/17 rows, plus the 200-permutation nulls). T6's multislice loop is also a public entry now (`seareg(..., slice_key=...)`, per-slice samplers, rotated balanced updates, shared Adam, gate refresh), and `tests/check_seareg_multislice.py` holds its two-epoch bpr sequence against the L2 driver's own log (0.680126 / 0.555086, matched to the printed 6 decimals; 30.5 s vs the driver's 36.4 s). The peak–gene half of the upstream P2G arrow is in the package now (`seareg_regulatory.peak_gene_association`: proximity plus Spearman co-variation across spots, BH over every tested pair, and a per-gene null against peaks on other chromosomes), and a historical external comparison reproduced the P22 reference -- 9,205 genes, 39,898 pairs, 13,147 at BH<0.05, Plp1 0.185 against a 0.015 null median. The motif->TF / PWM evidence chain is not ported: it consumes external TF-binding and PWM tables this package does not carry |

### Independent reference runs

The MNN, STAMO host-loop and STAVAG checks load pinned sources from `upstream/`.
Override with `STALIGNER_SRC`, `STAMO_SRC` or `STAVAG_SRC` only to test a different checkout.
Use `python -m tests.quick seareg_regulatory` for synthetic regulatory checks.
Paper-specific comparisons against external figures are historical observations and are
outside the package release checks.

For P22 set `STATOOLS_DATA` as described in [data setup](datasets/README.md).
Run the two commands in their respective environments. The first uses the installed
STAMO 1.0.0 package with compatible anndata, Scanpy, scikit-misc, pybedtools and
bedtools. The second uses statools with anndata and its clustering extra.

```bash
python tools/run_l2_stamo.py 300 --clustering=tied_gmm --out=/tmp/l2_stamo
python tools/run_l2_stamo_port.py 300
```

The standalone upstream driver requires genomic guidance. It reads the mouse M25
annotation under `tutorial/stamo/` or accepts `--gtf PATH`. It never silently substitutes
a graph based on feature rank. The 2026-11-29 numbers above belong to the old driver.

On 2026-12-16 the standalone baseline reproduced the recorded feature counts,
spatial edge counts and guidance graph size on all 9,370 spots. The full-data
check stopped at FGW. A one-epoch smoke run on a 768-spot subset completed
pretraining, FGW, fine-tuning and clustering. This checks execution only.

The three 2026-11-23 rows were run torch-free, the way a user runs them: `PYTHONPATH=src:. python tools/run_l2_<tool>.py` in an interpreter with wgpu + anndata, no torch installed in it.

Every row's kernel runs and is checked. The last column says how far that
port's tutorial reproduction has got; STAMO's row carries both runs — the port's
own (2026-11-30) and the upstream package's on the same input — because their
three protocol deviations keep the two ARIs from being read as a ranking (see
`PORTING.md`'s gaps table). Where a row names pieces as not ported, that is
what L2 still needs to *feed* it — data preparation and the missing pieces, not
port work.

## The final criterion: same effect, not same bits

L0 compares tensors; that is the developer's fast inner loop and it stays,
because it catches a wrong backward in seconds. It is not the final test.
The final test is **the tool's own tutorial, reproduced**: same data, same
seed, same parameters as the published tutorial, and the result compared to
what the upstream GPU implementation produced — at the level of the
**conclusion the tutorial draws**, not the digits.

"Basically the same" has to be a number or it is not a test. Proposed
thresholds, to be checked against each tool's actual tutorial run:

| Family | Compared | Proposed bar |
| --- | --- | --- |
| domain partitioning (STAGATE, STAX, STAGE, STAMarker) | partition vs upstream's, same seed | ARI >= 0.8 |
| marker / gene ranking (STAMarker, STAVELO, STAVAG) | top-100 gene overlap | >= 0.6 of the upstream list |
| embedding (all) | Procrustes-aligned correlation | >= 0.9 |
| alignment (STAligner, STACAME, STAMapper, STAMO) | cross-slice/species mixing | no worse than upstream, and >= 0.85 cell-type agreement |
| generation / imputation (STAGE, STADiffuser, STAX) | held-out correlation | within 5% of upstream |

These are proposals, not measurements: each is set before the comparison runs
and the measured value is recorded next to it. A tool whose tutorial we cannot
re-run (external weights, private data) is reported as *not demonstrated* —
never as passing.

### First measurement at model level: STAGATE vs upstream pyG

Not yet a tutorial reproduction — the same synthetic matrix fed to both
implementations, same hyperparameters (512/30, 150 epochs, lr 1e-3, seed 7),
same radius:

| | port (wgpu) | upstream (torch pyG) |
| --- | --- | --- |
| centroid distances between the 3 blobs | 10.19 / 13.83 / 3.90 | 10.97 / 14.64 / 3.95 |
| within-blob spread | 5.37 / 4.56 / 3.76 | 5.38 / 4.49 / 3.73 |
| mclust partition (spots) | 290 / 15 / 145 | 276 / 24 / 150 |
| graph edges | 2272 | 1822 stored + 450 self-loops |

Both implementations merge the same two blobs, because that synthetic matrix
does not separate them — the port reproduces upstream's *conclusion*, including
its failure. Two facts this measurement established and that are easy to
re-derive wrongly:

- **the model's graph is G + I.** PyG adds the self-loops inside message
  passing; upstream's `Cal_Spatial_Net` stores only the radius edges. A port
  that builds the radius graph and forgets the loops halves the embedding's
  within-blob spread (measured: 5.37 -> 10.16) while still passing a diff test
  written against its own convention.
- **the clustering is not the model.** The partition depends on mclust's tied
  covariance; comparing only partitions can hide an embedding difference that
  the geometry would show.

Reproduce with `tools/upstream_diff_stagate.py` (three sides: port / upstream /
compare — no single environment holds both wgpu and torch).

### Tensor-level: one Adam step against torch's own model

`tools/torch_diff_stagate.py` takes the same Parameters, the same edge list
(6,836 radius edges + 900 self-loops at n = 900), and one step each side:
forward, mse, backward, `clip_grad_norm_(5)`, Adam(lr 1e-3, wd 1e-4). The
parameters are compared *after* the step, so each number covers forward,
backward, clipping and the optimizer together.

| quantity | port vs torch | bar | torch f32 vs f64 |
| --- | ---: | ---: | ---: |
| embedding z | 6.86e-07 | 2.31e-05 | 7.2e-07 |
| reconstruction | 7.57e-07 | 2.65e-05 | 8.3e-07 |
| param w1 | 9.29e-06 | 3.90e-04 | 1.2e-05 |
| param a1s | 5.08e-08 | 2.00e-06 | 2.6e-08 |
| param a1d | 1.60e-08 | 2.00e-06 | 3.1e-08 |
| param w2 | 1.13e-05 | 1.12e-04 | 3.5e-06 |

`WORST OVERALL 0.101x its bar`. The embedding agrees with torch more closely
than torch's own float32 run agrees with its float64 run — the port is inside
the reference's rounding, not merely near it. Three data seeds (`--seed 11 23
37`) give 0.101×, 0.062×, 0.063×, so the pass is not one draw's luck.

### Tutorial-level: DLPFC 151673, the paper's own section

The first measurement at the level the user actually cares about — the tool's
tutorial data, scored against the annotation the tutorial is judged by:

| | ARI against the manual layers |
| --- | ---: |
| this port (wgpu) | **0.5814** |
| upstream STAGATE (torch pyG) | 0.5147 |
| the published result | ~0.6 |

Identical settings on both sides: 3,611 spots x 33,538 genes
(sha256 5770726366905546…, the same file the product's run recorded), 7
domains, radius 150 coordinate units, 3,000 HVG by `seurat_v3`, 1,000 epochs,
seed 42. Truth is the product's `bench/truth/dlpfc_q05.h5ad` (7 classes: L1-L6
and WM). The port is not worse than upstream on this run; the gap between the
two is the initialisation RNG, not the model.

Two things this run established that are easy to get wrong:

- **the exact VVV initialisation is mandatory, not an optimisation.** At
  n = 3,611 the unfixed mclust path does not finish and does not fail cleanly:
  it materialises n^2 p-by-p scatters (~100 GB) and dies. `_hcvvv.py` fits the
  same model in ~27 s and was verified to return an identical partition at
  n = 900 (0 of 900 rows differ).
- **epochs are not free.** Upstream did 1,000 epochs in 40 s on CPU; the port's
  per-epoch cost on the same shape is tens of times that. The port exists for
  the dependency, not the speed, and this is where it shows.

This is one section and one seed. It is a measurement, not a generalisation.

### Tutorial-level, second slice: DLPFC 151676, the one Tutorial 1 actually uses

151673 above is the paper's section; Tutorial 1 is 151676, and that slice ships
with an annotation file (`151676_truth.txt`, barcode → Layer_1…WM; 29 of 3,460
spots blank). Same entry point, the tutorial's knobs, scored against those
labels:

| | ARI |
| --- | ---: |
| Tutorial 1 as published (tf1) | 0.60 |
| this port (wgpu) | **0.6163** (3,431 labelled spots, 1,000 epochs, 16.9 s) |

    python tools/run_l2_stagate.py 1000

3,460 spots x 33,538 genes → 3,000 HVG (`seurat`), 7 mclust domains, seed 42,
radius at the default. The two slices are not a series and must not be
averaged: 151673 was scored against `bench/truth/dlpfc_q05.h5ad` with radius
150, 151676 against the authors' txt with the default radius. Each stands alone.

### Tutorial-level, six SEAREG tutorials: the T6 four-slice gate

T6 is the tutorial that exercises everything: four embryo sections (E11, E13,
E15, E18), 7 118 spots x 120 380 peaks, 53.0 M positives, 20 balanced updates
per epoch over all four slices, and the adaptive depth gate refreshed every 50
epochs. Its configuration is the authors' own `Embryo_multislice_
adaptive_depth_gate.json`: seed 1234, lr 1e-3, decay 1e-3, pn_r 5, spatial
weight 0.3, clip 0.5, negatives every 5 epochs, reshard every 100, 1000 null
permutations, 500 epochs.

Two controls make the comparison readable:

- **the same batches.** All 2 000 shard selections (500 epochs x 4 slices) equal
  `default_rng([seed, 0x5A17, epoch, code, pass]).permutation(n)`, which is what
  the shipped `per_slice_epoch_diagnostics.tsv` recorded. The sampler is a
  transcription, so the two runs see the same shards in the same order;
- **the same readout.** `tools/seareg_domains.py` is the authors' own
  row-L2 → PCA20 → 15-NN → exact-K Louvain procedure. On the *shipped*
  embedding it returns K=16 and ARI 1.0000 against the shipped labels, so the
  clusterer is not the variable in anything that follows.

| | shipped | this port |
| --- | ---: | ---: |
| final bpr (epoch 500) | 0.153454 | **0.155355** (reseed: 0.155233) |
| gate states | 11 | 11 |
| last gate mean / coverage / receiver | 0.1047 / 0.8557 / 0.1047 | 0.1038 / 0.8557 / 0.1046 |
| domains, K=16 | — | ARI 0.5479 (reseed 0.6037) |

See the [performance table](report-2026-12-03.md#五移植前后性能对照)
for the T6 cross-device run and the T1–T5 same-device comparison.

**The domain number is a measurement against the proposed bar, and it does not
pass it.** ARI 0.5479 against the shipped labels is below the 0.8 proposed for
domain partitioning. The control that explains it: two runs of this recipe
differ by ARI 0.5737 (the port against its own reseed), and the Gram-matrix
correlation — the basis-free comparison, since a LightGCN latent basis is
arbitrary — is 0.9818 against the shipped embedding and 0.9831 between the
port's two runs. The port learned the same geometry as a reseed of the original
pipeline would; the exact-K16 partition of this data is simply not stable across
training runs. Report the envelope, not the single number.

    python tools/seareg_graphs.py Embryo_multislice
    python tools/run_l2_seareg.py Embryo_multislice --gpu 0 \\
        --export /tmp/embryo.npz --out /tmp/embryo.json
    PYTHONPATH=/tmp/louvain_pkg .venv/bin/python tools/seareg_domains.py \\
        --embedding /tmp/embryo.npz --shipped <the shipped result directory> \\
        --control

Also measured, and the reason T1 is not reported as a reproduction: from the
same initial weights (the kernel's seeded draw, exported with `--save-init`), the
torch transcription reaches bpr 0.464743 at 300 epochs, which is the kernel's own
endpoint -- the pre-fix kernel reached 0.464980 from that draw (5.1e-04 relative),
and correcting `r_dna` closes the gap. From *its* own initialization the
transcription prints 0.444549, the notebook's last row. The 4.6% between 0.46474
and 0.44455 is initialization, on a plateau where a 300-epoch endpoint moves that
much between draws — not an arithmetic difference.

## What is deliberately not on this ladder

- **Reproducing a figure pixel for pixel.** The paper's figures are the
  upstream tools' plotting, which this package does not own.
- **A GPU CI matrix.** One maintainer run per release, with its adapter,
  driver, package versions and per-check worst ratio recorded beside the
  measurements it supports in this page, is enough for this audience; a
  self-hosted runner buys nothing until someone outside the group needs to
  verify a published number. ADR 0005's per-version `results/<version>/`
  directory has not been built, so this page and the `tools/run_l2_*` drivers
  are the record.
