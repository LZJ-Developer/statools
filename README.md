# statools

The group's spatial-transcriptomics models, reimplemented as kernels that run on
the GPU **without CUDA and without torch**. `pip install statools` pulls six
distributions — this package, numpy, `wgpu` (a ~12 MB wheel that reaches the card
through Vulkan), and the three `wgpu` itself needs (`cffi`, `pycparser`,
`rendercanvas`). No torch, no CUDA runtime, no compiler.

Every module is checked against a second, independently written float64
implementation of the same formulae. Each check sets its own bar from that
reference — 32× the floor a float32 evaluation of it measures, never below
2e-6, or a fixed value the file states (check_stage's gradient block uses 5e-3).
That shows **arithmetic agreement** — the port computes the same function to
float32 accuracy. A stronger bar sits at the same level of effort:
`tools/torch_diff_<tool>.py` compares against torch's own model from identical
weights, one optimizer step, parameter deltas included. Neither shows that a
result means what the paper's result meant; that requires reproducing each
tool's tutorial, and `docs/acceptance.md` is the ladder for all four levels.

```bash
python -m tests.check_all          # every check, 900 s each, PASS/FAIL per line
python -m tests.check_epoch        # one check, verbose
```

Run it from the repository root with the environment that has this package
installed (`python -m tests.…` resolves `statools.kernels` and `tests` together).
`check_all` runs each check in a child process with a deadline: a kernel whose
grid stride is zero does not fail validation, it stops the queue, and a check
run by hand then looks slow rather than broken.

## Install

```bash
uv venv --python 3.11 && uv pip install -e .
# the evidence, as it was produced -- from this checkout:
pip install -e ".[check]"          # the 21 L0 checks: scikit-learn, pandas, scipy, networkx, anndata, h5py, lightgbm
pip install -e ".[lgbm]"           # STAVAG's boosted-tree statistic (LightGBM)
pip install -e ".[keras]"          # the real Keras VGG16 weights (check_stascan's last section)
pip install -e ".[prep]"           # scanpy's LOESS HVG path (hvg_flavor="seurat_v3")
pip install -e ".[knn]"            # STAligner's MNN search (scikit-learn's NearestNeighbors)
pip install "statools[check]"      # the same extras from a published wheel
```

Python 3.11 is the floor because `wgpu` 0.33 declares it; numpy resolves to the
newest build available for your interpreter.

Vulkan needs a driver, not a toolkit: with the NVIDIA driver installed,
`nvidia_icd.json` is already in `/etc/vulkan/icd.d/` and `wgpu` picks the
discrete card. No CUDA runtime, no nvcc, no `LD_LIBRARY_PATH` surgery.

`python -m tests.quick` needs no extra: that is the point of the first rung.

## Versioning

The package is 0.x, and that is a working surface rather than a stability
promise: a minor release may rename, remove or change the behaviour of a public
function with no deprecation window and no migration path. A changelog entry for
that minor release is the only notice owed.

The rule changes the first time something is used — in a paper, in the product,
or in someone's pipeline. From the release in which a function is used, its next
removal or signature change follows NEP 23:

- it emits a `DeprecationWarning` for two minor releases before it goes;
- `stacklevel` is set so the warning points at the caller's line, not at this
  package's internals;
- both releases list the deprecation in their release notes.

"Used" is established by the citing paper or the release notes, not by the
function being public.

## The four test rungs

Each rung answers a different question. Only the first one runs without a
device, and that is an architectural property rather than a budget: a host
function that constructs a `Device` cannot be tested anywhere else.

| Rung | What | Runs on | Command | State |
| --- | --- | --- | --- | --- |
| unit | pure functions, no device, seconds | any machine, no Vulkan | `python -m tests.quick` | 63 tests, 1.9 s |
| L0 | a second, independently written float64 implementation per module | a device | `python -m tests.check_<tool>` / `python -m tests.check_all` | 26 checks, green |
| L0t | torch's own model from identical weights, one optimizer step | two interpreters, one with torch | `python tools/torch_diff_<tool>.py` | 13 |
| L2 | the tool's own tutorial, same data and seed | the data and the upstream environment | `tools/run_l2_<tool>.py` | stagate (T1, T9), stalocator (T2 via the public entry point), and the rest in `spatia/docs/l2-tutorials.md` |

The unit tier covers what is genuinely pure: `kernels/mnn.py` (kNN, mutual
pairs, the batch-pair dictionaries, the triplet index arrays), STAMO's host half
(`anneal_at`, `resolve_hyperparams`, `normalize_edges`, `Guidance`, both
datasets, and `fit` driven by a stub trainer), `ToolError`, `_schema.describe`,
and stagate's radius derivation and radius graph. Its invariant test runs the
host imports in a fresh subprocess and fails if `wgpu` is in `sys.modules`, so a
host helper that starts needing the card breaks the tier by name instead of
turning it into a GPU test.

## Public surface

Two consumers, one library.

An **agent** reads the tool's card — `id`, parameters with defaults and the
basis for each default, preconditions, output names, failure modes, and the
tutorial recipe with line numbers. Those cards live in the `spatia` product
(`config/tools/*.json`); this repository is where the engines they call come
from.

A **person** calls one function per tool:

```python
import statools
ad = statools.stagate(adata, spatial_key="spatial", n_domains=7, n_epochs=1000, seed=42)
ad.obs["domain"], ad.obsm["STAGATE"]
```

Before it runs anything, an agent can ask what this machine and this version can
do — the answers are JSON:

```bash
python -m statools doctor          # adapter, driver, optional engines; exit 1 with a fix if not
python -m statools schema          # every tool's parameters, emitted from the signatures
python -m statools schema stagate  # one tool
```

Failures are `statools.ToolError`, carrying a stable code (the 52 slugs the tool
cards already publish), a `fix`, and `retry_with` — the parameter values that
would be admissible given what was measured. A traceback is never a tool result.

Today two of the thirteen have an entry point — `statools.stagate` and
`statools.stalocator`; the rest exist as engines under `statools.kernels` and
are the next layer. They are named after the tools, so
`statools.stage` (the function a user calls) and `statools.kernels.stage` (the
engine it drives) coexist without a clash.

## Layout

| Path | What |
| --- | --- |
| `src/statools/stagate.py` | the reference public entry point: typed signature, numpy host prep, radius graph (G + I), `Epoch` on the device, mclust, provenance — the template the other twelve copy |
| `src/statools/stalocator.py` | the second public entry point, and the first with a *pair* of inputs: gene join by name, per-block scale, arpack PCA, `JointStep` + `SiteStep`, the keep filter and the landmark distance readout |
| `src/statools/errors.py` | `ToolError(code, message, fix, retry_with)` over the 52 failure slugs the tool cards publish; unknown codes are rejected at construction |
| `src/statools/_schema.py` | `Param(...)` metadata for `Annotated` and `describe(fn)` — the schema is emitted from the signature, never hand-written |
| `src/statools/_registry.py` | the `@tool` decorator; `python -m statools schema` reads this |
| `src/statools/__main__.py` | `doctor` (adapter, driver, optional engines) and `schema` |
| `src/statools/__init__.py` | the package root; the thirteen tool entry points land here |
| `src/statools/kernels/core.py` | shared machinery: strided matmul (incl. a vec4 NN path), convolution (implicit GEMM, tiled) and its backward, per-edge passes, reductions, Adam, SGD, bind-group cache |
| `src/statools/kernels/stagate_epoch.py` | a whole epoch in 4 submits, no host sync inside it; `target=` switches it to the untied decoder shape `STACAME_Decoder` uses |
| `src/statools/kernels/stax.py` | dual-head VAE with batch norm |
| `src/statools/kernels/stage.py` | STAGE's product step: encoder, sliced-Wasserstein term, decoder, two Adams |
| `src/statools/kernels/stascan_net.py` | STASCAN's VGG16 classifier end to end |
| `src/statools/kernels/stamarker.py` | classifier and saliency map |
| `src/statools/kernels/staligner.py` | cross-section triplet term at the embedding |
| `src/statools/kernels/mnn.py` | STAligner's MNN construction on the host: the kNN search (sklearn's `NearestNeighbors`, the `[knn]` extra — the same estimator upstream calls), the mutual pairs, the per-batch-pair dictionary and the triplet index arrays; no WGSL |
| `src/statools/kernels/stavelo.py` | rate head, two cosine terms |
| `src/statools/kernels/stacame.py` | multi-band RBF MMD and the multi-class discriminator |
| `src/statools/kernels/stacame_step.py` | STACAME's joint round: the decoder over the pretrain latent plus the auxiliary autoencoder (upstream's asymmetric pair), three triplets, four MMD blocks, one joint clip |
| `src/statools/kernels/stamapper.py` | 12-head attention classifier with label-smoothed weighted CE |
| `src/statools/kernels/stalocator.py` | STALOCATOR's discriminator half, both GAN modes |
| `src/statools/kernels/stadiffuser.py` | DDPM reverse chain with the 17-in/1-out denoiser; the GAT autoencoder (`SpaAE` forward, one `train_autoencoder` step, `decode`, `get_recon`) |
| `src/statools/kernels/stamo.py` | STAMO, both halves: `Step` is one training step on the device (two modalities, discriminator, both optimisers); `Guidance`, `AnnDataset`, `GraphDataset`, `Trainer` and `fit` are the host side — the guidance graph, the minibatch collate, and a trainer that carries the parameters and both RMSprop moments across minibatches. `Step` encodes the *whole* guidance graph and scores only the fetched edges, as upstream does (`stamo.py:401`, `:405`) |
| `src/statools/kernels/gw.py` | POT-compatible semi-relaxed fused Gromov-Wasserstein solver, resident on the device |
| `src/statools/kernels/stavag.py` | STAVAG's DVGs/TVGs: one boosted-tree model per axis, LightGBM's gain importance, then upstream's SPS / percentile / empirical-null tests (no WGSL: no gradients; `lightgbm` is the optional `[lgbm]` extra) |
| `src/statools/_hcvvv.py` | the exact closed-form VVV start for mclust, ported from the product; without it clustering a 3,611-spot embedding takes minutes instead of about a second |
| `tests/check_*.py` | 26 acceptance checks: one per port (`check_epoch` is STAGATE's), plus one for convolution and one for its backward; `stacame` has two (heads, joint round); `stamo` has three — `check_gw` its OT solver, `check_stamo` its model step, `check_stamo_loop` its guidance graph, minibatch collate, `Trainer` and epoch loop, run against upstream's own pandas/networkx code; `check_mnn` runs upstream's own `create_dictionary_mnn` against the MNN construction and compares the dictionaries in order (it needs scikit-learn, dev-only); `check_stavag` runs upstream's own `DVG_detection` / `TVG_detection` / `gene_modules` against the port with a pinned seed (it needs `lightgbm` and the STAVAG checkout); `check_stagate_api` checks the public entry point rather than the arithmetic, and `check_stalocator_api` does the same for the two-input one (schema, both input forms, and the six failure paths with the repair each carries); `check_hcvvv` runs `mclust_py`'s own VVV linkage (both of its paths) against the fast start in `_hcvvv.py`, and measures where the two trees part when the input has exact ties |
| `tests/quick/` | the device-free unit tier: pure host functions (MNN, STAMO's guidance graph/collate/schedule, `ToolError`, `describe`, stagate's radius graph) plus the subprocess check that the host modules import without `wgpu`; `python -m tests.quick` |
| `tools/` | benchmarks and probes (per-kernel timing, dispatch floor, epoch shapes); `torch_diff_<tool>.py` — the torch-side differential for each port, which needs a second interpreter and so is not part of `check_all` (STAVAG no longer needs one: `check_stavag` runs upstream in-process, since `lightgbm` installs here); and two mutation harnesses that break the code on purpose to show a check can go red: `mutate_stamo_loop.py` (STAMO's host side, five pieces) and `mutate_hcvvv.py` (`_hcvvv.py`'s criterion, four pieces — the failure modes there are fractional, so a check that cannot see a 1e-9 scale error is not measuring it). Four checks import `tools.run_stagate.graph` for their synthetic graph, so this directory is part of the checkout the suite needs — not part of the wheel |

Shapes follow each tool's golden run, so a module's cost is the cost of that
step at the size the paper ran it, not a toy size.

## What is deliberately *not* a dependency

A dependency is earned by "it is part of what the method *is*", never by "it is
one line of maths we would rather not write":

- **No OT solver package.** `gw.py` is the semi-relaxed FGW loop POT implements
  (same iteration, same stopping criterion); `check_gw.py` transcribes POT's
  own float64 code path bit-for-bit, so the claim is checked against the
  original rather than asserted. POT would be 176 MB and a compiled extension
  for one function of one tool.
- **scanpy and scikit-learn are optional engines, not dependencies** (`[prep]`,
  `[knn]`), each reached at exactly one call site and imported inside the
  function that needs it. The test is what the method *is*: STAligner's object
  is the MNN pairing, not the nearest-neighbour search, and upstream calls
  `NearestNeighbors` — so this does too. The hand-written search that used to
  sit there was 28x slower at 3,600 spots and 87x at 8,000. HVG is the same
  story at one site (`hvg_flavor="seurat_v3"`). The graph, the models and the
  OT solvers are written out, because re-deriving *those* is the port — and
  each has a check against the original.
- **No matplotlib / seaborn.** Preprocessing as a whole belongs to the caller:
  these modules eat arrays and return arrays, labels or scalars. Figures are
  the caller's business — a model that draws its own plot cannot be composed
  into a figure someone else is laying out.
- **No numba, no Cython, no compiled helpers.** The GPU path is WGSL; the host
  side is numpy.
- **h5py is optional** (`pip install -e ".[keras]"`) and used only by the last
  section of `check_stascan.py`, which loads the real Keras VGG16 weights. The
  module itself imports it lazily inside the function that needs it, so a
  plain install still runs everything else.
- **lightgbm is optional** (`pip install -e ".[lgbm]"`, 9.3 MB installed, of
  which 8.9 MB is the compiled `lib_lightgbm.so`) and used only by
  `kernels/stavag.py`. Unlike every other model here it is not re-implemented:
  STAVAG's statistic *is* a LightGBM boost, and writing our own
  gradient-boosted trees would answer a different question. The module imports
  it lazily; without it the tool raises `hvg_failed` with the install line as
  the fix.

Anndata — the file format, as opposed to any analysis package — is the natural
boundary for the thin front-ends that call these kernels; it is not a
dependency *here*, because no kernel in this repository reads a file.

## Provenance

Extracted from the `spatia` checkout's `algorithms/wgpu/`, where each number was
compared to the corresponding upstream model in `algorithms/packages/`, which
are copies of the lab's repositories under <https://github.com/zhanglabtools>
(STAGATE, STALIGNER, STAMARKER, STAGE, STASCAN, STALOCATOR, STAMAPPER, STAVELO,
STACAME, STAMO, STAX, STAVAG, STADIFFUSER). The float64 references in `tests/`
are written from those sources (`STASCAN/model.py`, `STACAME/…`, `STALOCATOR/…`,
…), not from the port: an error copied into both sides of a diff test passes.

Three things that provenance does not yet cover, stated here rather than left to
be discovered:

- the upstream trees are **patched working copies**; the patch and the commit
  each reference was read at live in the `spatia` checkout's
  `algorithms/MANIFEST.json`, not in this repository;
- a few references are seeded from the port's own initial weights
  (`check_epoch.py`, `check_stacame_step.py`), so a wrong initialisation would
  not be caught by them — the axis that is not covered is the initialisation,
  not the arithmetic;
- no check runs a downstream comparison (clustering, ARI, label agreement), so
  value-level agreement is all that is demonstrated. `docs/acceptance.md` is the
  ladder for closing that gap, tool by tool.

Design decisions and the measured cost of each step are recorded in the `spatia`
checkout's `docs/gpu-port-survey.md`.
