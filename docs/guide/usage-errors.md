# Ways to get a plausible wrong number

Every entry here produced, or would produce, a number that looks like a result.
None of them raises an error. They are the mistakes an agent makes when it has
the entry points but not the tutorial, and each one names the check that
catches it. Sources: `docs/acceptance.md` (L2 runs) and `docs/tutorials/<tool>.md`
(the protocol each number was measured under).

Use it as a pre-report checklist, not as reading. A number leaves this package
with a `run.manifest.json`; the checks below are what the record's `params`
should make checkable afterwards.

## 1. Which spots

| Symptom | Why the number still looks fine | Check |
| --- | --- | --- |
| 3,455 spots where the tutorial used 3,430 | the extra 25 carry no layer; clustering them changes only the graph | intersect the spot set with the annotation the comparison uses (STAVelo: keeping them moved the graph from 19,954 to 23,495 edges) |
| A subset that is not the selection the user confirmed | any subset clusters | the record's `inputs` hash must equal the materialised selection's |

## 2. Which genes, and in what order

| Symptom | Why | Check |
| --- | --- | --- |
| HVG flavour swapped (`seurat` vs `seurat_v3`) | both return a plausible gene list | the tutorial names the flavour; STAX T1 is `seurat_v3` **on counts**, 5,000 genes |
| Normalising after subsetting | the library size is then computed on the wrong denominator | STAX normalises the whole matrix, then subsets (0.4394 came from the reverse) |
| HVG count copied from another tool (3,000 vs 5,000) | more genes is not "more information" | use the tutorial's own count; the count is part of the protocol, not a knob |

## 3. The graph

| Symptom | Why | Check |
| --- | --- | --- |
| Self-loops fed into the neighbour mean | a self-loop's distance is 0, so its weight is 1e9; row normalisation then leaves `W ≈ I` and `W @ X - X` is cancellation noise (`\|ds\|/\|s\| ≈ 1e-10`) | build the neighbour matrix from `src != dst` only; `Data`'s `G + I` is for message passing, not for `W` |
| Radius graph built without self-loops | within-blob spread halves (measured 5.37 → 10.16) while every geometry test still passes | the model's graph is `G + I`; `Cal_Spatial_Net` prints only the radius edges, which is why upstream's 19,954 is not the model's edge count |
| Radius in the wrong unit | a tutorial's 150 is that slice's coordinate unit, not pixels everywhere | derive it (`2 × median NN spacing`) and record `nn_p50`; median degree outside [2, 30] means retry, not accept |
| Comparing edge counts across implementations | different conventions store different halves of the same graph | compare the partition or the edge *set*, never the count alone |

## 4. The domain count

| Symptom | Why | Check |
| --- | --- | --- |
| One `k` for every slice in a series | slices differ; STAX uses 5 domains for 151669-151672 and 7 elsewhere | the tutorial's per-slice value, or a sweep that records where it stopped |
| `k` = number of annotation layers | the annotation is the thing being predicted, not an input | the record's `n_domains.rule` must not be "the truth file" |

## 5. The budget

| Symptom | Why | Check |
| --- | --- | --- |
| A readout taken while the loss is still falling | every epoch produces a full, well-formed result | STASCAN at 50 epochs: 0.7193; at 200: 0.8596, and the tutorial trains the same 231 crops to train-accuracy 1.000 either way |
| A model judged on too few epochs | STADiffuser's AE at 30 epochs gives per-gene Pearson 0.005 — no reconstruction at all, and no error | print the loss at the epoch the readout is taken from, and compare it to the run's first epoch |
| A metric with no ceiling | 0.005 then 0.100 at 2,000 epochs still reads as "broken" until PCA(32) on the same matrix gives 0.132: the bar was above anything a 32-d latent can do, and the authors' own model scores 0.100 on it | before declaring a readout too low, compute the trivial ceiling of the same width (PCA to the latent size, or the best linear decoder of the latent) and quote the number against it |

## 6. The readout

| Symptom | Why | Check |
| --- | --- | --- |
| Two numbers for one latent | the clusterer is half the result: the same STAligner latent scores 0.3241 under k-means and 0.6080 under mclust EEE (four-section run of 2026-11-25 after the `_prepare` order fix; the pre-fix 0.5743 was on the subset-normalised matrix and is superseded) | quote the engine with the number; never compare across engines |
| Raw partition vs smoothed | STAX: 0.5143 raw, 0.5407 after `mclust_R`'s radius-50 majority vote | the tutorial's readout includes smoothing; say which one a number is |
| ARI against the wrong truth | `obs['cluster']` from a previous run is not the annotation | the truth is the tutorial's file, or an external label set that never entered the model |

## 7. Stability

| Symptom | Why | Check |
| --- | --- | --- |
| One run reported as the result | SEAREG's two runs of one recipe differ by ARI 0.57 while their Gram correlation is 0.98; STAX moves 0.02 run-to-run upstream and 0.055 across seeds in the port | report the envelope, not the single number; a difference smaller than the envelope is not a finding |
| A tie between two configurations decided by one seed | with a fixed seed both runs are deterministic | run the second seed before calling a difference real |

## 8. The environment

| Symptom | Why | Check |
| --- | --- | --- |
| A readout that silently is not the authors' | some readouts need a package the algorithm does not (SEAREG's Louvain module is not in any local env) | run the readout once on the author's shipped embedding and confirm it reproduces their labels before using it to judge a port |
| A tutorial weight used in the wrong phase | weights belong to a stage (e.g. a localisation weight fed into `lambdaAE` reads as a collapsed discriminator) | take each weight from the config of the step it belongs to |
| An environment difference reported as a method difference | the T6 wall-clock ratio is a 3090 vs a 5090 | record adapter and versions; compare like with like |
| `pybedtools` / bedtools missing or mismatched | the upstream STAMO reference fails at genomic graph construction | run `bedtools --version` and `python -c 'import pybedtools'` in the upstream environment |

## 9. Reference and prior

| Symptom | Why | Check |
| --- | --- | --- |
| A label used as both input and validation | circular, and the score looks excellent | the truth file must never enter the model; state where each label column came from |
| A "reproduction" without the tutorial's reference data | STAMapper runs without its 30,370-cell reference; a held-out split of *seen* labels is a transductive fit, not the tutorial's task | if the reference input is absent, report the run as a fit on this data, not as a reproduction |
| Repeated runs counted as biological replicates | seed replicates measure stability, not biology | separate the two in the summary you write |

## 10. The object after a re-run

| Symptom | Why | Check |
| --- | --- | --- |
| A result that carries a measurement this run did not make | a tool writes only the keys its inputs call for (SEAREG's motif activity, STAVAG's module table). Before `_state.publish`, a second run without motifs left the first run's table in `uns`, and it reached `results.h5ad` | `uns['statools']['runs'][<tool>]` says which run wrote each record; a tool-named key that this run's `summary` does not mention is stale |
| The first tool's record gone after a second one ran | three tools write `obs['domain']`, and the top-level `uns['statools']` describes the newest run | read `uns['statools']['runs']` for one record per tool rather than the top-level slot |
| A retry counted as an extra step | keys a run rewrites are overwritten, so a retried call is not a duplicate result -- but it is another call | `STATOOLS_EVENT_LOG` counts every call; `tools/ttfsc.py` lists `failed_runs` before `turns` |
