---
name: statools
description: Run the lab's spatial methods on a section -- spatial domains, the genes that mark those domains, cross-slice and cross-species correspondence, reference mapping -- through typed, torch-free entry points that need only numpy and wgpu. Use when the question is which domains a section has, which genes mark them, which region corresponds to which across slices or species, or where a reference label holds on a new slice, and the answer should be the lab's method rather than a scanpy or Seurat default.
---

# statools

The lab's spatial methods, ported off torch. Each one is a typed function,
registered where it is defined, and callable with an AnnData-like object or a
plain dict. What makes them usable is not the list of methods but the contract
around them: parameters are emitted from the signature, a refusal is a code
with a repair, and every result says which numbers came from the data and which
came from the model.

## First run

```bash
pip install statools            # numpy + wgpu, about 47 MB
python -m statools doctor       # is there a Vulkan adapter on this machine?
```

`doctor` exits 0 only when a device answered. Without one, the fix it prints is
the install step -- the tools run on the GPU path and have no CPU fallback.

## The four steps

1. **Pick the method** from the table below. Done when you have one row and its
   "not for" clause does not describe your question. If no row reads like your
   question, rank the cards by your own words instead of guessing a name:
   `statools.search("the domains and the genes that mark them")` in Python, or
   `python -m statools find <words>` from a shell; `statools.list_tools(category=...)`
   lists one family (domains, integration, mapping, reconstruction, dynamics).
2. **Read its contract**: `python -m statools schema <id>`. Done when every
   parameter you pass came from that output, not from memory or a tutorial
   written against an older API -- and, for a default the tool's page lists
   under *Choosing the defaults*, when you can say what made your value right
   for this slice.
3. **Check its preconditions against the data you hold**: the coordinates key,
   the count matrix, `n_obs`. Done when each one is true on this object, or you
   have said which one is not.
4. **Call it, then read what it says.** A `ToolError` carries `code`, `fix` and
   `retry_with`: act on those and change the call. Done when, for every number
   you plan to report, you can say whether it is measured, model-inferred or
   absent.

Repeating the same call after a refusal is not a repair; the code says what to
change.

```python
import statools
res = statools.stagate({"x": counts, "coords": coords})
res.labels, res.provenance["params"]      # the partition, and what produced it
```

`n_domains` is omitted on purpose: left alone, the engine fits mclust EEE over
G in 4..12 and BIC keeps the maximum, and the summary carries the curve, the
margin and whether the choice counts as settled. Pass an int only when you have
a reason you can write down -- an annotation's level count, a stated prior --
because the record then says the caller chose it, and the number nobody will
defend is the one a reviewer asks about.

## Chaining two tools

A second call takes the object the first returned; nothing else is needed.
The record links them by content: when the second tool reads something the
first wrote (a label column, an embedding), its manifest lists the first's
fingerprint under `upstream_runs`. A number that travelled through two tools
can therefore name both records.

```python
import statools
statools.stagate(adata, n_domains=7)
statools.stamarker(adata, n_domains=7, truth_key="domain")
adata.uns["statools"]["runs"]["stamarker"]["upstream_runs"]
```

Two tools that merely share an object are not chained: several write
`obs['domain']`, and the link is a digest of what was read, not the order of
calls.

## What the numbers mean

Three kinds of quantity travel out of these tools, and mixing them is the way a
correct run becomes a wrong claim:

- **measured** -- read from the input (counts, coordinates, the peaks that
  survived a filter);
- **model-inferred** -- produced by the fitted model (domains, embeddings,
  correspondence scores);
- **absent** -- a quantity the port does not compute, reported as such rather
  than as zero. SEAREG's motif activity is the standing example.

A result's `summary` names which is which for that tool, and its `provenance`
records the parameters, the device and the upstream commit the numbers came
from. Quote both when the numbers go into a figure.

How closely each port matches the paper it reproduces is on its card as a
parity class (`exact`, `close`, `within_spread`, `structural`, `partial`);
`python -m statools acceptance` prints the table with the evidence pointer for
every entry point.

## Which method for which question

| The question | Entry point | Why this one |
| --- | --- | --- |
| Which domains does this spatial-ATAC (or CUT&Tag) section have, from a spot x peak matrix? | `seareg` | the only entry point whose second axis is peaks rather than genes; it records which peaks survived the frequency window |
| Which region of this slice corresponds to that region of a slice from another species? | `stacame` | aligns sections across species and reports the correspondence it found, with its own confidence |
| How do I simulate a fresh slice of this tissue at observed or new coordinates or query a frozen E5 point or E0 section? | `stadiffuser` | fit E5 for point queries or E0 for dense sections and reuse the saved model. The legacy route fits and samples in one call. Generated expression is model-inferred |
| Which spatial domains does this section have -- and can I also get a denoised expression matrix from the same model? | `stagate` | returns a hard partition at the domain count you choose, plus the embedding it was derived from |
| Given spot coordinates, can I recover an expression profile at them -- or at coordinates that were never measured? | `stage` | returns decoder(coords) and the encoder round trip, with the held-out half and the latent error reported separately |
| Do two or more sections of the same tissue share the same anatomical regions? | `staligner` | puts every section into one latent and cuts one joint partition, so a domain label means the same region in each section, and reports the per-section counts |
| Where can I trust a label column from this reference slice on a new, unlabelled one? | `stalocator` | propagates a supplied label column to the target and reports where it was uncertain |
| Which cell type is each spot of this section, according to a labelled scRNA reference? | `stamapper` | transfers the reference's class vocabulary onto the spots and returns per-class probabilities; a type absent from the reference cannot be predicted |
| Which spatial domains does this section have -- and which genes mark each domain? | `stamarker` | returns the ensemble's consensus domains, every member's partition, and a per-domain marker list; the consensus is not assumed to beat the members it came from |
| Which spatial domains does this section have from two modalities (RNA plus CUT&Tag chromatin accessibility) measured on the same spots? | `stamo` | the only entry point that fits two modalities through one guidance graph and reports the joint latent, each modality's partition, and their agreement |
| What cell type is each spot of this H&E-stained section, given a prior labelling? | `stascan` | classifies every spot from morphology with a VGG16 trained on the prior spots and reports its held-out accuracy on that prior |
| Which genes vary along a spatial axis of this section -- and which of them move together as gene modules? | `stavag` | the only entry point that clusters genes rather than spots: it fits one boosted regressor per spatial or temporal axis, reports each axis's gain-ranked genes against a null, and cuts a correlation linkage into modules |
| In which direction do cells move across this section -- and which genes carry the flow? | `stavelo` | fits STAVelo's rate head on the spliced/unspliced layers and returns the gene-space velocity, its alpha/beta/gamma rates and the encoder bottleneck; the scvelo downstream (velocity graph, pseudotime, terminal states) is not ported |
| Which spatial domains does this section have -- and can I get the model's latent and imputed expression from the same VAE? | `stax` | the dual-head VAE keeps a posterior over the latent, reports both the raw and neighbour-smoothed partitions, and writes the decoder's imputation |

## User-level verbs

On an AnnData-like object the four verbs wrap the methods below. A verb resolves the Link, runs the method through the same implementation, and writes role-named results under `<role>_<method>`; `uns['statools']['runs'][method]` records the Link resolution and output keys. Multi-object align methods take a mapping of object name to AnnData-like (stacame/stamo by section or modality, stalocator with ref/section); each object that consumes a spatial Link registers its own with `st.link`.

| Verb | What it does | Registered methods / link types |
| --- | --- | --- |
| `align` | Align sections, species or modalities, or map a reference, with a resolved method. | `stacame`, `staligner`, `stalocator`, `stamapper`, `stamo`, `stascan` |
| `domain` | Identify spatial domains with a resolved method and Link, writing role-named results. | `seareg`, `stagate`, `stamarker`, `stax` |
| `dynamics` | Run a dynamics, reconstruction, generation or spatial-pattern method on a resolved Link. | `stadiffuser`, `stage`, `stavag`, `stavelo` |
| `link` | Register a Link descriptor on an AnnData-like object, or on a mapping. | `spatial`, `slice`, `species`, `modality`, `reference`, `image`, `learned` |

```python
import statools as st
st.link(adata, radius=150)
st.domain(adata, method="stagate")
```

## Before you report a number

Each of these produces a result that looks fine and is not. The full list, with
the check that catches each one, is `docs/guide/usage-errors.md` in the repository.

- **The spots.** Score on the set the comparison uses, not every row in the
  file: 25 layer-less spots in DLPFC 151676 moved a tutorial's 19,954-edge
  graph to 23,495.
- **The order.** Normalise before subsetting, or the library size is computed
  on the wrong denominator. The HVG flavour and count belong to the tutorial:
  `seurat` and `seurat_v3` select different gene sets, they are not spellings
  of one choice.
- **The graph.** Message passing needs `G + I`; a neighbour mean must not have
  the self-loops, where a zero distance becomes a weight of 1e9 and the target
  turns into cancellation noise.
- **The budget.** A readout taken while the loss is still falling is still a
  number: STASCAN reads 0.72 at 50 epochs and 0.86 at 200.
- **The readout.** The clusterer is half the result -- one STAligner latent
  scores 0.32 under k-means and 0.57 under mclust EEE. Quote the engine.
- **The spread.** Two runs of one recipe can differ by ARI 0.57 while their
  Gram correlation is 0.98. Report the envelope, and do not call a difference
  smaller than it a finding.

Registered here: `seareg`, `stacame`, `stadiffuser`, `stagate`, `stage`, `staligner`, `stalocator`, `stamapper`, `stamarker`, `stamo`, `stascan`, `stavag`, `stavelo`, `stax`

The other algorithm lines in this repository are engines, not entry points.
`python -m statools schema` is the complete list of what can be called today,
and a method that is missing from it cannot be run however well it is described.

## Each method's contract

- [seareg](references/seareg.md) -- the only entry point whose second axis is peaks rather than genes; it records which peaks survived the frequency window
- [stacame](references/stacame.md) -- aligns sections across species and reports the correspondence it found, with its own confidence
- [stadiffuser](references/stadiffuser.md) -- fit E5 for point queries or E0 for dense sections and reuse the saved model. The legacy route fits and samples in one call. Generated expression is model-inferred
- [stagate](references/stagate.md) -- returns a hard partition at the domain count you choose, plus the embedding it was derived from
- [stage](references/stage.md) -- returns decoder(coords) and the encoder round trip, with the held-out half and the latent error reported separately
- [staligner](references/staligner.md) -- puts every section into one latent and cuts one joint partition, so a domain label means the same region in each section, and reports the per-section counts
- [stalocator](references/stalocator.md) -- propagates a supplied label column to the target and reports where it was uncertain
- [stamapper](references/stamapper.md) -- transfers the reference's class vocabulary onto the spots and returns per-class probabilities; a type absent from the reference cannot be predicted
- [stamarker](references/stamarker.md) -- returns the ensemble's consensus domains, every member's partition, and a per-domain marker list; the consensus is not assumed to beat the members it came from
- [stamo](references/stamo.md) -- the only entry point that fits two modalities through one guidance graph and reports the joint latent, each modality's partition, and their agreement
- [stascan](references/stascan.md) -- classifies every spot from morphology with a VGG16 trained on the prior spots and reports its held-out accuracy on that prior
- [stavag](references/stavag.md) -- the only entry point that clusters genes rather than spots: it fits one boosted regressor per spatial or temporal axis, reports each axis's gain-ranked genes against a null, and cuts a correlation linkage into modules
- [stavelo](references/stavelo.md) -- fits STAVelo's rate head on the spliced/unspliced layers and returns the gene-space velocity, its alpha/beta/gamma rates and the encoder bottleneck; the scvelo downstream (velocity graph, pseudotime, terminal states) is not ported
- [stax](references/stax.md) -- the dual-head VAE keeps a posterior over the latent, reports both the raw and neighbour-smoothed partitions, and writes the decoder's imputation
