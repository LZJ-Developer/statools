---
name: statools
description: Run the lab's spatial methods on a section -- spatial domains, cross-slice and cross-species correspondence, reference mapping -- through typed, torch-free entry points that need only numpy and wgpu. Use when the question is which domains a section has, which region corresponds to which across slices or species, or where a reference label holds on a new slice, and the answer should be the lab's method rather than a scanpy or Seurat default.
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
   "not for" clause does not describe your question.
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
res = statools.stagate({"x": counts, "coords": coords}, n_domains=7)
res.labels, res.provenance["params"]      # the partition, and what produced it
```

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

## Which method for which question

| The question | Entry point | Why this one |
| --- | --- | --- |
| Which domains does this spatial-ATAC (or CUT&Tag) section have, from a spot x peak matrix? | `seareg` | the only entry point whose second axis is peaks rather than genes; it records which peaks survived the frequency window |
| Which region of this slice corresponds to that region of a slice from another species? | `stacame` | aligns sections across species and reports the correspondence it found, with its own confidence |
| Which spatial domains does this section have -- and can I also get a denoised expression matrix from the same model? | `stagate` | returns a hard partition at the domain count you choose, plus the embedding it was derived from |
| Where can I trust a label column from this reference slice on a new, unlabelled one? | `stalocator` | propagates a supplied label column to the target and reports where it was uncertain |

Registered here: `seareg`, `stacame`, `stagate`, `stalocator`

The other algorithm lines in this repository are engines, not entry points.
`python -m statools schema` is the complete list of what can be called today,
and a method that is missing from it cannot be run however well it is described.

## Each method's contract

- [seareg](references/seareg.md) -- the only entry point whose second axis is peaks rather than genes; it records which peaks survived the frequency window
- [stacame](references/stacame.md) -- aligns sections across species and reports the correspondence it found, with its own confidence
- [stagate](references/stagate.md) -- returns a hard partition at the domain count you choose, plus the embedding it was derived from
- [stalocator](references/stalocator.md) -- propagates a supplied label column to the target and reports where it was uncertain
