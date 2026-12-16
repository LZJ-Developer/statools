"""One card per entry point: what it answers, and what it will not tell you.

The registry emits everything a signature can say -- types, ranges, defaults,
and how a caller justifies leaving one. Three things a caller asks *before*
running cannot be derived from a signature, so they are written once here and
attached to the schema, the catalogue and the rendered skill:

* ``requires`` -- what the input must already carry, each row naming the error
  code that refuses an input without it (or ``None`` when nothing enforces it).
* ``fails_as`` -- what a wrong answer looks like. Every row in
  ``docs/guide/usage-errors.md`` is a real run that produced a plausible number; this
  is the subset that belongs to one tool.
* ``cost`` -- what the call spends, in the unit this machine can measure
  (wall-clock where a paired run exists, otherwise the scale it grows with).

"What is this the wrong tool for" is *not* a card field: every docstring
already carries a ``Not for`` section next to the code, and a second copy is
the exact drift this package exists to avoid. ``not_for_of`` reads that
section, so the schema, the catalogue and the rendered page quote the same
sentence the docstring does.

Why a separate module rather than decorator arguments: a card is prose about a
method, not a property of its parameters, and keeping all fourteen in one file
is what makes "the router row and the card are the same fact" checkable. A tool
registered without a card raises at import; a card without a tool fails the
skill render.
"""
from __future__ import annotations

from dataclasses import dataclass

from statools._capabilities import CAPABILITIES


@dataclass(frozen=True)
class Fidelity:
    """How closely this port reproduces its upstream, in one filterable class.

    The class is the coarse answer an agent can branch on; the note is the
    sentence it quotes. ``docs/acceptance.md`` holds the numbers behind both --
    this field is the claim, not a second measurement.
    """

    klass: str          # exact | close | within_spread | structural | partial
    note: str
    evidence: str = "docs/acceptance.md, L2 table"

    CLASSES = ("exact", "close", "within_spread", "structural", "partial")

    def __post_init__(self):
        if self.klass not in self.CLASSES:
            raise ValueError(
                f"fidelity class {self.klass!r} is not one of "
                f"{', '.join(self.CLASSES)}")


@dataclass(frozen=True)
class Card:
    """What a caller needs to choose an entry point, before calling it."""

    question: str
    why: str
    fails_as: tuple[str, ...]
    cost: str
    # How the port stands to the paper it reproduces, and where that is shown.
    fidelity: Fidelity
    # (what the input must carry, the refusal code that says so or None when
    # nothing enforces it). A caller can check these before spending a fit.
    requires: tuple[tuple[str, str | None], ...] = ()
    # The data capabilities this tool needs, in the vocabulary of
    # ``_capabilities.CAPABILITIES``. Declared per tool, not per ``requires``
    # row: a row is prose about one input, and seven tools need three
    # capabilities across two rows -- a row cannot carry them one-to-one.
    capabilities: tuple[str, ...] = ()
    # The smallest input this tool will run on, in instances (spots, cells).
    # ``answerable`` reports ``too_small`` from this; None means the tool has
    # no such precondition, not that the number is unknown.
    min_instances: int | None = None

    def __post_init__(self):
        if isinstance(self.fails_as, str) or not all(
                isinstance(line, str) for line in self.fails_as):
            raise TypeError(
                "fails_as must be a tuple of sentences; a single sentence needs "
                'a trailing comma: fails_as=("...",)')
        unknown = set(self.capabilities) - CAPABILITIES
        if unknown:
            raise ValueError(
                f"unknown capability {sorted(unknown)}; the vocabulary is "
                f"{sorted(CAPABILITIES)} (add the token to _capabilities first)")
        if self.min_instances is not None and self.min_instances < 1:
            raise ValueError(f"min_instances must be positive, got {self.min_instances}")

    def as_dict(self, not_for=()) -> dict:
        return {"question": self.question, "why": self.why,
                "not_for": list(not_for),
                "fails_as": list(self.fails_as), "cost": self.cost,
                "fidelity": {"class": self.fidelity.klass,
                             "note": self.fidelity.note,
                             "evidence": self.fidelity.evidence},
                "requires": [{"needs": text, "refused_as": code}
                             for text, code in self.requires],
                "capabilities": list(self.capabilities),
                "min_instances": self.min_instances}


SECTIONS = ("Use when", "Not for", "Writes", "Example")


def not_for_of(doc: str) -> list[str]:
    """The docstring's ``Not for`` bullets, one per entry point it names.

    A bullet may wrap: the continuation lines are indented and belong to the
    bullet above until a blank line or the next section starts.
    """
    bullets: list[str] = []
    inside = False
    for line in (doc or "").splitlines():
        stripped = line.strip()
        if stripped in SECTIONS:
            if inside:
                break
            inside = stripped == "Not for"
            continue
        if not inside:
            continue
        if stripped.startswith("- "):
            bullets.append(stripped[2:].strip())
        elif stripped and bullets:
            bullets[-1] = f"{bullets[-1]} {stripped}"
        elif not stripped and bullets:
            break
    return bullets


CARDS: dict[str, Card] = {
    "stagate": Card(
        question=("Which spatial domains does this section have -- and can I "
                  "also get a denoised expression matrix from the same model?"),
        why=("returns a hard partition at the domain count you choose, plus "
             "the embedding it was derived from"),
        fails_as=(("a domain count inherited from another slice; slices differ "
                  "(stax uses 5 for 151669-151672 and 7 elsewhere)"),
                  ("a partition that looks plausible under any graph -- a wrong "
                  "radius changes the domains while every geometry test passes")),
        cost=("GPU; 4.7 ms/epoch at 3,639 spots x 3,000 genes (RTX 5090, "
                  "2026-12-03); one section per call"),
        fidelity=Fidelity(
            "close",
            "ARI 0.5814 vs upstream 0.5147 on DLPFC 151673; that row "
            "measures no seed spread",
            "docs/acceptance.md, STAGATE row"),
        requires=(
            ("raw counts in X, with no negative or missing values", "invalid_data_type"),
            ("spot coordinates in obsm['spatial'], or a dict with 'coords'", "missing_spatial"),
        ),
        capabilities=("counts", "coords"),
        min_instances=100,
    ),
    "seareg": Card(
        question=("Which domains does this spatial-ATAC (or CUT&Tag) section "
                  "have, from a spot x peak matrix?"),
        why=("the only entry point whose second axis is peaks rather than genes; "
             "it records which peaks survived the frequency window"),
        fails_as=(("peaks dropped by the frequency window without anyone "
                  "noticing -- the record's peak counts are where this shows"),
                  ("a domain ARI quoted as a point: any two runs of the same "
                  "data span 0.55-0.60, so the envelope is the result")),
        cost=("GPU; 3.9-4.1x faster per step than the torch transcription on "
              "the same card (T1-T5)"),
        fidelity=Fidelity(
            "partial",
            "T6 bpr 0.15536 vs recorded 0.15345; domain ARI spans 0.55-0.60 "
            "between runs; the motif->TF half is not ported",
            "docs/acceptance.md, SEAREG row"),
        requires=(
            ("a spot x peak matrix: binned fragments are not peaks", "invalid_data_type"),
            ("coordinates for the spatial graph", "missing_spatial"),
        ),
        capabilities=("counts", "coords", "peaks"),
        min_instances=100,
    ),
    "stacame": Card(
        question=("Which region of this slice corresponds to that region of a "
                  "slice from another species?"),
        why=("aligns sections across species and reports the correspondence it "
             "found, with its own confidence"),
        fails_as=(("an ARI that reflects the homolog map rather than the "
                   "alignment; the record separates requested from used pairs"),),
        cost=("GPU; 108 ms/epoch at 21,986 spots x 200/500 PCA; the MERFISH "
                  "tutorial (1,500 epochs) about 60 s per seed (RTX 5090)"),
        fidelity=Fidelity(
            "within_spread",
            "mouse 0.697-0.810 / human 0.446-0.546 over seeds 666/0/1 "
            "against the tutorial's 0.644 / 0.423; graph structure exact",
            "docs/acceptance.md, STACAME row"),
        requires=(
            ("two sections plus a homolog map", "incompatible_experiment"),
            ("enough homologs to build the joint block", "too_few_shared_genes"),
        ),
        capabilities=("counts", "coords", "homologs"),
    ),
    "stalocator": Card(
        question=("Where can I trust a label column from this reference slice "
                  "on a new, unlabelled one?"),
        why=("propagates a supplied label column to the target and reports "
             "where it was uncertain"),
        fails_as=(("mapped coordinates landing off tissue; the mapped mask and "
                  "the distance table are where this shows"),
                  ("a distance quoted without the landmark or group it was "
                  "measured to")),
        cost=("GPU; 5,000 integration + 5,000 localization steps take 44.5 s + "
                  "20.6 s (human MTG -> DLPFC, RTX 5090)"),
        fidelity=Fidelity(
            "structural",
            "the tutorial prints a distance table, not a number; both halves "
            "run and the mapped mask is reported",
            "docs/acceptance.md, STALocator row"),
        requires=(
            ("at least 100 spots in the section", "too_few_spots"),
            ("a reference and a section on one coordinate frame", "coordinate_frame_mismatch"),
        ),
        capabilities=("counts", "coords"),
        min_instances=100,
    ),
    "stamapper": Card(
        question=("Which cell type is each spot of this section, according to "
                  "a labelled scRNA reference?"),
        why=("transfers the reference's class vocabulary onto the spots and "
             "returns per-class probabilities; a type absent from the "
             "reference cannot be predicted"),
        fails_as=(("a cell type absent from the reference still receives one of "
                  "its classes"),
                  ("macro F1 read as a stable number: four seeds span "
                  "0.5757-0.6518 while accuracy spans 0.8742-0.8765")),
        cost=("GPU; 2,000 minibatch steps about 141 s at 18,586 spots, 500 "
              "whole-graph steps about 32 s (RTX 5090)"),
        fidelity=Fidelity(
            "close",
            "accuracy 0.8742-0.8765 over four seeds against the paper's "
            "0.869; macro F1 spans 0.5757-0.6518",
            "docs/acceptance.md, STAMapper row"),
        requires=(
            ("a reference with a class column", "missing_labels_key"),
            ("a reference and a section that share genes", "too_few_shared_genes"),
        ),
        capabilities=("counts", "coords", "labels"),
        min_instances=100,
    ),
    "stax": Card(
        question=("Which spatial domains does this section have -- and can I get "
                  "the model's latent and imputed expression from the same VAE?"),
        why=("the dual-head VAE keeps a posterior over the latent, reports both "
             "the raw and neighbour-smoothed partitions, and writes the "
             "decoder's imputation"),
        fails_as=(("raw ARI quoted as the tutorial's: smoothing adds about 0.027 "
                   "(0.5143 -> 0.5407)"),),
        cost=("GPU; 18.9 ms/epoch at 3,639 spots x 5,000 genes (RTX 5090); the "
                  "tutorial runs 300 epochs per slice"),
        fidelity=Fidelity(
            "within_spread",
            "0.5143 raw / 0.5407 smoothed vs upstream 0.5305 / 0.5579 over "
            "twelve slices; per-slice deltas cross in both directions",
            "docs/acceptance.md, STAX row"),
        requires=(
            ("raw counts and coordinates for every section in the series", "missing_spatial"),
            ("sections that share a gene vocabulary", "invalid_experiment"),
        ),
        capabilities=("counts", "coords"),
        min_instances=100,
    ),
    "stamarker": Card(
        question=("Which spatial domains does this section have -- and which "
                  "genes mark each domain?"),
        why=("returns the ensemble's consensus domains, every member's "
             "partition, and a per-domain marker list; the consensus is not "
             "assumed to beat the members it came from"),
        fails_as=(("member classifiers collapsing onto one domain while the "
                  "consensus still looks reasonable; the class-axis loss is "
                  "the measured fix"),
                  ("a consensus presented as an improvement on its members -- it "
                  "is not assumed to be")),
        cost=("GPU; five members x 400 epochs take 95.5 s at tutorial scale "
                  "(RTX 5090)"),
        fidelity=Fidelity(
            "within_spread",
            "member ARI 0.4920-0.5237 against the tutorial's 0.5282; the "
            "consensus 0.5229 sits inside the member spread",
            "docs/acceptance.md, STAMarker row"),
        requires=(
            ("raw counts and coordinates", "missing_spatial"),
            ("n_domains passed explicitly: the members and the consensus cut at one k", None),
        ),
        capabilities=("counts", "coords"),
        min_instances=100,
    ),
    "staligner": Card(
        question=("Do two or more sections of the same tissue share the same "
                  "anatomical regions?"),
        why=("puts every section into one latent and cuts one joint partition, "
             "so a domain label means the same region in each section, and "
             "reports the per-section counts"),
        fails_as=(("one latent quoted with two clusterers: 0.3241 under k-means, "
                   "0.6080 under mclust EEE"),),
        cost=("GPU; 14,364 spots x 1,000 epochs take 90.0 s (RTX 5090)"),
        fidelity=Fidelity(
            "close",
            "ARI 0.6080 vs the tutorial's 0.6260 under the same mclust EEE",
            "docs/acceptance.md, STAligner row"),
        requires=(
            ("two or more sections of the same tissue", "invalid_experiment"),
            ("a gene vocabulary the sections share", "too_few_shared_genes"),
        ),
        capabilities=("counts", "coords", "labels"),
        min_instances=100,
    ),
    "stage": Card(
        question=("Given spot coordinates, can I recover an expression profile "
                  "at them -- or at coordinates that were never measured?"),
        why=("returns decoder(coords) and the encoder round trip, with the "
             "held-out half and the latent error reported separately"),
        fails_as=(("a per-gene correlation with no ceiling: PCA(32) on the same "
                   "matrix gives 0.132"),),
        cost=("GPU; 6.05 ms/step at 512 spots x 3,000 genes (RTX 5090); the "
                  "tutorial's 40,000 steps are about 242 s"),
        fidelity=Fidelity(
            "within_spread",
            "0.042-0.164 over ten seeds against upstream's 0.111-0.174 at "
            "the same 200-epoch budget; same weights agree at 1.0",
            "docs/acceptance.md, STAGE row"),
        requires=(
            ("counts at the coordinates it trains on", "invalid_data_type"),
            ("coordinates under obsm, or a dict with 'coords'", "missing_spatial"),
        ),
        capabilities=("counts", "coords"),
        min_instances=100,
    ),
    "stadiffuser": Card(
        question=("How do I simulate a fresh slice of this tissue at observed or new "
                  "coordinates or query a frozen E5 point or E0 section?"),
        why=("fit E5 for point queries or E0 for dense sections and reuse the saved "
             "model. The legacy route fits and samples in one call. Generated "
             "expression is model-inferred"),
        fails_as=(("an autoencoder read out at 30 epochs (per-gene Pearson "
                   "0.005) is still falling; the loss at the readout epoch says "
                   "so"),),
        cost=("GPU. Historical U-Net tutorial run took 218.7 s at 3,431 spots "
              "(RTX 5090). E0/E5 train each section and a shared MLP. Frozen "
              "queries skip training. See docs/stadiffuser/e5.md for validation."),
        fidelity=Fidelity(
            "close",
            "reconstruction 0.111 vs the authors' rerun 0.100; the radius "
            "graph is edge-identical",
            "docs/acceptance.md, STADiffuser row"),
        requires=(
            ("raw counts for fitting or sealed weights for a query", "invalid_data_type"),
            ("coordinates in a shared frame", "missing_spatial"),
            ("compatible sampler and conditioning", "invalid_experiment"),
            ("valid scales and positional codes", "coordinate_frame_mismatch"),
            ("supported radius graph except for frozen E5", "empty_graph"),
        ),
        capabilities=("counts", "coords"),
        min_instances=100,
    ),
    "stascan": Card(
        question=("What cell type is each spot of this H&E-stained section, "
                  "given a prior labelling?"),
        why=("classifies every spot from morphology with a VGG16 trained on the "
             "prior spots and reports its held-out accuracy on that prior"),
        fails_as=("a readout taken at 50 epochs: 0.7193 against 0.8596 at 200",
                  "accuracy on the spots the patch model trained on"),
        cost=("GPU; 249 ms/step at 224^2 x 32 (RTX 5090, shared card); the "
                  "tutorial's 200 epochs take 273 s. Convolution-bound"),
        fidelity=Fidelity(
            "close",
            "validation 49/57 = 0.8596 against the tutorial's 50/57 = 0.8772",
            "docs/acceptance.md, STASCAN row"),
        requires=(
            ("an image directory and a prior labelling", "missing_prior"),
            ("coordinates for the spots the image covers", "missing_spatial"),
        ),
        capabilities=("coords", "labels", "image"),
        min_instances=100,
    ),
    "stavag": Card(
        question=("Which genes vary along a spatial axis of this section -- and "
                  "which of them move together as gene modules?"),
        why=("the only entry point that clusters genes rather than spots: it "
             "fits one boosted regressor per spatial or temporal axis, reports "
             "each axis's gain-ranked genes against a null, and cuts a "
             "correlation linkage into modules"),
        fails_as=(("modules that shift when the DVG union shifts; quote the rule "
                   "that selected the genes"),),
        cost=("CPU (LightGBM); tutorial Case I, 666 spots x 17,138 genes, "
                  "17.6 s"),
        fidelity=Fidelity(
            "structural",
            "the tutorial prints a dendrogram and a module count, not a "
            "number; the statistic is compared in-process at a pinned seed",
            "docs/acceptance.md, STAVAG row"),
        requires=(
            ("raw counts", "invalid_data_type"),
            ("coordinates for a spatial axis", "missing_spatial"),
        ),
        capabilities=("counts", "coords"),
        min_instances=100,
    ),
    "stavelo": Card(
        question=("In which direction do cells move across this section -- and "
                  "which genes carry the flow?"),
        why=("fits STAVelo's rate head on the spliced/unspliced layers and "
             "returns the gene-space velocity, its alpha/beta/gamma rates and "
             "the encoder bottleneck; the scvelo downstream (velocity graph, "
             "pseudotime, terminal states) is not ported"),
        fails_as=(("a graph built with self-loops -- W approaches I and the "
                  "velocity becomes cancellation noise"),
                  ("spot filtering that changes the edge count: 19,954 edges, "
                  "or 23,495 with the unannotated spots kept")),
        cost=("GPU; the 1,000-epoch tutorial epoch loop takes 9.4 s"),
        fidelity=Fidelity(
            "structural",
            "3,430 spots / 19,954 edges / 1,000 genes match the tutorial "
            "exactly; the tutorial prints no accuracy",
            "docs/acceptance.md, STAVelo row"),
        requires=(
            ("spliced and unspliced layers", "missing_velocity_layers"),
            ("raw counts", "invalid_data_type"),
        ),
        capabilities=("coords", "velocity_layers"),
        min_instances=100,
    ),
    "stamo": Card(
        question=("Which spatial domains does this section have from two "
                  "modalities (RNA plus CUT&Tag chromatin accessibility) "
                  "measured on the same spots?"),
        why=("the only entry point that fits two modalities through one "
             "guidance graph and reports the joint latent, each modality's "
             "partition, and their agreement"),
        fails_as=(("a lambda weight borrowed from another phase reads as a "
                  "collapsed discriminator"),
                  "a joint latent quoted without each modality's own partition"),
        cost=("GPU; 206 ms/step, 15.1 s/epoch at 9,370 spots; the 225-epoch "
              "run took 3,871.9 s including the clustering tail"),
        fidelity=Fidelity(
            "partial",
            "one fit stage vs upstream's pretrain -> FGW -> fine-tune; the "
            "0.7057 vs 0.5029 ARI gap is not like-for-like",
            "docs/acceptance.md, STAMO row"),
        requires=(
            ("two modalities measured on the same spots", "invalid_data_type"),
            ("a guidance graph, or coordinates to build one", "missing_spatial"),
        ),
        capabilities=("counts", "coords", "paired_modalities"),
        min_instances=100,
    ),
}


def card_for(tool_id: str) -> Card:
    """The card for ``tool_id``, or a failure that names the fix."""
    if tool_id not in CARDS:
        raise KeyError(
            f"no card for {tool_id!r}: add one to statools._cards.CARDS, or "
            f"the entry point cannot say what it is not for")
    return CARDS[tool_id]
