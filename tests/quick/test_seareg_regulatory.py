"""The host half of SEAREG's downstream regulatory readout; no device.

``seareg`` exports a propagated peak table and its per-domain contrast. What
upstream's regulatory tutorial does next -- keep a region's strongest peaks,
restrict them to the distal ones, gate them against a second assay's
intervals, and join peaks to genes by proximity plus co-variation -- is
arithmetic over tables the model already produced, so it lives in
``statools/seareg_regulatory.py`` and is checked here against hand-computed
numbers. The motif -> TF / PWM chain that consumes the gated peaks is not
ported: it needs external evidence tables, which this package does not carry.
"""
import numpy as np

from statools.seareg_regulatory import (
    domain_profiles,
    genes_from_gtf,
    interval_map,
    interval_support,
    match_domains,
    peak_contrast,
    peak_gene_association,
    rank_agreement,
    region_contrast,
    register_sections,
    take_distal,
)


def _refused(fn, words):
    """The call must raise ``ValueError`` whose message contains ``words``."""
    try:
        fn()
    except ValueError as exc:
        assert words in str(exc), str(exc)
        return
    raise AssertionError("expected a ValueError, the call returned")


def test_region_contrast_projects_onto_in_and_out_centroids():
    # Two spots inside domain 0 along +x, one outside along +y.
    spots = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    # Feature 0 points at +x, feature 1 at -y, feature 2 at +y.
    feats = np.array([[1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])
    labels = np.array([0, 0, 1])
    got = region_contrast(feats, spots, labels)

    assert got["region"] == ["0", "1"]
    # domain 0: in-centroid (1,0), out-centroid (0,1)
    assert np.allclose(got["mean_in"][0], [1.0, 0.0, 0.0])
    assert np.allclose(got["mean_out"][0], [0.0, -1.0, 1.0])
    assert np.allclose(got["delta"][0], [1.0, 1.0, -1.0])
    # domain 1 is the complement, so its delta is the negation here
    assert np.allclose(got["delta"][1], [-1.0, -1.0, 1.0])
    # rows are L2-normalised before projection: scaling a feature must not
    # change its contrast
    scaled = region_contrast(feats * np.array([[1.0], [7.0], [1.0]]),
                             spots, labels)
    assert np.allclose(scaled["delta"], got["delta"])


def test_region_contrast_names_come_from_the_regions_map():
    spots = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    feats = np.ones((2, 2))
    labels = np.array([0, 0, 1, 1])
    got = region_contrast(feats, spots, labels,
                          regions={"top": (0,), "bottom": (1,)})
    assert got["region"] == ["top", "bottom"]
    assert got["delta"].shape == (2, 2)


def test_region_contrast_refuses_a_one_sided_region():
    spots = np.eye(2)
    feats = np.ones((2, 2))
    _refused(lambda: region_contrast(feats, spots, np.array([0, 0]),
                                     regions={"all": (0,)}),
             "needs both sides")


def test_take_distal_keeps_the_top_tenth_of_positive_features():
    # 25 usable positives and two decoys: one negative, one beyond the mask.
    delta = np.zeros((1, 27))
    delta[0, :25] = np.arange(25) + 1.0
    delta[0, 25] = -5.0
    delta[0, 26] = 100.0
    usable = np.ones(27, bool)
    usable[26] = False
    got = take_distal({"region": ["r"], "delta": delta}, usable=usable,
                      fraction=0.10)
    # ceil(25 * 0.10) = 3, best first among the usable positives
    assert got["region"] == ["r"]
    assert got["feature"]["r"].tolist() == [24, 23, 22]
    assert got["rank"]["r"].tolist() == [1, 2, 3]
    # the decoy that outranks everything is excluded by the mask
    assert 26 not in got["feature"]["r"]


def test_take_distal_without_a_mask_ranks_every_positive():
    delta = np.array([[0.5, -0.1, 2.0, 1.0]])
    got = take_distal({"region": ["r"], "delta": delta}, fraction=1.0)
    assert got["feature"]["r"].tolist() == [2, 3, 0]


def test_interval_support_needs_50bp_and_10_percent():
    candidate = [("chr1", 100, 300)]  # 200 bp -> need max(50, 20) = 50 bp
    assert interval_support(candidate, [("chr1", 250, 400)])["supported"][0]
    # 49 bp of overlap is short of the floor
    assert not interval_support(
        candidate, [("chr1", 251, 400)])["supported"][0]
    # the same overlap on another chromosome supports nothing
    assert not interval_support(
        candidate, [("chr2", 100, 300)])["supported"][0]


def test_interval_support_fraction_scales_with_a_long_candidate():
    # 10 kb candidate: the 10 % rule (1000 bp) outranks the 50 bp floor
    candidate = [("chr1", 0, 10000)]
    assert not interval_support(
        candidate, [("chr1", 0, 999)])["supported"][0]
    assert interval_support(candidate, [("chr1", 0, 1000)])["supported"][0]


def test_interval_support_reports_counts():
    cand = [("chr1", 10, 110), ("chr2", 10, 110)]
    got = interval_support(cand, [("chr1", 0, 60), ("chr1", 100, 200),
                                  ("chr3", 0, 50)])
    assert got["n_candidate"] == 2 and got["n_subject"] == 3
    assert got["n_supported"] == 1 and got["fraction"] == 0.5


# ------------------------------------------- measured-count region readouts
def test_peak_contrast_uses_each_spots_own_library():
    # Two spots, equal depth, one peak each: the target's peak is fully on,
    # the reference's is not, so the delta is log1p(1e4) and its negative.
    x = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]])
    got = peak_contrast(x, [0], [1], names=["p0", "p1", "p2"], n_top=3)
    assert got["cohorts"] == {"a": 1, "b": 1}
    assert np.allclose(got["delta"], [np.log1p(1e4), -np.log1p(1e4), 0.0])
    assert got["table"][0]["peak"] == "p0"
    assert got["table"][0]["dlog"] == round(float(np.log1p(1e4)), 3)
    # Library sizes differ per spot: a spot normalises by its own total.
    y = np.array([[20.0, 0.0], [0.0, 5.0]])
    assert np.allclose(peak_contrast(y, [0], [1])["delta"],
                       [np.log1p(1e4), -np.log1p(1e4)])
    # Reference=None compares against every other spot.
    rest = peak_contrast(x, [0], None)
    assert rest["cohorts"] == {"a": 1, "b": 1}
    _refused(lambda: peak_contrast(x, [0], [0]), "share")


def test_peak_contrast_accepts_a_tocoo_object():
    class Coo:
        def __init__(self):
            self.row = np.array([0, 1])
            self.col = np.array([0, 1])
            self.data = np.array([10.0, 10.0])
            self.shape = (2, 2)

        def tocoo(self):
            class C:
                pass
            c = C()
            c.row, c.col, c.data, c.shape = (self.row, self.col,
                                             self.data, self.shape)
            return c

    got = peak_contrast(Coo(), [0], [1])
    assert np.allclose(got["delta"], [np.log1p(1e4), -np.log1p(1e4)])


def test_interval_map_takes_the_largest_overlap_above_the_threshold():
    src = ["chr1-100-200", "chr1-150-260", "chr2-0-50"]
    dst = ["chr1-105-190", "chr2-0-50", "chr1-1000-1100", "not-a-peak"]
    ia, ib = interval_map(src, dst)
    # first target: best overlap is src[0] (85 of 85); chr2 exact
    assert ia.tolist() == [0, 2] and ib.tolist() == [0, 1]
    # a 40bp overlap of a 95bp narrower interval is below 50 %
    assert interval_map(["chr1-100-200"], ["chr1-160-260"])[0].size == 0


def test_domain_profiles_are_per_domain_means_of_cpm():
    x = np.array([[10.0, 0.0], [0.0, 10.0]])
    p = domain_profiles(x, np.array([0, 1]))
    assert p.shape == (2, 2)
    # default is the figure's arithmetic: scaled counts, no log
    assert np.allclose(p[0], [1e4, 0.0])
    assert np.allclose(p[1], [0.0, 1e4])
    # log_cpm=True is the scale peak_contrast uses
    q = domain_profiles(x, np.array([0, 1]), log_cpm=True)
    assert np.allclose(q[0], [np.log1p(1e4), 0.0])
    _refused(lambda: domain_profiles(x, np.array([0])), "labels for")


def test_match_domains_recovers_a_permuted_correspondence():
    n = 40
    lab_a = np.repeat([0, 1], 20)
    lab_b = np.repeat([1, 0], 20)
    xa = np.zeros((n, 4))
    xb = np.zeros((n, 4))
    xa[lab_a == 0, 0] = 10.0
    xa[lab_a == 1, 1] = 10.0
    xb[lab_b == 0, 0] = 10.0
    xb[lab_b == 1, 1] = 10.0
    names = ["chr1-0-10", "chr1-20-30", "chr1-40-50", "chr1-60-70"]
    got = match_domains(xa, lab_a, xb, lab_b, names, names, n_perm=5,
                        min_intervals=3)
    assert got["shared_intervals"] == 4
    assert got["best"] == {0: 0, 1: 1}
    assert np.allclose(got["observed"], [1.0, 1.0])


def test_rank_agreement_is_spearman():
    assert rank_agreement([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) == -1.0
    assert rank_agreement([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]) == 1.0
    assert rank_agreement([1.0, 2.0], [1.0, 2.0]) is None
    _refused(lambda: rank_agreement([1.0], [1.0, 2.0]), "values")


def test_register_sections_recovers_a_known_similarity_transform():
    rng = np.random.default_rng(0)
    fixed = rng.normal(size=(300, 2)) * 20.0
    theta = np.radians(20.0)
    rot = np.array([[np.cos(theta), -np.sin(theta)],
                    [np.sin(theta), np.cos(theta)]])
    moving = 2.0 * (fixed @ rot.T) + np.array([3.0, -1.0])
    labels = (fixed[:, 0] > 0).astype(np.int64) * 2 + (fixed[:, 1] > 0)
    got = register_sections(moving, fixed, labels, n_perm=3)
    # the fit maps moving onto fixed, so its scale is the inverse of 2
    assert abs(got["numbers"]["scale"] - 0.5) < 1e-6
    assert abs(abs(got["numbers"]["rotation_deg"]) - 20.0) < 1e-3
    assert got["numbers"]["residual_in_pitches"] < 1e-6
    assert got["landed"]


def test_register_sections_refuses_a_length_mismatch():
    _refused(lambda: register_sections(np.zeros((3, 2)), np.zeros((4, 2)),
                                       np.zeros(3, np.int64)),
             "labels for")


def test_peak_gene_association_scores_the_peak_that_tracks_the_gene():
    rng = np.random.RandomState(0)
    n = 300
    # Gene 0's expression and peak 0's accessibility share a draw; peak 1 is
    # noise in the same window. The other two genes are there for the null.
    shared = rng.negative_binomial(3, 0.2, n).astype(np.float64)
    rna = rng.negative_binomial(3, 0.2, (n, 3)).astype(np.float64)
    rna[:, 0] = shared
    ct = rng.negative_binomial(3, 0.2, (n, 5)).astype(np.float64)
    ct[:, 0] = shared + rng.poisson(1, n)
    genes = {"g0": ("chr1", 1000, 2000, "+"),
             "g1": ("chr1", 5000, 6000, "+"),
             "g2": ("chr2", 1000, 2000, "+")}
    ct_names = ["chr1-1500-1600", "chr1-1700-1800", "chr1-5200-5300",
                "chr2-1500-1600", "chr2-1700-1800"]
    out = peak_gene_association(
        rna, ct, ["g0", "g1", "g2"], ct_names, genes, window=1000,
        per_gene=4, min_spots=10, n_null=2, seed=0)
    assert out["numbers"]["pairs_tested"] == 5
    assert out["per_gene_best"]["g0"]["peak"] == "chr1-1500-1600"
    assert out["top"][0]["gene"] == "g0"
    assert out["pairs"][0]["rho"] > 0.5
    assert out["numbers"]["genes_tested"] == 3


def test_peak_gene_association_keeps_the_peak_nearest_the_tss():
    rna = np.ones((10, 2))
    ct = np.ones((10, 2))
    genes = {"minus": ("chr1", 1000, 2000, "-"),
             "plus": ("chr1", 1000, 2000, "+")}
    # Both peaks sit in the body's +-1,000 bp window; the minus-strand TSS is
    # 2,000 (nearest peak 2,600) and the plus-strand one is 1,000 (1,100).
    out = peak_gene_association(
        rna, ct, ["minus", "plus"], ["chr1-2600-2700", "chr1-1100-1200"],
        genes, window=1000, per_gene=1, min_spots=1, n_null=0, seed=0)
    assert out["per_gene_best"]["minus"]["peak"] == "chr1-2600-2700"
    assert out["per_gene_best"]["plus"]["peak"] == "chr1-1100-1200"


def test_genes_from_gtf_keeps_the_two_classes_and_the_longest_span():
    body = (
        'chr1\tsrc\tgene\t100\t200\t.\t+\t.\tgene_id "a"; gene_name "A"; '
        'gene_type "protein_coding";\n'
        'chr1\tsrc\tgene\t100\t400\t.\t+\t.\tgene_id "b"; gene_name "A"; '
        'gene_type "protein_coding";\n'
        'chr1\tsrc\tgene\t500\t600\t.\t+\t.\tgene_id "c"; gene_name "C"; '
        'gene_type "miRNA";\n'
        'chr1\tsrc\texon\t100\t200\t.\t+\t.\tgene_id "a"; gene_name "A";\n')
    import gzip
    import tempfile
    from pathlib import Path
    path = Path(tempfile.mkdtemp()) / "genes.gtf.gz"
    with gzip.open(path, "wt") as handle:
        handle.write(body)
    genes = genes_from_gtf(path)
    assert set(genes) == {"A"}
    assert genes["A"] == ("chr1", 100, 400, "+")
