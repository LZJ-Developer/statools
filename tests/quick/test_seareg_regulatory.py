"""The host half of SEAREG's downstream regulatory readout; no device.

``seareg`` exports a propagated peak table and its per-domain contrast. What
upstream's regulatory tutorial does next -- keep a region's strongest peaks,
restrict them to the distal ones, and gate them against a second assay's
intervals -- is arithmetic over tables the model already produced, so it lives
in ``statools/seareg_regulatory.py`` and is checked here against hand-computed
numbers. The P2G / motif -> TF chain that consumes the gated peaks is not
ported: it needs external evidence tables, which this package does not carry.
"""
import numpy as np

from statools.seareg_regulatory import (
    interval_support,
    region_contrast,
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
