"""The domain count is chosen by a pre-declared rule, or the record says it is not.

``n_domains`` used to default to 7 -- the tutorial's count for DLPFC, which is
also that slice's annotation layer count. Every other tool inherited it, so the
product's default was a number copied from one dataset's ground truth, and a
record that said ``"tool default (unchanged)"`` made it look like no choice had
been made at all.

What replaces it is a constant, not a cleverer statistic: the engine (mclust
EEE, already the readout) is fitted over ``SWEEP`` and BIC keeps the maximum.
The range and the criterion are fixed before any data is seen, so "which count"
cannot become whichever value scores best downstream, and the whole curve
travels with the choice.

This check asserts the contract, not a benchmark:

* seven well-separated groups are recovered at G=7, and the summary says the
  choice is settled;
* the same input at two runs gives the same count (EM is deterministic from the
  VVV start here, and an L2 number that moved between runs would not be one);
* structureless data is **not** reported as a settled count -- the run below
  lands on the bottom edge of the range, which is the flag's whole purpose. The
  specific G there is not asserted: BIC on noise is not meaningful, only the
  refusal to present it as an answer is;
* an explicit count still fits exactly that count and carries no curve;
* a named callable with no count is refused: a callable has no model selection
  to offer, and inventing a count for it would put an unowned number in the
  record.

    python -m tests.check_clustering_sweep   # or: check_all --only clustering_sweep
"""
import numpy as np

from statools import _clustering as C
from statools.errors import ToolError

N_CLAIMS = 0


def claim(text):
    global N_CLAIMS
    N_CLAIMS += 1
    print(f"  ok  {text}")


def _blobs(seed=7, n=900, d=20, k=7):
    rng = np.random.RandomState(seed)
    centres = rng.randn(k, d) * 4.0
    truth = np.sort(rng.randint(0, k, n))
    return (centres[truth] + rng.randn(n, d)).astype(np.float64), truth


def main():
    try:
        import mclust_py  # noqa: F401
    except ImportError:
        print("SKIP clustering_sweep: mclust_py is not installed "
              "(pip install statools[cluster])")
        return 77

    # 1. structure is found, and the count is presented as settled
    z, truth = _blobs()
    labels, summary = C.mclust_labels(z, None)
    assert summary["implementation"] == "mclust_py"
    assert summary["n_domains"] == 7, summary["n_domains"]
    # Purity is what matters here, not the label ids: each recovered domain
    # must be one of the seven planted ones, with nothing mixed in.
    for lab in np.unique(labels):
        assert np.unique(truth[labels == lab]).size == 1, (
            f"domain {lab} mixes {np.unique(truth[labels == lab])}")
    assert summary["resolved"] is True, summary
    assert summary["n_domains_requested"] is None, summary
    assert summary["bic_margin"] > C.MIN_BIC_MARGIN, summary["bic_margin"]
    claim("seven separated groups -> G=7, settled, margin "
          f"{summary['bic_margin']:.0f} > {C.MIN_BIC_MARGIN:g}")

    # 2. the curve is the whole pre-declared range, keyed by G
    assert sorted(int(g) for g in summary["bic"]) == list(
        range(C.SWEEP[0], C.SWEEP[1] + 1)), sorted(summary["bic"])
    best = max(summary["bic"].values())
    assert summary["bic"][str(summary["n_domains"])] == best
    claim(f"curve covers G={C.SWEEP[0]}..{C.SWEEP[1]} and the chosen G is its "
          "maximum")

    # 3. labels are 0-based, one per spot, and as many as were chosen
    assert labels.shape == (z.shape[0],), labels.shape
    assert labels.min() == 0 and labels.max() == summary["n_domains"] - 1
    claim("labels are 0-based ids in [0, G)")

    # 4. same input, same count: an L2 number that moved between runs is not one
    again = C.mclust_labels(z, None)[1]
    assert again["n_domains"] == summary["n_domains"], (
        summary["n_domains"], again["n_domains"])
    assert again["bic"] == summary["bic"], "BIC curve changed between runs"
    claim("the same embedding twice -> the same count and the same curve")

    # 5. no structure -> no settled count
    noise = np.random.RandomState(7).randn(600, 10).astype(np.float64)
    _, flat = C.mclust_labels(noise, None)
    assert flat["resolved"] is False, flat
    assert flat.get("why_unresolved"), "unresolved without a reason"
    claim(f"structureless input -> resolved: false ({flat['why_unresolved']})")

    # 6. an explicit count fits exactly it and carries no curve to argue with
    _, fixed = C.mclust_labels(z, 3)
    assert fixed["n_domains"] == 3 and fixed["n_domains_requested"] == 3
    assert "bic" not in fixed and "resolved" not in fixed, sorted(fixed)
    claim("n_domains=3 -> exactly three, no curve, nothing to resolve")

    # 7. a named callable cannot have its count chosen for it
    try:
        C.cluster(z, None, lambda emb, k: np.zeros(emb.shape[0], int),
                  name="test_zeros")
    except ToolError as err:
        assert err.code == "invalid_clustering_method", err.code
        assert "n_domains" in err.fix, err.fix
    else:
        raise AssertionError("a callable with n_domains=None was accepted")
    claim("callable + n_domains=None -> invalid_clustering_method naming the fix")

    print(f"\nPASS {N_CLAIMS} claims about the domain-count contract")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
