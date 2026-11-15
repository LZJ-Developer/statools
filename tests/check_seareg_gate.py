"""Checks for the numpy transcription of the multislice adaptive depth gate.

Three kinds:

* the isotonic fit against sklearn's, on the same inputs -- the one place the
  port could quietly disagree with upstream is the tail-excess estimator's
  monotone fit, and sklearn is available here, so it is a real differential
  test rather than an argument;
* the tail-excess estimator's behaviour on distributions whose answer is known
  (identical, and a null that is pure noise against an observed tail);
* a whole gate on a synthetic four-slice grid -- initialize, refresh, and the
  model's own invariants (``_validate_adaptive_gate_state``), which are the
  checks the torch model runs on itself after every refresh.
"""
import numpy as np
import scipy.sparse as sp
from sklearn.isotonic import IsotonicRegression

from statools.kernels import seareg_gate as G


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))


def check_pava():
    rng = np.random.default_rng(0)
    worst = 0.0
    for trial in range(200):
        n = int(rng.integers(1, 60))
        x = np.sort(rng.random(n) * 4)
        if trial % 3 == 0:
            y = rng.random(n)                    # noisy
        elif trial % 3 == 1:
            y = np.round(rng.random(n) * 4) / 4  # few levels, many pools
        else:
            y = np.linspace(1, 0, n)             # fully decreasing
        ref = IsotonicRegression(increasing=True, y_min=0.0, y_max=1.0,
                                 out_of_bounds="clip").fit_transform(x, y)
        worst = max(worst, rel(G._pava(y), ref))
    print(f"pava vs sklearn: worst rel {worst:.2e}")
    assert worst < 1e-12, worst


def check_tail_excess():
    """The estimator on a case small enough to compute by hand.

    observed_tail is the share of observed at or above the score, null_tail the
    same for the null, and raw is ``1 - null_tail/observed_tail``; the isotonic
    fit only has to undo local violations. At [1,2,3] against [0,1,2] the raw
    values are 1/3, 1/2 and 1, already increasing.
    """
    gate = G.tail_excess_gate(np.array([1.0, 2.0, 3.0]), np.array([0.0, 1.0, 2.0]))
    expect = np.array([1 - (2 / 3) / 1.0, 1 - (1 / 3) / (2 / 3), 1.0])
    print(f"tail-excess, hand case: {gate.round(6)} vs {expect.round(6)} "
          f"rel {rel(gate, expect):.2e}")
    assert rel(gate, expect) < 1e-12

    rng = np.random.default_rng(1)
    same = rng.random(500)
    gate = G.tail_excess_gate(same, np.tile(same, 20))
    print(f"tail-excess, observed = null: max {gate.max():.2e}")
    assert gate.max() < 1e-9, gate.max()

    # A mixture: half the scores from the null's own law, half shifted clear of
    # it. This is a *tail-count* ratio, not a local FDR, so it reads signal on
    # the shifted half and on the very top of the null-like half (above it the
    # observed tail is all signal), and it is monotone by construction. Pinning
    # the numbers keeps a change in that definition visible.
    low = rng.random(250)
    high = rng.random(250) + 2.0
    observed = np.concatenate([low, high])
    gate = G.tail_excess_gate(observed, rng.random(2000))
    print(f"tail-excess, 50/50 mixture: null-like median {np.median(gate[:250]):.3f}, "
          f"at its top {gate[:250][low > 0.9].min():.3f}, "
          f"shifted half min {gate[250:].min():.3f}")
    assert 0.25 < np.median(gate[:250]) < 0.45, np.median(gate[:250])
    assert gate[250:].min() > 0.95, gate[250:].min()
    order = observed.argsort()
    assert (np.diff(gate[order]) >= -1e-12).all()


def grid_graph(side, radius=1.0):
    """A square lattice's kNN-radius graph, symmetric, in scipy CSR."""
    xs, ys = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
    xy = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float64)
    d = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)
    keep = (d > 1e-9) & (d <= radius * 1.0001)
    a = sp.csr_matrix(keep.astype(np.float64))
    return xy, a


def check_coverage():
    side = 7
    # a unit lattice only has the four cardinal neighbours, so no spot can
    # cover all eight sectors; the diagonal needs a radius past sqrt(2)
    xy, a = grid_graph(side, radius=1.5)
    codes = np.zeros(len(xy), np.int64)
    report = G.spatial_coverage(xy, a, codes)
    row = report["per_slice"][0]
    interior = (side - 2) ** 2
    print(f"coverage on a {side}x{side} lattice: eight-sector {row['eight_sector_covered']} "
          f"(interior {interior}), cardinal {row['cardinal_covered']}")
    assert row["eight_sector_covered"] == interior, row
    assert row["cardinal_covered"] == interior, row


def check_gate():
    side, per_slice = 6, 3
    blocks, coords = [], []
    for s in range(per_slice):
        # diagonals included, so the eight-sector coverage and everything
        # downstream of it is non-trivial rather than vacuously zero
        xy, a = grid_graph(side, radius=1.5)
        blocks.append(a)
        coords.append(xy + 20.0 * s)
    n_slice = side * side
    spatial = sp.block_diag(blocks, format="csr")
    xy = np.concatenate(coords)
    codes = np.repeat(np.arange(per_slice), n_slice)
    n = xy.shape[0]
    rng = np.random.default_rng(2)
    degree = rng.integers(3, 400, n).astype(np.float64)
    gate = G.AdaptiveDepthGate(degree, xy, codes, n_permutations=64, seed=7)
    print("initialize:", {k: round(v, 4) for k, v in gate.initialize(spatial).items()})
    h = rng.normal(size=(n, 16))
    print("refresh_gate:", {k: round(v, 4) for k, v in gate.refresh_gate(h, spatial).items()})
    summary = gate.refresh(h, spatial)
    coef = gate.coefficients()
    print("refresh:", {k: round(v, 4) if isinstance(v, float) else v
                       for k, v in summary.items() if k != "by_slice"})
    assert 0 <= coef["gate"].min() and coef["gate"].max() <= 1
    assert coef["coefficient"].min() >= 0 and coef["coefficient"].max() <= 1 + 1e-6
    assert (gate.state["micro_alpha"] <= 0.03 + 1e-12).all()
    # the model's own ceiling: a receiver may never exceed 1 - protection
    s = gate.state
    room = s["gate"] * (1 - s["effective_P"]) + s["effective_delta"] + s["extra"]
    spare = room - (1 - s["effective_P"])
    print(f"receiver ceiling: worst overrun {float(spare.max()):.2e}")
    assert spare.max() <= 1e-7, spare.max()
    print("check_seareg_gate: ok")


if __name__ == "__main__":
    check_pava()
    check_tail_excess()
    check_coverage()
    check_gate()
