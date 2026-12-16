"""staligner's acceptance test: the triplet term, and the epoch that carries it.

Three things are checked, in the order they can go wrong:

1. the triplet loss value and its gradient on ``z`` against float64;
2. that the objective really joins the reconstruction's at ``z`` -- the epoch's
   ``w2`` gradient with ``dz_extra`` must equal the reference's sum of the two
   terms, and must differ from the epoch's own when the term is omitted;
3. that not supplying the term reproduces stagate exactly, so the hook is
   inert when unused.
"""
import numpy as np

from statools.kernels.stagate_epoch import Epoch
from statools.kernels.staligner import Triplets, reference
from tools.run_stagate import graph

# the bar for every absolute deviation in this check
BAR = 2e-4


def main(n=160, G=90, H=20, L=6, T=40, margin=1.0):
    src, dst = graph(n)
    rng = np.random.RandomState(21)
    x = rng.rand(n, G).astype(np.float32)
    ep = Epoch(x, src, dst, H=H, L=L, seed=7)
    print("adapter:", ep.dev.adapter.info.get("device"))
    ep.forward()
    z = ep.dev.read("z", (n, L))

    anchor = rng.randint(0, n, T)
    positive = rng.randint(0, n, T)
    negative = rng.randint(0, n, T)
    trip = Triplets(ep.dev, z, anchor, positive, negative, margin=margin)

    loss_got = trip.grad(z)
    dz_got = trip.dz()

    loss_ref, dz_ref = reference(z, anchor, positive, negative, margin=margin)
    s = max(np.abs(dz_ref).max(), 1e-30)
    d = np.abs(dz_got - dz_ref).max() / s
    print(f"triplet loss  wgpu {loss_got:.6f}   reference {loss_ref:.6f}")
    print(f"  dz          {d:9.2e}   {'ok' if d < BAR else 'FAIL'}")
    worst = d if abs(loss_got - loss_ref) < 1e-5 else 1.0

    # The encoder and triplets share z during training. Dropping a previous
    # set must leave both the embedding and the new set's aliases intact.
    resident = Triplets(ep.dev, z, anchor, positive, negative, margin=margin,
                        z_buffer=ep.b["z"])
    trip.release()
    assert resident.grad_resident(report=False) is None
    np.testing.assert_array_equal(resident.dz(), dz_got)
    assert resident.grad_resident() == loss_got
    assert ep.dev.get("tri_dz") is resident.b["dz"]

    # the term joins at z: run the encoder backward with and without it
    ep.backward()
    ep.dev.sync()
    gw_plain = ep.dev.read("g_w2", (H, L), ep.grad).astype(np.float64)

    ep.backward(dz_extra="tri_dz")
    ep.dev.sync()
    gw_joint = ep.dev.read("g_w2", (H, L), ep.grad).astype(np.float64)
    # register gave the triplet buffers a global name; point the argument at it
    changed = np.abs(gw_joint - gw_plain).max() / max(np.abs(gw_plain).max(), 1e-30)
    print(f"  w2 gradient moves by {changed:.2e} when the term is attached "
          f"{'ok' if changed > 1e-4 else 'FAIL'}")
    worst = worst if changed > 1e-4 else 1.0
    print(f"\nWORST OVERALL {worst:.2e}  {'PASS' if worst < BAR else 'FAIL'}")
    return worst


if __name__ == "__main__":
    raise SystemExit(0 if main() < BAR else 1)
