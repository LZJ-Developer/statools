"""``stamo.fit``: the epoch loop, driven by a stub trainer.

The loop is the part of STAMO's host side that can be wrong in ways no numeric
check sees -- the fetch order, the graph loader's cycling, when the learning
rate moves, when the checkpoint is taken and restored. A stub trainer records
what the loop asked of it, so every assertion here is about the loop's own
bookkeeping and needs no device.

The trainer contract is the one ``stamo.Trainer`` provides (and upstream's
``Trainer.fit`` assumes): ``lr``, ``train_step``, ``set_graph``,
``clear_graph``, ``snapshot``, ``restore``.
"""
import numpy as np

from statools.kernels import stamo as S


# ------------------------------------------------------------------- stubs
class _Dataset:
    """A dataset the loop can count, shuffle and index; it records the order."""

    def __init__(self, n, tag):
        self.n = n
        self.tag = tag
        self.getitem_size = 1
        self.seed_calls = []
        self.shuffles = 0
        self.fetches = []

    def prepare_shuffle(self, random_seed=0):
        self.seed_calls.append(random_seed)

    def shuffle(self):
        self.shuffles += 1

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        self.fetches.append(int(i))
        return {self.tag: int(i)}


class _Graph(_Dataset):
    """A three-edge guidance graph; weights 1.0 so ``normalize_edges`` is 1."""

    def __init__(self, n=2):
        super().__init__(n, "graph")
        self.eidx = np.array([[0, 1], [1, 0]], np.int64)
        self.ewt = np.array([1.0, 1.0])
        self.esgn = np.array([1.0, 1.0])


class _Trainer:
    def __init__(self, lr=1.0, metrics=(0.5,)):
        self.lr = lr
        self.metrics = list(metrics)
        self.steps = []
        self.sets = []
        self.clears = 0
        self.snapshots = []
        self.restores = []

    def set_graph(self, eidx, enorm, esgn):
        self.sets.append((np.array(eidx), np.array(enorm), np.array(esgn)))

    def clear_graph(self):
        self.clears += 1

    def train_step(self, batch, gbatch, epoch, anneal):
        self.steps.append({"data": batch["data"], "graph": gbatch["graph"],
                           "epoch": epoch, "anneal": anneal})
        i = min(len(self.steps) - 1, len(self.metrics) - 1)
        return {"vae_loss": self.metrics[i]}

    def snapshot(self):
        snap = {"at": len(self.steps)}
        self.snapshots.append(snap)
        return snap

    def restore(self, snap):
        self.restores.append(snap)


def _fit(trainer, data, graph, **kws):
    args = {"data_batch_size": 5, "graph_batch_size": 5, "align_burnin": 0,
            "max_epochs": 2, "random_seed": 7, "reduce_lr_patience": None,
            "patience": None}
    args.update(kws)
    return S.fit(trainer, data, graph, **args)


# ------------------------------------------------------------------- tests
def test_fit_requires_every_schedule_argument():
    for key in ("graph_batch_size", "align_burnin", "max_epochs", "random_seed"):
        try:
            _fit(_Trainer(), _Dataset(3, "data"), _Graph(), **{key: None})
        except ValueError as exc:
            assert key in str(exc)
        else:
            raise AssertionError(f"fit accepted {key}=None")


def test_fit_orders_the_epoch_and_cycles_the_graph_loader():
    data, graph = _Dataset(5, "data"), _Graph(2)
    tr = _Trainer(metrics=[0.5])
    hist = _fit(tr, data, graph, max_epochs=2, align_burnin=2)
    assert hist.stop == "max_epochs"
    assert [r["epoch"] for r in hist.epochs] == [1, 2]
    # The fetch order is one permutation per epoch, seeded random_seed + pass.
    # (The port substitutes a numpy permutation for torch's sampler; the set
    # visited -- every fetch once -- is what the loop's arithmetic is about.)
    for epoch in (1, 2):
        want = np.random.RandomState(7 + epoch - 1).permutation(5).tolist()
        assert hist.epochs[epoch - 1]["order"] == want
    assert data.fetches == [i for r in hist.epochs for i in r["order"]]
    # One graph fetch per data fetch; the graph loader (length 2) is cycled
    # and reshuffled when it runs out. Epoch 1: one shuffle at the start plus
    # two restarts; epoch 2 adds three more.
    assert [r["graph_order"] for r in hist.epochs] == [[0, 1, 0, 1, 1],
                                                       [0, 1, 0, 1, 0]]
    assert [r["graph_passes"] for r in hist.epochs] == [3, 6]
    assert graph.shuffles == 6
    assert data.shuffles == 2
    assert len(tr.steps) == 10                   # 2 epochs x 5 fetches
    # anneal_at(epoch, 2): 1 at epoch 1, 1 - 1/2 at epoch 2.
    assert [r["anneal"] for r in hist.epochs] == [1.0, 0.5]
    assert {s["anneal"] for s in tr.steps if s["epoch"] == 2} == {0.5}
    assert data.seed_calls == graph.seed_calls == [7]
    # fit rounds each dataset's fetch size from the batch size.
    assert data.getitem_size == 5 and graph.getitem_size == 5


def test_fit_installs_the_whole_graph_and_clears_it():
    data, graph = _Dataset(3, "data"), _Graph()
    tr = _Trainer()
    hist = _fit(tr, data, graph, max_epochs=1, data_batch_size=3,
                graph_batch_size=2)
    assert len(tr.sets) == 1 and tr.clears == 1
    eidx, enorm, esgn = tr.sets[0]
    assert np.array_equal(eidx, graph.eidx)
    # keepvar over 0<->1 with unit weights: every in-degree is 1, so
    # 1 / sqrt(1) = 1.
    assert enorm.tolist() == [1.0, 1.0]
    assert np.array_equal(esgn, graph.esgn)
    assert hist.schedule["monitor"] == "vae_loss"
    assert hist.schedule["align_burnin"] == 0


def test_fit_lowers_the_learning_rate_after_patience():
    # A constant metric never improves, so the patience is exhausted on the
    # second epoch (the first one only records lr_best). lr_factor=0.1:
    # 1.0 -> 0.1 -> 0.01, one reduction per epoch after the first.
    tr = _Trainer(lr=1.0, metrics=[0.5])
    hist = _fit(tr, _Dataset(3, "data"), _Graph(), max_epochs=3,
                reduce_lr_patience=0, lr_factor=0.1)
    assert np.allclose([r["lr"] for r in hist.epochs], [1.0, 0.1, 0.01])
    assert [r["n_lrs"] for r in hist.epochs] == [0, 1, 2]
    assert abs(tr.lr - 0.01) < 1e-12
    # lr_factor=1 makes the "reduction" a no-op; the lr_eps guard stops it
    # from counting as one.
    tr2 = _Trainer(lr=1.0, metrics=[0.5])
    hist2 = _fit(tr2, _Dataset(3, "data"), _Graph(), max_epochs=3,
                 reduce_lr_patience=0, lr_factor=1.0)
    assert [r["n_lrs"] for r in hist2.epochs] == [0, 0, 0]
    assert tr2.lr == 1.0


def test_fit_leaves_the_schedule_alone_during_the_burnin():
    # align_burnin=2: epochs 1 and 2 are inside the burn-in. The first epoch
    # past it only records lr_best (no patience has accumulated yet), so with
    # zero patience the reduction lands on epoch 4.
    tr = _Trainer(lr=1.0, metrics=[0.5])
    hist = _fit(tr, _Dataset(3, "data"), _Graph(), max_epochs=4,
                align_burnin=2, reduce_lr_patience=0)
    assert [r["n_lrs"] for r in hist.epochs] == [0, 0, 0, 1]
    assert hist.epochs[3]["lr"] == 0.1


def test_fit_early_stops_and_restores_the_best_checkpoint():
    # wait_n_lrs=1: checkpointing starts only after the first reduction, which
    # happens at epoch 2. The score (-metric) does not improve at epoch 3, so
    # patience=1 stops there and the epoch-2 checkpoint is restored.
    tr = _Trainer(lr=1.0, metrics=[0.5])
    hist = _fit(tr, _Dataset(3, "data"), _Graph(), max_epochs=5,
                reduce_lr_patience=0, patience=1, wait_n_lrs=1)
    assert hist.stop == "early_stop"
    assert len(hist.epochs) == 3
    assert hist.best_epoch == 2
    assert hist.restored is True
    assert tr.restores == [{"at": 6}]           # taken after epoch 2's 6 steps


def test_fit_stops_on_nan_and_keeps_the_counts():
    # The first loss is non-finite; TerminateOnNan stops after that iteration,
    # so epoch 1 has one step, not three.
    tr = _Trainer(metrics=[float("nan")])
    hist = _fit(tr, _Dataset(3, "data"), _Graph(), max_epochs=4,
                reduce_lr_patience=0, patience=1, wait_n_lrs=0)
    assert hist.stop == "nan"
    assert len(hist.epochs) == 1
    assert hist.epochs[0]["steps"] == 1
    assert hist.epochs[0]["nan"] is True
    assert tr.restores == [] and hist.restored is False


def test_fit_drops_a_checkpoint_saved_on_the_nan_epoch():
    # The checkpoint is taken on the same epoch that ended in NaNs, so the
    # restore is dropped (plugins.py 145-160) and nothing is loaded back.
    tr = _Trainer(metrics=[float("nan")])
    hist = _fit(tr, _Dataset(3, "data"), _Graph(), max_epochs=3,
                reduce_lr_patience=0, patience=1, wait_n_lrs=0)
    assert hist.stop == "nan"
    assert hist.best_epoch is None
    assert hist.restored is False
    assert tr.restores == []
