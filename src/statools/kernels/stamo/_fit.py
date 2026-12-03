"""The epoch loop (`fit`) and the per-step trainer that carries the parameters."""

import numpy as np

from statools.kernels.core import Device
from statools.kernels.stamo._data import step_noise
from statools.kernels.stamo._graph_host import attach, normalize_edges
from statools.kernels.stamo._notes import (
    ALIGN_BURNIN_PRG,
    GRAPH_BATCHES,
    MAX_EPOCHS_PRG,
    PATIENCE_PRG,
    REDUCE_LR_PATIENCE_PRG,
)
from statools.kernels.stamo._step import Step


# ---------------------------------------------------------------- the schedule
def anneal_at(epoch, align_burnin):
    """The burn-in factor on the adversarial loss (``compute_losses`` 368-369).

    ``anneal = max(1 - (epoch - 1) / align_burnin, 0) if align_burnin else 0``

    Three cases matter and the third is easy to miss:

    * ``align_burnin`` a positive count: the noise decays linearly from 1 at
      epoch 1 to 0 at ``align_burnin + 1``;
    * ``align_burnin = None`` (or 0): falsy, so there is *no* noise at all --
      this is the state ``get_losses`` runs in, because only ``fit`` sets the
      attribute (stamo.py 652) and resets it to ``None`` afterwards (679);
    * ``align_burnin = inf``, which ``models.train`` uses for the pretrain
      stage (models/__init__.py 190): ``(epoch-1)/inf`` is 0 for every finite
      epoch, so the factor stays at 1 for the whole stage.

    The discriminator's input is nudged by ``anneal * BURNIN_NOISE_EXAG``
    (1.5) times a noise draw whose standard deviation is the latents' own
    per-dimension standard deviation -- the draw itself is an input here.
    """
    return max(1.0 - (epoch - 1) / align_burnin, 0.0) if align_burnin else 0.0


def resolve_hyperparams(data_size, data_batch_size, lr, val_split=0.1,
                        graph_size=None, graph_batches=GRAPH_BATCHES):
    """``STAMOModel.fit``'s AUTO block (stamo.py 1000-1032).

    ``batch_per_epoch = data.size * (1 - val_split) / data_batch_size`` and
    each protocol number becomes ``max(ceil(prg / lr / batch_per_epoch),
    ceil(prg))``: the larger of "the epochs that give this much effective
    progress at this learning rate and batch count" and the raw number of
    epochs.  ``graph_batch_size`` splits the graph's sampled-edge count into
    ``GRAPH_BATCHES`` (32) batches.
    """
    batch_per_epoch = data_size * (1 - val_split) / data_batch_size

    def auto(prg):
        return max(int(np.ceil(prg / lr / batch_per_epoch)),
                   int(np.ceil(prg)))

    out = {"align_burnin": auto(ALIGN_BURNIN_PRG),
           "max_epochs": auto(MAX_EPOCHS_PRG),
           "patience": auto(PATIENCE_PRG),
           "reduce_lr_patience": auto(REDUCE_LR_PATIENCE_PRG)}
    if graph_size is not None:
        out["graph_batch_size"] = int(np.ceil(graph_size / graph_batches))
    return out


def _epoch_order(n, seed):
    """The order one epoch visits its fetches in.

    Upstream's ``DataLoader`` gets a ``torch.Generator`` seeded with
    ``random_seed`` and keeps drawing ``randperm`` from it, so the order is
    torch's sampler.  This port substitutes a numpy permutation seeded the
    same way (``random_seed + pass index``); the *set* visited is every fetch
    exactly once either way, and that is what the loop's arithmetic is about.
    """
    return np.random.RandomState(seed).permutation(n)


class History:
    """What ``fit`` leaves behind: the schedule it ran and what each epoch did."""

    def __init__(self, schedule):
        self.schedule = dict(schedule)
        # one dict per epoch: metrics, anneal, lr, n_lrs, and the fetch order
        self.epochs = []
        self.stop = None          # 'max_epochs' | 'early_stop' | 'nan'
        self.best_epoch = None    # the checkpoint's epoch, if any
        self.restored = False     # whether the best checkpoint was reloaded

    def __repr__(self):
        return (f"History(epochs={len(self.epochs)}, stop={self.stop!r}, "
                f"best_epoch={self.best_epoch}, restored={self.restored})")


def fit(trainer, data, graph, *, val_split=0.1, data_batch_size=128,
        graph_batch_size=None, align_burnin=None, safe_burnin=True,
        max_epochs=None, patience=None, reduce_lr_patience=None,
        wait_n_lrs=1, random_seed=0, fetches_per_batch=1, sampler=None,
        monitor="vae_loss", lr_factor=0.1, lr_threshold=1e-4, lr_eps=1e-8):
    """``Trainer.fit`` (base.py 116) with STAMO's plugins (stamo.py 540).

    ``trainer`` owns the parameters and both optimizers; the loop owns the
    batching, the schedule and the plugins.  Upstream's contract, which this
    keeps:

    * ``trainer.set_graph(eidx, enorm, esgn)`` before the first epoch, with
      ``enorm = normalize_edges(graph.eidx, graph.ewt)`` over the *whole*
      guidance graph (stamo.py 625-629) -- the graph encoder reads these,
      while the loss reads each minibatch's own edges -- and
      ``trainer.clear_graph()`` afterwards (stamo.py 680-682);
    * ``trainer.train_step(batch, gbatch, epoch, anneal)`` once per data
      fetch; the graph loader is cycled when it runs out (``ParallelDataLoader`` 953),
      and every restart of either loader reshuffles its dataset
      (``DataLoader.__iter__`` 935);
    * at the end of an epoch: the averages, then the learning-rate scheduler
      (only past the burn-in), then the checkpoint and early stopping (only
      past the burn-in and, when ``wait_n_lrs`` is set, only after that many
      learning-rate reductions have happened) -- plugin order, base.py
      190-198;
    * ``TerminateOnNan`` (base.py 154) stops after the iteration that
      produced a non-finite loss;
    * at the end the best-scoring checkpoint is restored, unless it was
      saved on the very epoch that ended in NaNs (plugins.py 145-160).

    ``trainer`` must provide ``lr`` (a settable float), ``train_step``,
    ``set_graph``, ``clear_graph``, ``snapshot`` and ``restore``.  Parameters
    and the optimizers' running state are the trainer's and carry across
    steps; the loop carries the datasets' shuffle seeds, the epoch counter,
    the two scheduler states and the checkpoint.

    The iteration counts are the datasets' own lengths (``AnnDataset`` in
    train mode floors, ``GraphDataset`` ceilings), which is what upstream
    yields at the default fetch size: its ``DataLoader`` batches one dataset
    item at a time, so ``drop_last`` never drops anything.

    Validation: upstream has none.  ``val_split`` is required but never used
    -- the split and the validator are commented out (stamo.py 613-616 and
    640-650), ``val_loader`` is ``None``, and early stopping therefore
    monitors the *training* average.  The argument is kept because
    ``resolve_hyperparams`` scales ``batch_per_epoch`` by ``1 - val_split``.

    Returns a :class:`History`.
    """
    required = {"graph_batch_size": graph_batch_size,
                "align_burnin": align_burnin, "max_epochs": max_epochs,
                "random_seed": random_seed}
    for name, value in required.items():
        if value is None:
            raise ValueError(f"`{name}` must be specified!")
    sampler = _epoch_order if sampler is None else sampler

    data.getitem_size = max(1, round(data_batch_size / fetches_per_batch))
    graph.getitem_size = max(1, round(graph_batch_size / fetches_per_batch))
    data.prepare_shuffle(random_seed=random_seed)
    graph.prepare_shuffle(random_seed=random_seed)

    eidx, ewt, esgn = graph.eidx, graph.ewt, graph.esgn
    trainer.set_graph(eidx, normalize_edges(eidx, ewt), esgn)

    burnin = align_burnin if safe_burnin else 0
    hist = History({"val_split": val_split,
                    "data_batch_size": data_batch_size,
                    "graph_batch_size": graph_batch_size,
                    "align_burnin": align_burnin, "safe_burnin": safe_burnin,
                    "max_epochs": max_epochs, "patience": patience,
                    "reduce_lr_patience": reduce_lr_patience,
                    "wait_n_lrs": wait_n_lrs, "random_seed": random_seed,
                    "monitor": monitor})
    lr_best, lr_bad, lr_lrs = None, 0, 0
    es_best, es_bad = None, 0
    ck_epoch, ck_score, ck_snapshot = None, None, None
    nan = False
    last_output = None
    graph_passes = 0
    try:
        for epoch in range(1, int(max_epochs) + 1):
            anneal = anneal_at(epoch, align_burnin)
            order = sampler(len(data), random_seed + epoch - 1)
            data.shuffle()
            graph.shuffle()
            graph_passes += 1
            gorder = sampler(len(graph), random_seed + graph_passes - 1)
            sums, counts = {}, 0
            nan = False
            gpos = 0
            graph_used = []
            for i in order:
                batch = data[int(i)]
                if gpos >= len(gorder):          # cycled graph loader
                    graph.shuffle()
                    graph_passes += 1
                    gorder = sampler(len(graph), random_seed + graph_passes - 1)
                    gpos = 0
                gbatch = graph[int(gorder[gpos])]
                graph_used.append(int(gorder[gpos]))
                gpos += 1
                last_output = trainer.train_step(batch, gbatch, epoch, anneal)
                counts += 1
                for k, v in last_output.items():
                    sums.setdefault(k, []).append(float(v))
                if any(not np.isfinite(float(v)) for v in last_output.values()):
                    nan = True
                    break
            metrics = {k: float(np.mean(v)) for k, v in sums.items()}
            record = {"epoch": epoch, "anneal": float(anneal),
                      "steps": counts, "metrics": metrics, "nan": nan,
                      "lr": float(trainer.lr), "n_lrs": lr_lrs,
                      "order": [int(i) for i in order],
                      "graph_order": graph_used, "graph_passes": graph_passes}
            hist.epochs.append(record)
            metric = metrics[monitor]
            if reduce_lr_patience is not None and epoch > burnin:
                if lr_best is None or metric < lr_best * (1.0 - lr_threshold):
                    lr_best, lr_bad = metric, 0
                else:
                    lr_bad += 1
                if lr_bad > reduce_lr_patience:
                    new_lr = max(float(trainer.lr) * lr_factor, 0.0)
                    if float(trainer.lr) - new_lr > lr_eps:
                        trainer.lr = new_lr
                        lr_lrs += 1
                    lr_bad = 0
                record["lr"] = float(trainer.lr)
                record["n_lrs"] = lr_lrs
            if patience is not None and epoch > burnin and lr_lrs >= wait_n_lrs:
                score = -metric
                if ck_score is None or score > ck_score:
                    ck_epoch, ck_score = epoch, score
                    ck_snapshot = trainer.snapshot()
                if es_best is None:
                    es_best = score
                elif score > es_best:
                    es_best, es_bad = score, 0
                else:
                    es_bad += 1
                if es_bad >= patience:
                    hist.stop = "nan" if nan else "early_stop"
                    break
            if nan:
                hist.stop = "nan"
                break
        if hist.stop is None:
            hist.stop = "max_epochs"
        # plugins.py 145-160: the newest checkpoint is dropped when the run
        # ended on NaNs, then the best one is restored
        if ck_snapshot is not None:
            last_epoch = hist.epochs[-1]["epoch"]
            if not (nan and ck_epoch == last_epoch):
                trainer.restore(ck_snapshot)
                hist.best_epoch = ck_epoch
                hist.restored = True
    finally:
        trainer.clear_graph()
    return hist


# ------------------------------------------------------------ the trainer
class Trainer:
    """``STAMOTrainer``'s per-step half, for :func:`fit`.

    What the trainer owns, and what ``fit`` owns, with upstream's lines:

    * the trainer owns the parameters and both optimisers' state.
      ``STAMOTrainer.compile`` constructs two ``torch.optim.RMSprop`` objects
      (stamo.py 224-254) and ``train_step`` (495-516) runs one step of the
      discriminator on ``lam_align * dsc_loss`` (:506-509) and one step of
      everything else on ``vae_loss - lam_align * dsc_loss`` (:509-515).
      Here that is one :class:`Step`, with the parameters and the RMSprop
      second moments read back after it and seeded into the next one
      (``opt_state``);
    * the trainer owns the graph ``set_graph`` installs -- upstream's
      ``self.eidx``/``self.enorm``/``self.esgn`` (stamo.py 598-604), the
      *whole* guidance graph that ``g2v`` reads (:401) while the graph loss
      scores only the minibatch's edges (:405).  ``clear_graph`` drops it, as
      the ``finally`` does (:678-684);
    * the loop owns the batching, the epoch order, the ``anneal`` schedule,
      the learning-rate reductions and the early-stopping checkpoint/restore
      (``Trainer.fit`` base.py 117, plugins.py 145-160).  It calls
      ``trainer.lr`` and may lower it between steps; ``Step`` reads ``lr``
      when it dispatches the RMSprop kernel, so a lowered rate applies to the
      next step without rebuilding anything.

    ``snapshot``/``restore`` carry the parameters *and* the optimiser state:
    upstream's checkpoint saves ``{"net": ..., "trainer": ...}`` and
    ``STAMOTrainer.state_dict`` holds both optimisers' state dicts
    (stamo.py 733-743), and ``load_state_dict`` restores them (:740-743).

    Each ``train_step`` builds a fresh :class:`Step` -- its buffers are sized
    by the minibatch's neighbour expansion, which changes per fetch -- seeds
    it with this trainer's parameters and moments, writes that step's keyed
    draws, and reads the parameters and moments back.  Those two readbacks are
    host synchronisations: they are the price of carrying state across step
    objects, and the loss readout ``terms()`` the loop reports adds its own.

    ``idx`` is each modality's feature -> guidance-vertex map.  ``params``
    supplies initial weights (``Step``'s initialisers are used when it is
    ``None``).  ``draws`` replaces :func:`step_noise`; it is called as
    ``draws(step=, M=, n=, adj=, anneal=)`` and must return that function's
    dict.
    """

    def __init__(self, idx, *, seed=0, H=256, L=50, hd=256, dropout=0.2,
                 lam_data=1.0, lam_kl=1.0, lam_graph=0.02, lam_align=0.05,
                 lam_cos=0.02, lam_gate_rec=0.001, modality_weight=None,
                 lr=2e-3, rms_alpha=0.99, rms_eps=1e-8, params=None, draws=None,
                 dev=None):
        self.idx = [np.asarray(a, np.uint32) for a in idx]
        self.K = len(self.idx)
        self.seed = int(seed)
        self.H, self.L, self.hd = int(H), int(L), int(hd)
        self.dropout = float(dropout)
        self.lam_data, self.lam_kl = float(lam_data), float(lam_kl)
        self.lam_graph, self.lam_align = float(lam_graph), float(lam_align)
        self.lam_cos, self.lam_gate = float(lam_cos), float(lam_gate_rec)
        self.modality_weight = modality_weight
        self.lr = float(lr)
        self.rms_alpha, self.rms_eps = float(rms_alpha), float(rms_eps)
        self.resident = None       # {name: device buffer} of the last step
        self.resident_params = []  # the names in it that are parameters
        self._pshape = {}          # name -> element shape, for the reads
        self.params = (None if params is None else
                       {k: np.array(v) for k, v in params.items()})
        self.optimizer = None      # {name: sq}, read on demand (see `params`)
        self.dev = Device() if dev is None else dev
        attach(self.dev)
        self.draws = draws
        self.steps = 0
        self.V = None
        self.full = None
        self.full_seen = None

    def set_graph(self, eidx, enorm, esgn):
        """The whole guidance graph, as upstream's ``fit`` installs it."""
        eidx = np.asarray(eidx, np.int64)
        enorm = np.asarray(enorm)
        esgn = np.asarray(esgn)
        V = int(eidx.max()) + 1
        top = max(int(a.max()) for a in self.idx) + 1
        if top > V:
            raise ValueError(
                f"a modality's feature maps to vertex {top - 1}, but the "
                f"guidance graph has {V} vertices (its highest edge index is "
                f"{V - 1}); an isolated vertex has no encoder row")
        self.V = V
        self.full = (eidx[0], eidx[1], enorm, esgn, None)
        self.full_seen = (eidx.copy(), enorm.copy(), esgn.copy())

    def clear_graph(self):
        self.full = None

    def _draws(self, step, M, n, adj, anneal):
        return step_noise(self.seed, step, M=M, H=self.H, L=self.L,
                          hd=self.hd, V=self.V, n=n, dropout=self.dropout,
                          anneal=anneal, adj=adj)

    def train_step(self, batch, gbatch, epoch, anneal):
        if self.full is None:
            raise RuntimeError("set_graph() must be called before a step")
        items = list(batch)
        K = self.K
        pmsk = np.asarray(items[7 * K])
        B = int(pmsk.shape[0])
        x = [np.asarray(a)[:B] for a in items[0:K]]
        rep = [np.asarray(a) for a in items[K:2 * K]]
        adj = [np.asarray(a) for a in items[5 * K:6 * K]]
        M = [int(a.shape[0]) for a in rep]
        g = [np.asarray(a) for a in gbatch]
        d = (self.draws or self._draws)(step=self.steps, M=M, n=K * B,
                                        adj=adj, anneal=anneal)
        st = Step(x, rep, adj, pmsk, self.full,
                  loss_edges=(g[0][0], g[0][1], g[1], g[2]), idx=self.idx,
                  H=self.H, L=self.L, hd=self.hd,
                  seed=self.seed * 1000003 + self.steps, dropout=self.dropout,
                  lam_data=self.lam_data, lam_kl=self.lam_kl,
                  lam_graph=self.lam_graph, lam_align=self.lam_align,
                  lam_cos=self.lam_cos, lam_gate_rec=self.lam_gate,
                  modality_weight=self.modality_weight, lr=self.lr,
                  rms_alpha=self.rms_alpha, rms_eps=self.rms_eps,
                  anneal=anneal, noise=d["noise"], sp_edges=d["sp"],
                  init=None if self.resident else self.params,
                  opt_state=None if self.resident else self.optimizer,
                  resident=self.resident, resident_shapes=self._pshape,
                  dev=self.dev)
        # the step's resident draws are inputs: replace what the constructor
        # drew with this step's keyed ones
        writes = [("du_dm0", d["dum"][0]), ("du_dm1", d["dum"][1]),
                  ("gd_eps", d["geps"])]
        for k in range(K):
            writes += [(f"k{k}_eps", d["eps"][k]), (f"k{k}_dm", d["dm"][k])]
        for nm, arr in writes:
            st.dev.queue.write_buffer(st.named[nm], 0,
                                      np.ascontiguousarray(arr).tobytes())
        st.inp[:] = [{"eps": d["eps"][k], "dm": d["dm"][k]} for k in range(K)]
        st.du_mask = d["dum"]
        st.ginp = {"eps": d["geps"]}
        st.step()
        terms = st.terms()
        # The parameters and both RMSprop moments stay on the device: the next
        # step is built on the same buffers (`resident`) instead of reading
        # them back and uploading them again -- 96 ms of a 266 ms step at
        # tutorial width, 2026-11-29. `params`/`optimizer` read them when a
        # caller asks (snapshot, the readout step).
        self.resident = dict(st.p)
        self.resident.update({"sq_" + k: st.sq["sq_" + k] for k in st.p})
        self.resident_params = list(st.p)
        self._params = self._optimizer = None
        self._pshape = dict(st.shape)
        # Everything else the step allocated is finished with: two dense (M, F)
        # representations are the largest thing on the device, and leaving them
        # in the dispatch pool would pin a fresh set every step (Device.forget).
        keep = {id(b) for b in self.resident.values()}
        self.dev.forget([b for b in st.named.values() if id(b) not in keep])
        self.steps += 1
        return terms

    @property
    def params(self):
        """The parameters, read off the device the first time they are asked
        for after a step (the step itself no longer reads them)."""
        if self._params is None:
            self._params = {k: self.dev.read(k, self._pshape[k])
                            for k in self.resident_params}
        return self._params

    @params.setter
    def params(self, value):
        self._params = (None if value is None
                        else {k: np.array(v) for k, v in value.items()})
        self.resident = None      # host values: the next step uploads them

    @property
    def optimizer(self):
        """The RMSprop second moments, read off the device on first use."""
        if self._optimizer is None:
            self._optimizer = {
                k: self.dev.read("sq_" + k, self._pshape[k])
                for k in self.resident_params}
        return self._optimizer

    @optimizer.setter
    def optimizer(self, value):
        self._optimizer = (None if value is None
                           else {k: np.array(v) for k, v in value.items()})
        self.resident = None

    def snapshot(self):
        """The parameters and both optimisers' state, as the checkpoint has."""
        return {"params": {k: v.copy() for k, v in self.params.items()},
                "optimizer": {k: v.copy() for k, v in self.optimizer.items()}}

    def restore(self, snap):
        self.params = {k: v.copy() for k, v in snap["params"].items()}
        self.optimizer = {k: v.copy() for k, v in snap["optimizer"].items()}
