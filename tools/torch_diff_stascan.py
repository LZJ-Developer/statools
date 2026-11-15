"""STASCAN: torch's own VGG16 classifier against the wgpu port, from identical
weights, one training step on each side, at two input sizes.

`tests/check_stascan.py` compares the port to a float64 numpy transcription of
`model.py`. This compares it to the upstream code itself --
`algorithms/packages/stascan/STASCAN/STASCAN/model.py`'s `STASCANNet`, whose
`features` is torchvision's `vgg16().features` carrying the exact Keras no-top
kernels, `nn.CrossEntropyLoss`, `torch.optim.SGD(lr=1e-3, momentum=0.9)` and
`nn.Dropout(0.5)` -- on the same batch, at two shapes:

    logits = model(x)                      # batch 2, 4 classes
    loss   = F.cross_entropy(logits, y)
    loss.backward()
    SGD(lr=1e-3, momentum=0.9).step()

What is compared: the logits, the loss, all 30 parameter gradients, the SGD
momentum buffers and every parameter after the step. The bar is torch's own
float32-versus-float64 gap for the same quantity, times 32 and never below
2e-6; the float64 run happens on the torch side, which exchanges only that
per-tensor gap as a scalar.

Two cases, because two backward steps are not continuous
--------------------------------------------------------
A 2x2 max pool's backward sends each window's gradient to one position. When a
window's two largest values are closer than the two implementations' values
differ there, the two sides can choose different positions, and one whole
gradient entry moves -- thousands of times that weight gradient's float32 bar.
ReLU's backward is a step too: both sides mask with ``x > 0``, so a
pre-activation close enough to zero for the two sides to land on opposite
sides zeroes one dy entry on one side and not the other, which moves a whole
output-channel slab of that convolution's weight gradient. A relative-error
bar cannot gate a quantity that jumps when two floats tie or straddle zero, so
a case is only *decidable* when neither situation occurs. This tool counts
both for every case (see "The census" below) and takes its verdict from the
decidable case(s):

* ``224x224`` -- the golden run's spot size, five pools to 7x7, upstream's own
  ``STASCANNet`` verbatim. It is a **witness**: at the draw this tool uses it
  is undecidable (11 pool windows at risk, 2 argmax differences -- the first
  has its two largest values 3.2e-8 of that map's max apart, the window the
  diagnosis named -- and 4 pre-ReLU activations at risk, 2 ReLU masks
  differing), so its rows are printed but *not* counted toward the verdict.
  It also shows its work: the census names every window and activation.
* ``32x32`` -- the smallest input the port accepts, five pools to 1x1, zero
  windows and zero activations at risk at this draw. The verdict comes from
  its rows, at its own float64 floor.

Both cases use the same Keras conv kernels, the same seeds, the same dropout
mask draw and the same one-step optimiser.

The small case: what is upstream and what is rebuilt
----------------------------------------------------
Upstream's ``STASCANNet.__init__`` hard-codes ``nn.Linear(512 * 7 * 7, 256)``
as the classifier's fan-in, which is 224x224 only. So for a smaller input:

* **Upstream, verbatim** -- the whole conv stack. The torch side imports
  ``model.keras_vgg16_features`` from the vendored tree, which is the exact
  function ``STASCANNet.__init__`` calls to build ``self.features``
  (torchvision's ``vgg16().features`` with the Keras no-top kernels mapped the
  way upstream maps them). Every ``nn.Conv2d``, ``nn.ReLU`` and
  ``nn.MaxPool2d`` the gradients flow through is that object, unedited.
* **Rebuilt** -- only the classifier head: the same module list upstream's
  ``__init__`` builds (``Flatten``, ``Linear(F, 256)``, ``ReLU(inplace=True)``,
  ``Dropout(0.5)``, ``Linear(256, n_class)``) with ``F`` the fan-in the actual
  spatial map produces -- 512 * 1 * 1 = 512 at 32x32, where upstream's constant
  says 512 * 7 * 7. The port needs no rebuild: ``StascanNet`` derives ``self.F``
  from ``size`` (512 * 7 * 7 at 224, 512 at 32), so its own head is the same
  code path. Both sides load the head from the *same arrays*, drawn port-side
  with ``RandomState(8)`` at He scale.

Why the conv gradients are still a comparison against upstream code: the
quantity under test is dL/d(conv kernel, conv bias). On the torch side that
number is produced entirely by upstream's autograd running through upstream's
conv and pool modules with upstream's kernels -- the head only supplies dL/du
at the flatten boundary, exactly where upstream's own ``Flatten`` sits. The
head's fan-in is the only thing that changed, and its two linear layers are
compared on their own rows (``grad classifier``) at both sizes; and the
forward rows (logits, loss) must agree before a conv gradient can be read at
all. Nothing between the conv kernels and the loss was rewritten on the
torch side; the port's side at 32 is the port's own code at a smaller ``size``.

Where the identical weights come from
-------------------------------------
* The thirteen convolution kernels and their biases are the real Keras VGG16
  no-top checkpoint (`keras_weights_path()`, the file `run_STASCAN.py`
  loads). Each side reads it with its own loader -- the port's
  `keras_conv_weights`, upstream's `keras_vgg16_features` -- and the first row
  below requires the 26 tensors those two loaders produce to be *bit*
  identical, which is also the check that the `(kh, kw, in, out) ->
  (out, in, kh, kw)` mapping and the h5 visit order agree. Both cases load the
  same file the same way; the check is run against the 224 case's arrays.
* The classifier has no pretrained values; the port draws it with
  ``RandomState(8)`` at He scale, exactly as ``check_stascan.keras_case``
  does, and the torch side copies those arrays. The draw depends on the
  fan-in, so each case draws its own; the 224 draw is the one this tool has
  always used. Input, labels and the dropout mask are drawn port-side per case
  (``RandomState(9)``, ``RandomState(9)``, ``RandomState(10)``) and handed
  over, so both sides see the same float32 bytes.

Dropout, and the one thing this test replaces in upstream's code
----------------------------------------------------------------
`nn.Dropout`'s mask is drawn from torch's global RNG, which is not reproducible
across implementations. The mask is drawn on the port side, scaled by 1/(1-p)
as the inverted convention requires, and injected: `--side torch` swaps
upstream's `classifier[3]` for a module that multiplies by that mask, which is
the arithmetic `nn.Dropout` performs in train mode (`x * m / (1-p)`). Nothing
else in upstream's model (or in the rebuilt head) is touched.

The census
----------
The tool dumps every conv's pre-ReLU output from both sides and runs two
censuses on them.

*Pooling.* For every 2x2 pool window: the map, the window, its two largest
values, their gap, that gap as a fraction of the map's max, the two sides'
measured disagreement on that window, and whether the argmax differs.

* ``at risk`` -- windows whose top-two gap is at most **twice the two sides'
  measured disagreement on that window**. This is the exact condition under
  which a flip is possible: if the torch values are ``t1 >= t2`` with gap
  ``g`` and the port moves each entry by at most ``d``, the port can order
  them the other way only when ``g <= 2d``.
* ``argmax differs`` -- windows where the two sides actually chose different
  positions, the observed consequence.
* the ``1e-6`` / ``1e-5`` columns -- how many gaps are within that fraction of
  the map's max, the scale of the forward disagreement the port was measured
  at. They are context, not the test: the map-wide worst disagreement is an
  outlier, and a per-window test does not spend it on windows far from it.

*ReLU.* For every conv output: the largest and smallest magnitude, the number
of entries at risk and the number whose mask actually differs.

* ``at risk`` -- entries where ``|torch| <= |torch - port|``: a disagreement
  of the measured size is then enough to put the two sides on opposite sides
  of zero. ``mask differs`` is the observed consequence.

A case is *decidable* when both at-risk counts are zero; then no window and no
activation can send its gradient anywhere else. A decidable case also prints
the windows that fall inside the 1e-6 column but are still not at risk, with
the gap and the disagreement measured on each, so the reader can check the
decision rather than take "0" on faith.

The 224 case this was written against: 3,060,736 pool windows over its five
pools (2,238,451 of them non-zero) and 27,095,040 conv-output entries; 11 pool
windows and 4 pre-ReLU activations at risk, with 2 argmax differences and 2
ReLU masks differing -- the first pool at 3.2e-8 of that map's max (the window
the diagnosis named), the second at 3.9e-7, conv 0 at +3.0e-8/-6.0e-8, conv 4
at -4.8e-6/+1.7e-6. The 32 case: 62,464 windows (47,732 non-zero) and 552,960
conv-output entries, 0 at risk on both censuses; its one window inside the
1e-6 column still has a gap more than twice the disagreement measured on it,
and the tool prints that window. No conv-output entry at 32 is within its own
measured disagreement of zero.

Not covered, and why
--------------------
* Upstream's `_fit` (`model.py:263`) runs the forward under `autocast(bf16)` on
  CUDA. Both sides here run plain float32 (and float64, for the floor), which
  is the arithmetic the port implements; nothing checks bf16.
* The data pipeline -- PIL resize, Keras' border-filling affine, the flip
  (`_SpotDataset`) -- stays outside the model on both sides, so the batch is
  handed in.
* The epoch loop, a batch of 32 (the golden run's), `predict`/softmax, and
  sizes the port does not accept (anything not divisible by 32).
* The 32 case's head is rebuilt (see above), so its classifier rows compare
  the port's implementation of the same two linears, not upstream's tensors;
  the conv rows at 32 are the comparison against upstream.

Two interpreters, because no environment holds both stacks: the port needs
`wgpu` (python >= 3.11), upstream needs torch + torchvision + h5py. They
exchange weights and results as raw float32 in `.npz`; neither side imports
the other's modules.

    python -m tools.torch_diff_stascan --side port --out /tmp/ss_port.npz
    STASCAN_SRC=/path/to/STASCAN/STASCAN torch-env/bin/python \\
        tools/torch_diff_stascan.py --side torch --out /tmp/ss_torch.npz \\
        --in /tmp/ss_port.npz
    python -m tools.torch_diff_stascan --side compare --out /tmp/ss_port.npz \\
        --b /tmp/ss_torch.npz

`STASCAN_SRC` is the directory containing upstream's `model.py`; it defaults to
the vendored checkout. The Keras file is found by `STASCAN_WEIGHTS`, else the
`.statools/cache` path `check_stascan` uses.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MAIN_SIZE = 224             # the golden run's spot size; five pools -> 7x7
SMALL_SIZE = 32             # the smallest side the port accepts; five pools -> 1
CASES = ((MAIN_SIZE, "224x224"), (SMALL_SIZE, "32x32"))
N = 2                       # batch; two rows so the loss is a real mean
N_CLASS = 4
HIDDEN = 256
SEED_CLS, SEED_X, SEED_Y, SEED_MASK, SEED_MODEL = 8, 9, 9, 10, 8
LR, MOMENTUM, P_DROP = 1e-3, 0.9, 0.5
TOP2_REF = (1e-6, 1e-5)     # census columns: gap as a fraction of the map's max
LIST_AT_RISK = 4            # at-risk windows printed per pool

# The patched upstream copy sits in `spatia`'s `algorithms/packages`, beside
# this checkout; $STASCAN_SRC points elsewhere.
DEFAULT_SRC = os.path.abspath(os.path.join(
    ROOT, os.pardir, "spatia", "algorithms", "packages", "stascan", "STASCAN", "STASCAN"))
WEIGHTS_NAME = "vgg16_weights_tf_dim_ordering_tf_kernels_notop.h5"

# torchvision vgg16().features indices of the thirteen convolutions
CONVS = (0, 2, 5, 7, 10, 12, 14, 17, 19, 21, 24, 26, 28)
# the convolution-list indices followed by a 2x2 pool, and the torchvision
# indices of those convolutions (whose output is what the pool sees)
POOL_CONVS = (1, 3, 6, 9, 12)
POOL_SRC = tuple(CONVS[i] for i in POOL_CONVS)

CLAIM = ("classifier.1.weight", "classifier.1.bias",
         "classifier.4.weight", "classifier.4.bias")


def keras_weights_path():
    """``STASCAN_WEIGHTS``, else the ``.statools/cache`` file beside the tree."""
    explicit = os.environ.get("STASCAN_WEIGHTS")
    if explicit:
        return explicit
    for up in Path(__file__).resolve().parents:
        cand = up / ".statools" / "cache" / WEIGHTS_NAME
        if cand.is_file():
            return str(cand)
    raise SystemExit("missing_vgg16_weights: set STASCAN_WEIGHTS to the Keras "
                     f"VGG16 no-top file ({WEIGHTS_NAME})")


def side_port(out_path):
    from statools.kernels.core import Device
    from statools.kernels.stascan_net import CHANNELS, StascanNet, keras_conv_weights

    path = keras_weights_path()
    keras = keras_conv_weights(path)          # the real Keras kernels
    dev = Device()
    print(f"port: {dev.adapter.info.get('device')}, weights {path}")
    payload = {}

    for size, tag in CASES:
        W = dict(keras)
        fan_in = CHANNELS[-1][1] * (size // 32) ** 2
        rng = np.random.RandomState(SEED_CLS)  # the classifier has no pretrained
        W["classifier.1.weight"] = rng.normal(
            0, np.sqrt(2.0 / fan_in), (HIDDEN, fan_in)).astype(np.float32)
        W["classifier.1.bias"] = np.zeros(HIDDEN, np.float32)
        W["classifier.4.weight"] = rng.normal(
            0, np.sqrt(2.0 / HIDDEN), (N_CLASS, HIDDEN)).astype(np.float32)
        W["classifier.4.bias"] = np.zeros(N_CLASS, np.float32)
        x = np.random.RandomState(SEED_X).uniform(
            0.0, 1.0, (N, size, size, 3)).astype(np.float32)
        y = np.random.RandomState(SEED_Y).randint(0, N_CLASS, N)
        mask = (np.random.RandomState(SEED_MASK).random_sample(
            (N, HIDDEN)) < (1.0 - P_DROP)).astype(np.float32)

        model = StascanNet(N_CLASS, batch=N, size=size, seed=SEED_MODEL, dev=dev)
        if (model.lr, model.mu, model.p_drop) != (LR, MOMENTUM, P_DROP):
            raise SystemExit(f"the port's defaults moved: {model.lr}, "
                             f"{model.mu}, {model.p_drop}")
        if model.F != fan_in:
            raise SystemExit(f"the port's flatten width is {model.F} at {size}, "
                             f"not {fan_in}")
        model.load_state_dict(W)
        model.set_input(x)
        model.forward(mask)
        logits = model.logits()
        loss = model.loss(y)
        # every conv's pre-ReLU output: the pooling census takes its windows
        # from max(a, 0), and the ReLU census compares the sign of a itself
        for i, (cin, cout) in enumerate(CHANNELS):
            h, w = model.sizes[i]
            payload[f"{tag}:conv{i}_y"] = dev.read(
                f"c{i}_y", (model.n * h * w, cout), model.b).reshape(
                    model.n, h, w, cout)
        model.backward()
        grads = model.grads()
        model.step()

        payload.update({f"{tag}:p0_{k}": v for k, v in W.items()})
        payload.update({f"{tag}:g_{k}": v for k, v in grads.items()})
        payload.update({f"{tag}:mo_{k}": v for k, v in model.momentum().items()})
        payload.update({f"{tag}:p1_{k}": v for k, v in model.state_dict().items()})
        payload.update({f"{tag}:x": x, f"{tag}:y": y, f"{tag}:mask": mask,
                        f"{tag}:logits": logits,
                        f"{tag}:loss": np.array([loss], np.float32)})
        print(f"port: {tag}: loss {loss:.6f}, {len(grads)} gradients, "
              f"flatten width {model.F}")

    np.savez(out_path, **payload)
    print(f"port: wrote {out_path}")


def upstream_dir():
    src = os.environ.get("STASCAN_SRC") or DEFAULT_SRC
    if not os.path.isfile(os.path.join(src, "model.py")):
        raise SystemExit(f"set STASCAN_SRC to the directory containing "
                         f"upstream's model.py (looked in {src})")
    return src


def side_torch(out_path, in_path):
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, upstream_dir())
    import model as up  # upstream's torch VGG16 port

    class FixedDropout(torch.nn.Module):
        """``nn.Dropout(0.5)`` in train mode with the mask handed in."""

        def __init__(self, keep):
            super().__init__()
            self.register_buffer("m", keep / (1.0 - P_DROP))

        def forward(self, v):
            return v * self.m

    class RebuiltHead(torch.nn.Module):
        """Upstream's ``features`` plus its classifier at a smaller fan-in.

        The classifier is the same module list ``STASCANNet.__init__`` builds
        -- ``Flatten``, ``Linear(F, 256)``, ``ReLU(inplace=True)``,
        ``Dropout(0.5)``, ``Linear(256, n_class)`` -- with ``F`` the fan-in the
        actual spatial map produces instead of the hard-coded 512*7*7. The
        ``features`` object passed in is upstream's own.
        """

        def __init__(self, features, fan_in, n_class):
            super().__init__()
            self.features = features
            self.classifier = torch.nn.Sequential(
                torch.nn.Flatten(),
                torch.nn.Linear(fan_in, HIDDEN),
                torch.nn.ReLU(inplace=True),
                torch.nn.Dropout(P_DROP),
                torch.nn.Linear(HIDDEN, n_class),
            )

        def forward(self, x):
            return self.classifier(self.features(x))

    z = np.load(in_path)
    path = keras_weights_path()

    feats = up.keras_vgg16_features(path)      # upstream's own h5 mapping
    # upstream's features is a bare Sequential: its keys lose the "features."
    # prefix the state_dict of STASCANNet has
    kernels = {"features." + k: v.detach().cpu().numpy().copy()
               for k, v in feats.state_dict().items()}
    payload = {"keras_" + k: v for k, v in kernels.items()}
    del feats

    def torch_case(size, port_p0, x, y, mask):
        """One case on torch's side: both dtypes, one optimizer step each."""
        fan_in = int(np.asarray(port_p0["classifier.1.weight"]).shape[1])

        def build(dtype):
            features = up.keras_vgg16_features(path)
            model = (up.STASCANNet(N_CLASS, features) if size == MAIN_SIZE
                     else RebuiltHead(features, fan_in, N_CLASS))
            sd = model.state_dict()
            for k in CLAIM:
                sd[k].copy_(torch.as_tensor(port_p0[k]))
            model.load_state_dict(sd)
            model.classifier[3] = FixedDropout(mask)
            model.train()
            return model.to(dtype)

        def run(dtype, diagnose=False):
            model = build(dtype)
            seen = {}
            if diagnose:
                for idx in CONVS:
                    getattr(model.features, str(idx)).register_forward_hook(
                        lambda mod, inp, out, i=idx: seen.__setitem__(
                            i, out.detach().float().permute(
                                0, 2, 3, 1).numpy().copy()))
            opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)
            opt.zero_grad()
            logits = model(x.to(dtype))
            loss = F.cross_entropy(logits, y)
            loss.backward()
            grads = {n: p.grad.detach().cpu().numpy().copy()
                     for n, p in model.named_parameters()}
            opt.step()
            out = {"logits": logits.detach().cpu().numpy().copy(),
                   "loss": np.array([float(loss.detach())], np.float32)}
            out.update({f"g_{k}": v for k, v in grads.items()})
            out.update({f"mo_{n}": opt.state[p]["momentum_buffer"].detach()
                        .cpu().numpy().copy() for n, p in model.named_parameters()})
            out.update({f"p1_{n}": p.detach().cpu().numpy().copy()
                        for n, p in model.named_parameters()})
            if diagnose:
                # every conv's pre-ReLU output, in the port's NHWC layout
                for idx, act in seen.items():
                    out[f"conv{CONVS.index(idx)}_y"] = act
            return out

        return run(torch.float32, diagnose=True), run(torch.float64), fan_in

    for size, tag in CASES:
        prefix = f"{tag}:p0_"
        port_p0 = {k[len(prefix):]: z[k] for k in z.files if k.startswith(prefix)}
        x = torch.as_tensor(z[f"{tag}:x"]).permute(0, 3, 1, 2).contiguous()
        y = torch.as_tensor(z[f"{tag}:y"]).long()
        mask = torch.as_tensor(z[f"{tag}:mask"])

        o32, o64, fan_in = torch_case(size, port_p0, x, y, mask)
        payload.update({f"{tag}:{k}": v for k, v in o32.items()})
        # the float64 run is only needed for each quantity's float32 floor,
        # relerr(f64, f32); exchanging the scalar keeps the npz to the f32 data
        payload.update({f"{tag}:floor_{k}": relerr(v, o32[k])
                        for k, v in o64.items()})
        what = ("upstream STASCANNet, verbatim" if size == MAIN_SIZE
                else "upstream features, head rebuilt at the produced fan-in")
        print(f"torch: {tag}: {what}, head fan-in {fan_in}, "
              f"loss {float(o32['loss'][0]):.6f} "
              f"(f64 {float(o64['loss'][0]):.6f})")

    np.savez(out_path, **payload)
    print(f"torch: wrote {out_path}")


def relerr(got, want, scale=0.0):
    """max |got - want| / max(|want|'s largest entry, scale).

    ``scale`` floors the denominator: a tensor whose true value is zero would
    otherwise be divided by its own rounding noise.
    """
    got = np.asarray(got, np.float64)
    want = np.asarray(want, np.float64)
    den = max(float(np.abs(want).max()) if want.size else 0.0, float(scale))
    if den == 0.0:
        return 0.0
    return float(np.abs(got - want).max()) / den


def bar_for(floor):
    """32x the measured float32 floor, never below 2e-6."""
    return max(32.0 * floor, 2e-6)


class Rows:
    """Row tally. ``counted=False`` (a witness case) prints every row but keeps
    it out of the verdict."""

    def __init__(self, label="", counted=True):
        self.label = label
        self.counted = counted
        self.worst = 0.0
        self.bad = 0
        self.n = 0

    def _tail(self):
        return "" if self.counted else "   [witness, not counted]"

    def claim(self, label, ok, note=""):
        self.n += 1
        self.bad += not ok
        self.worst = max(self.worst, 0.0 if ok else 1e9)
        print(f"  {label:<38} {'ok' if ok else 'FAIL'}{note}{self._tail()}",
              flush=True)

    def add(self, label, got, want, floor, note=""):
        err = relerr(got, want)
        bar = bar_for(floor)
        ok = err <= bar
        self.n += 1
        self.bad += not ok
        self.worst = max(self.worst, err / bar)
        print(f"  {label:<38} {err:9.2e}  floor {floor:8.1e}  bar {bar:8.1e}  "
              f"{'ok' if ok else 'FAIL'}  {err / bar:5.2f}x{note}{self._tail()}",
              flush=True)

    def group(self, label, got, want, floor, names):
        """One row over several tensors: the worst one against its own bar."""
        worst = (-1.0, "", 0.0, 0.0)
        for k in names:
            err = relerr(got[k], want[k])
            bar = bar_for(floor[k])
            if err / bar > worst[0]:
                worst = (err / bar, k, err, bar)
        ratio, k, err, bar = worst
        ok = ratio <= 1.0
        self.n += 1
        self.bad += not ok
        self.worst = max(self.worst, ratio)
        print(f"  {label:<38} {err:9.2e}  bar {bar:8.1e}  "
              f"{'ok' if ok else 'FAIL'}  {ratio:5.2f}x  {len(names)} tensors"
              f", worst {k}{self._tail()}", flush=True)


def _windows(a):
    """(n, h, w, c) -> (n, h/2, w/2, 4, c), the four entries in the order the
    pool's argmax tie rule reads them: top-left, top-right, bottom-left,
    bottom-right."""
    n, h, w, c = a.shape
    return a.reshape(n, h // 2, 2, w // 2, 2, c).transpose(
        0, 1, 3, 2, 4, 5).reshape(n, h // 2, w // 2, 4, c)


def pool_census(pre_port, pre_torch):
    """Every 2x2 pool window of one map, from both sides' post-ReLU values.

    The inputs are the conv outputs that feed the pool; the window values the
    pool compares are ``max(a, 0)``, which is applied here. A window is *at
    risk* when its top-two gap is at most twice the two sides' measured
    disagreement over its four entries: if torch's top two are ``t1 >= t2``
    and the port shifts each entry by at most ``d``, only a gap ``<= 2d`` can
    be reordered. ``argmax differs`` is the observed consequence, which must
    be zero when ``risk`` is zero.
    """
    a_p = np.maximum(np.asarray(pre_port, np.float64), 0.0)
    a_t = np.maximum(np.asarray(pre_torch, np.float64), 0.0)
    if a_p.shape != a_t.shape:
        raise SystemExit(f"pool maps differ in shape: {a_p.shape} vs {a_t.shape}")
    win_t, win_p = _windows(a_t), _windows(a_p)
    mmax = float(a_t.max()) if a_t.size else 0.0
    top = np.sort(win_t, axis=-2)
    top1, top2 = top[..., -1, :], top[..., -2, :]
    valid = top1 > 0.0                       # an all-zero window is not a tie
    gap = np.where(valid, top1 - top2, np.inf)
    rel = gap / mmax if mmax > 0.0 else np.full_like(gap, np.inf)
    delta = np.abs(win_p - win_t).max(axis=-2)
    risk = valid & (gap <= 2.0 * delta)
    exact = valid & (gap == 0.0)
    arg_t = win_t.argmax(axis=-2)
    arg_p = win_p.argmax(axis=-2)
    mismatch = arg_t != arg_p

    def window(b, i, j, ch):
        return {
            "b": int(b), "i": int(i), "j": int(j), "ch": int(ch),
            "top1": float(top1[b, i, j, ch]), "top2": float(top2[b, i, j, ch]),
            "gap": float(gap[b, i, j, ch]), "rel": float(rel[b, i, j, ch]),
            "delta": float(delta[b, i, j, ch]),
            "arg_t": int(arg_t[b, i, j, ch]), "arg_p": int(arg_p[b, i, j, ch]),
            "differs": bool(mismatch[b, i, j, ch]),
        }

    def collect(mask):
        found = [window(*(int(v) for v in q)) for q in np.argwhere(mask)]
        found.sort(key=lambda w: w["rel"])
        return found

    th = min(TOP2_REF)
    return {
        "mmax": mmax, "valid": int(valid.sum()), "exact": int(exact.sum()),
        "counts": [int((rel <= ref).sum()) for ref in TOP2_REF],
        "risk": int(risk.sum()), "mismatch": int(mismatch.sum()),
        "windows": collect(risk),
        # inside the tighter fixed threshold of the map's max but not at risk:
        # the windows that make a decidable case worth reading
        "near": collect(valid & (rel <= th) & ~risk),
    }


def _print_window(w, prefix):
    print(f"     {prefix} b{w['b']} win {w['i']},{w['j']} ch {w['ch']}: "
          f"top1 {w['top1']:.9g} top2 {w['top2']:.9g} gap {w['gap']:.3g} "
          f"({w['rel']:.2e} of map max; |d| {w['delta']:.2e})  argmax "
          f"torch {w['arg_t']} / port {w['arg_p']}"
          f"{'  DIFFERS' if w['differs'] else ''}")


def relu_census(conv_port, conv_torch):
    """The other discontinuity: ReLU's backward is a step in the sign.

    Both sides use ``x > 0`` for the mask, so the only way the masks can
    differ is the two sides' pre-activations landing on opposite sides of
    zero. When that happens one dy entry is zeroed on one side and not the
    other, which moves a whole output-channel slab of that convolution's
    weight gradient. An entry is *at risk* when ``|torch| <= |torch - port|``
    (and the two values are not both exactly the same float): then a
    disagreement of the measured size is enough to put them on opposite sides
    of zero. ``mask differs`` is the observed consequence.
    """
    a_p = np.asarray(conv_port, np.float64)
    a_t = np.asarray(conv_torch, np.float64)
    if a_p.shape != a_t.shape:
        raise SystemExit(f"conv outputs differ in shape: {a_p.shape} vs {a_t.shape}")
    d = np.abs(a_p - a_t)
    risk = (np.abs(a_t) <= d) & (d > 0.0)
    mask = (a_t > 0.0) != (a_p > 0.0)
    entries = []
    for q in np.argwhere(risk):
        t = tuple(int(v) for v in q)
        entries.append({"at": t, "t": float(a_t[t]), "p": float(a_p[t]),
                        "d": float(d[t]), "differs": bool(mask[t])})
    entries.sort(key=lambda e: abs(e["t"]) - e["d"])
    return {"scale": float(np.abs(a_t).max()) if a_t.size else 0.0,
            "min_abs": float(np.abs(a_t).min()) if a_t.size else 0.0,
            "max_d": float(d.max()) if d.size else 0.0,
            "risk": int(risk.sum()), "mask": int(mask.sum()),
            "entries": entries}


def print_census(tag, pool_recs, relu_recs):
    print(f"\n-- pooling census, {tag}: every 2x2 window, both sides' post-ReLU")
    print("   values. at risk = top-two gap <= 2x the two sides' disagreement on")
    print("   that window (the only way a max-pool argmax can change). The")
    print("   1e-6 / 1e-5 columns count gaps below that fraction of the map's")
    print("   max: context for how close this draw is, not the test.")
    for rec, conv, idx in zip(pool_recs, POOL_CONVS, POOL_SRC, strict=True):
        c6, c5 = rec["counts"]
        print(f"  pool after conv {conv:<3} (features.{idx:<3}) map max "
              f"{rec['mmax']:>8.4g}  windows {rec['valid']:>8d}  exact ties "
              f"{rec['exact']:>3d}  <=1e-6 {c6:>7d}  <=1e-5 {c5:>7d}  "
              f"at risk {rec['risk']:>3d}  argmax differs {rec['mismatch']:>2d}")
        for w in rec["windows"][:LIST_AT_RISK]:
            _print_window(w, "at risk")
        rest = rec["windows"][LIST_AT_RISK:]
        for w in rest:
            if w["differs"]:
                _print_window(w, "at risk")
        quiet = sum(not w["differs"] for w in rest)
        if quiet:
            print(f"     ... and {quiet} more at risk (same argmax on both "
                  f"sides at this draw)")

    print(f"\n-- ReLU census, {tag}: both sides' pre-ReLU conv outputs. The")
    print("   backward mask is x > 0 on both sides, so the masks can differ")
    print("   only when the sides land on opposite sides of zero. at risk =")
    print("   |torch| <= |torch - port|; a flipped mask moves one whole dy")
    print("   entry, and with it a slab of that output channel's weight grad.")
    for i, rec in enumerate(relu_recs):
        print(f"  relu after conv {i:<2} (features.{CONVS[i]:<3}) |a| max "
              f"{rec['scale']:>8.4g}  min |a| {rec['min_abs']:>8.4g}  "
              f"at risk {rec['risk']:>3d}  mask differs {rec['mask']:>2d}")
        for e in rec["entries"][:LIST_AT_RISK]:
            b, i2, j2, ch = e["at"]
            print(f"     at risk b{b} pos {i2},{j2} ch {ch}: torch {e['t']:.9g}"
                  f" port {e['p']:.9g} |d| {e['d']:.3g}"
                  f"{'  MASK DIFFERS' if e['differs'] else ''}")
        rest = rec["entries"][LIST_AT_RISK:]
        for e in rest:
            if e["differs"]:
                b, i2, j2, ch = e["at"]
                print(f"     at risk b{b} pos {i2},{j2} ch {ch}: torch "
                      f"{e['t']:.9g} port {e['p']:.9g} |d| {e['d']:.3g}"
                      f"  MASK DIFFERS")
        quiet = sum(not e["differs"] for e in rest)
        if quiet:
            print(f"     ... and {quiet} more at risk (same mask on both sides "
                  f"at this draw)")

    pool_risk = sum(r["risk"] for r in pool_recs)
    pool_mis = sum(r["mismatch"] for r in pool_recs)
    relu_risk = sum(r["risk"] for r in relu_recs)
    relu_mis = sum(r["mask"] for r in relu_recs)
    if pool_risk or relu_risk:
        print(f"  undecidable at this draw: {pool_risk} pooling window(s) at "
              f"risk ({pool_mis} argmax differ) and {relu_risk} pre-ReLU "
              f"activation(s) at risk ({relu_mis} mask differ). A relative-error")
        print("  bar cannot gate a quantity that jumps when two floats tie or "
              "straddle zero.")
    else:
        print(f"  decidable: 0 pooling windows at risk ({pool_mis} argmax "
              f"differ) and 0 pre-ReLU activations at risk ({relu_mis} mask "
              f"differ); no entry's gradient can land elsewhere.")
        near = [w for rec in pool_recs for w in rec["near"]]
        if near:
            print(f"  {len(near)} window(s) fall inside the 1e-6 column but "
                  f"exceed twice the\n  disagreement measured on them, so "
                  f"their ordering cannot flip:")
            for w in near[:LIST_AT_RISK]:
                _print_window(w, "near,  not at risk")
            if len(near) > LIST_AT_RISK:
                print(f"     ... and {len(near) - LIST_AT_RISK} more")


def side_compare(port_path, torch_path):
    p = np.load(port_path)
    t = np.load(torch_path)
    first = CASES[0][1]
    verdict = Rows("verdict")

    print("-- identical weights")
    keys = [f"keras_features.{i}.{w}"
            for i in CONVS for w in ("weight", "bias")]
    same = [k for k in keys
            if np.array_equal(np.asarray(t[k]),
                              np.asarray(p[f"{first}:p0_" + k[6:]]))]
    verdict.claim("both h5 loaders give the same 26 tensors",
                  len(same) == len(keys),
                  f"  {len(same)}/{len(keys)} bit-identical")

    summaries = []
    for size, tag in CASES:
        pool_recs = [pool_census(p[f"{tag}:conv{i}_y"], t[f"{tag}:conv{i}_y"])
                     for i in POOL_CONVS]
        relu_recs = [relu_census(p[f"{tag}:conv{i}_y"], t[f"{tag}:conv{i}_y"])
                     for i in range(len(CONVS))]
        pool_risk = sum(r["risk"] for r in pool_recs)
        pool_mis = sum(r["mismatch"] for r in pool_recs)
        relu_risk = sum(r["risk"] for r in relu_recs)
        relu_mis = sum(r["mask"] for r in relu_recs)
        decidable = pool_risk + relu_risk == 0
        rows = verdict if decidable else Rows(tag, counted=False)
        head = ("upstream STASCANNet, verbatim" if size == MAIN_SIZE
                else "upstream features + head rebuilt at the produced fan-in")
        state = ("decidable" if decidable else
                 f"WITNESS -- undecidable at this draw ({pool_risk} pooling "
                 f"window(s) and {relu_risk} pre-ReLU activation(s) at risk)")
        print(f"\n=== case {tag}: {head} -- {state} ===")

        fpre = f"{tag}:floor_"
        floors = {k[len(fpre):]: float(t[k]) for k in t.files
                  if k.startswith(fpre)}
        print(f"\n-- forward: {tag}, batch {N}, {N_CLASS} classes, "
              f"Keras kernels")
        rows.add("logits", p[f"{tag}:logits"], t[f"{tag}:logits"],
                 floors["logits"])
        rows.add("cross-entropy loss", p[f"{tag}:loss"], t[f"{tag}:loss"],
                 floors["loss"])

        names = sorted(k[len(tag) + 1 + 3:]
                       for k in p.files if k.startswith(f"{tag}:p1_"))
        conv_w = [f"features.{i}.weight" for i in CONVS]
        conv_b = [f"features.{i}.bias" for i in CONVS]
        pre = f"{tag}:"
        print(f"\n-- gradients ({len(names)} tensors), then SGD momentum and "
              f"the parameters after one step\n")
        rows.group("grad conv kernels",
                   {k: p[pre + "g_" + k] for k in conv_w},
                   {k: t[pre + "g_" + k] for k in conv_w},
                   {k: floors["g_" + k] for k in conv_w}, conv_w)
        rows.group("grad conv biases",
                   {k: p[pre + "g_" + k] for k in conv_b},
                   {k: t[pre + "g_" + k] for k in conv_b},
                   {k: floors["g_" + k] for k in conv_b}, conv_b)
        rows.group("grad classifier",
                   {k: p[pre + "g_" + k] for k in CLAIM},
                   {k: t[pre + "g_" + k] for k in CLAIM},
                   {k: floors["g_" + k] for k in CLAIM}, list(CLAIM))
        rows.group("SGD momentum (t=1)",
                   {k: p[pre + "mo_" + k] for k in names},
                   {k: t[pre + "mo_" + k] for k in names},
                   {k: floors["mo_" + k] for k in names}, names)
        rows.group("parameters after step",
                   {k: p[pre + "p1_" + k] for k in names},
                   {k: t[pre + "p1_" + k] for k in names},
                   {k: floors["p1_" + k] for k in names}, names)

        print_census(tag, pool_recs, relu_recs)
        summaries.append((tag, decidable, pool_risk, pool_mis, relu_risk,
                          relu_mis, rows))

    print("\n== case decisions")
    for tag, decidable, pool_risk, pool_mis, relu_risk, relu_mis, rows in summaries:
        if decidable:
            print(f"  {tag:<8} DECIDABLE  {rows.n} rows counted, "
                  f"{rows.bad} failed, worst {rows.worst:.3g}x its bar")
        else:
            print(f"  {tag:<8} WITNESS    undecidable ({pool_risk} pooling "
                  f"windows at risk / {pool_mis} argmax differ, {relu_risk} "
                  f"pre-ReLU activations at risk / {relu_mis} mask differ); "
                  f"{rows.n} rows printed, {rows.bad} over their bar, worst "
                  f"{rows.worst:.3g}x -- not counted")

    if not any(d for _, d, _, _, _, _, _ in summaries):
        print("\nNO DECIDABLE CASE -- verdict withheld (a case with no window "
              "or activation at risk is needed)")
        return 1

    print(f"\n{verdict.n} counted rows, {verdict.bad} failed")
    witness = [(tag, rows) for tag, d, _, _, _, _, rows in summaries if not d]
    note = ""
    if witness:
        note = ("   (decidable: "
                + ", ".join(tag for _, d, _, _, _, _, _ in summaries if d)
                + "; witness " + ", ".join(f"{tag} {rows.worst:.3g}x"
                                           for tag, rows in witness)
                + ", not counted)")
    print(f"\nWORST OVERALL {verdict.worst:.3g}x its bar  "
          f"{'PASS' if not verdict.bad else 'FAIL'}{note}")
    return 0 if not verdict.bad else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", choices=("port", "torch", "compare"),
                    required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--in", dest="inp")
    ap.add_argument("--b", help="the torch side's npz, for --side compare")
    args = ap.parse_args()
    if args.side == "port":
        side_port(args.out)
        return 0
    if args.side == "torch":
        if not args.inp:
            raise SystemExit("--in is the port side's npz")
        side_torch(args.out, args.inp)
        return 0
    if not args.b:
        raise SystemExit("--b is the torch side's npz")
    return side_compare(args.out, args.b)


if __name__ == "__main__":
    raise SystemExit(main())
