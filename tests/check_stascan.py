"""stascan_net's acceptance test: logits, loss and every gradient against an
independent float64 numpy reference.

The reference is written from ``algorithms/packages/stascan/STASCAN/STASCAN/
model.py``, not from the port: thirteen biased 3x3 convolutions (pad 1, stride
1), ReLU, 2x2/2 max pool after the 2nd, 4th, 7th, 10th and 13th, then
``Flatten`` (channel-major: ``c*49 + h*7 + w``), ``Linear(512*7*7, 256)``,
ReLU, inverted ``Dropout(0.5)``, ``Linear(256, n_class)``, and
``nn.CrossEntropyLoss()`` (mean over rows). Its backward is derived by hand
from those formulae -- a conv's dW from the same padded patches the forward
read, dX by scattering each tap's dY -- and it shares no code with
``stascan_net.py``. The forward is a stack of matmuls per tap, which BLAS does
in float64 at 224 in seconds.

Four witnesses, because each catches something the others cannot:

* the *same* reference evaluated in float32 measures the floor each bar is set
  from (32x that floor, never below 2e-6). The bar is fixed before the GPU
  result is looked at.
* central differences of the reference's forward in float64, taken along three
  directions: the whole parameter vector along its own gradient, the first
  conv's weights, and the first linear's weights. These know nothing about the
  analytic backward, so it is the only witness on the *formulas*; the other
  three only compare two evaluations of them. The FD's own step-size residual
  (h against h/2) sets its floor, which is a measured quantity here rather
  than the usual 1e-6 -- a 15M-parameter loss's round-off divided by 2h is not
  negligible.
* the flatten permutation is proved twice: in numpy (the position-major vector
  read through the inverse of the weight-column permutation is *exactly*
  torch's channel-major vector), and on the device (the pool's feature buffer,
  read back in both orientations, matches the reference in both). The logits
  the unpermuted order would give are printed, so the check cannot be vacuous.
  At 32x32 the feature map is 1x1 and the permutation is the identity, which
  the small case says out loud; the 64x64 case is where it is a real 2048-long
  reordering.
* dropout: the mask the model applied is read back and must be the
  host-drawn Bernoulli mask scaled by 1/(1-p) -- the inverted convention --
  the logits must match a reference applying that same mask, eval must match a
  reference with no mask at all, and the two must differ.

Two traps that produce a hang or a silent truncation rather than a wrong
number get their own rows: ``act``/``actg``/``mul``/``bias`` carry a grid
stride in a uniform field, and a dispatch without it loops forever instead of
failing validation, so every such dispatch the port makes is audited from the
uniform; and the pools, the ReLU and SGD are driven at sizes one 65,535-workgroup
round cannot cover, compared exactly, because a sweep that stops early leaves
the buffer's original zeros behind.

Shapes. The gradient check runs at 32x32 with a batch of 2: five pools land on
1x1, so the classifier's fan-in is 512 instead of 25088 and the whole
forward+backward is a hundredth of the arithmetic, while every layout decision
(NHWC conv, position-major flatten, the (K, Cout) weight operand) is the same
code. A 64x64 case (2x2 map) checks the permutation and its backward, a
short-batch case checks the golden run's 26-of-32 rows, one 224x224 forward
checks the real shape, and one step at batch 32 checks that the golden run's
buffers exist at all -- and, when h5py is importable, one 224 forward with the
actual Keras VGG16 file the golden run loads, for the real dynamic range.

No wall-clock is measured anywhere: the machine is shared, so a timing here
would be noise. A cost claim below is a flop count, not seconds.
"""
import os
import sys
from pathlib import Path
from typing import ClassVar

import numpy as np

from statools.kernels.core import Device, U, fbits
from statools.kernels.stascan_net import (
    CHANNELS,
    CONV_INDEX,
    HIDDEN,
    POOL_AFTER,
    StascanNet,
    keras_conv_weights,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests import SKIP


# The checkpoint lives outside the repo, in the .statools tree the toolchain
# also looks for beside the checkout (config/toolchain.mjs). Point
# STASCAN_WEIGHTS elsewhere if yours is not there; absent, the case is skipped
# rather than compared against nothing.
def _default_weights():
    """The first ``.statools/cache`` beside any parent of this checkout, or ''."""
    for up in Path(__file__).resolve().parents:
        cand = (up / ".statools" / "cache"
                / "vgg16_weights_tf_dim_ordering_tf_kernels_notop.h5")
        if cand.is_file():
            return str(cand)
    return ""


KERAS_H5 = os.environ.get("STASCAN_WEIGHTS") or _default_weights()


# ---------------------------------------------------------------- reference
def conv3(a, w, b):
    """Biased 3x3 conv, pad 1, stride 1, channels last; ``a`` is (n,h,w,cin)."""
    n, h, wd, cin = a.shape
    cout = w.shape[0]
    ap = np.pad(a, ((0, 0), (1, 1), (1, 1), (0, 0)))
    out = np.zeros((n, h, wd, cout), a.dtype)
    for i in range(3):
        for j in range(3):
            patch = ap[:, i:i + h, j:j + wd, :].reshape(-1, cin)
            out += (patch @ w[:, :, i, j].T).reshape(n, h, wd, cout)
    return out + b


def pool2(a):
    """2x2/2 max over channels-last, in (top-left, top-right, bottom-left,
    bottom-right) order -- the order maxpool_back ties go to."""
    n, h, w, c = a.shape
    blocks = a.reshape(n, h // 2, 2, w // 2, 2, c).transpose(0, 1, 3, 2, 4, 5)
    return blocks.reshape(n, h // 2, w // 2, 4, c).max(axis=3)


def pool2_back(a, dy):
    """Route each dY entry to the first maximum of its window, zeros elsewhere."""
    n, h, w, c = a.shape
    oh, ow = h // 2, w // 2
    blocks = a.reshape(n, oh, 2, ow, 2, c).transpose(0, 1, 3, 2, 4, 5)
    flat = blocks.reshape(n, oh, ow, 4, c)
    idx = flat.argmax(axis=3)                       # first occurrence
    g = np.zeros_like(flat)
    np.put_along_axis(g, idx[:, :, :, None, :], dy.reshape(n, oh, ow, 1, c),
                      axis=3)
    return g.reshape(n, oh, ow, 2, 2, c).transpose(
        0, 1, 3, 2, 4, 5).reshape(n, h, w, c)


def conv3_back(a, w, dy):
    """dX, dW and dbias of ``conv3`` from dY, by the same tap decomposition."""
    n, h, wd, cin = a.shape
    cout = w.shape[0]
    ap = np.pad(a, ((0, 0), (1, 1), (1, 1), (0, 0)))
    dp = np.zeros((n, h + 2, wd + 2, cin), a.dtype)
    dw = np.zeros_like(w)
    dyf = dy.reshape(-1, cout)
    for i in range(3):
        for j in range(3):
            patch = ap[:, i:i + h, j:j + wd, :].reshape(-1, cin)
            dw[:, :, i, j] = dyf.T @ patch
            dp[:, i:i + h, j:j + wd, :] += (
                dyf @ w[:, :, i, j]).reshape(n, h, wd, cin)
    return dp[:, 1:1 + h, 1:1 + wd, :], dw, dyf.sum(axis=0)


def reference(x, labels, W, mask=None, p_drop=0.5, train=True, need_grads=True):
    """The torch port's model, in whatever dtype ``x`` and ``W`` carry.

    ``mask`` is Bernoulli(1-p) as ``nn.Dropout`` draws it; the reference
    applies ``x * mask / (1-p)`` and nothing in eval.
    """
    n = x.shape[0]
    ops, saved = [], {}
    a = x
    for li, idx in enumerate(CONV_INDEX):
        ops.append(("c", li))
        saved[("c", li)] = a
        pre = conv3(a, W[f"features.{idx}.weight"],
                    W[f"features.{idx}.bias"])
        saved[("pre", li)] = pre
        a = np.maximum(pre, 0.0)
        if li in POOL_AFTER:
            ops.append(("p", li))
            saved[("p", li)] = a
            a = pool2(a)
    feat = a
    fh, fw = feat.shape[1], feat.shape[2]

    # nn.Flatten: channel-major, c*H*W + h*W + w
    v = feat.transpose(0, 3, 1, 2).reshape(n, -1)
    h1 = v @ W["classifier.1.weight"].T + W["classifier.1.bias"]
    r1 = np.maximum(h1, 0.0)
    d = r1 * (mask / (1.0 - p_drop)) if train else r1
    logits = d @ W["classifier.4.weight"].T + W["classifier.4.bias"]
    mx = logits.max(axis=1, keepdims=True)
    ex = np.exp(logits - mx)
    se = ex.sum(axis=1, keepdims=True)
    loss = float(np.mean(np.log(se)[:, 0] + mx[:, 0]
                         - logits[np.arange(n), labels]))
    out = {"feat_pos": feat.reshape(n, -1), "feat_torch": v,
           "feat_nhwc": feat, "logits": logits, "loss": loss,
           "h1": h1, "drop": d}
    if not need_grads:
        return out

    grads = {}
    dl = ex / se
    dl[np.arange(n), labels] -= 1.0
    dl /= n
    grads["classifier.4.weight"] = dl.T @ d
    grads["classifier.4.bias"] = dl.sum(axis=0)
    dd = dl @ W["classifier.4.weight"]
    if train:
        dd = dd * (mask / (1.0 - p_drop))
    dh1 = dd * (h1 > 0.0)
    grads["classifier.1.weight"] = dh1.T @ v
    grads["classifier.1.bias"] = dh1.sum(axis=0)
    dv = dh1 @ W["classifier.1.weight"]
    dfeat = dv.reshape(n, 512, fh, fw).transpose(0, 2, 3, 1)
    out["dv_torch"] = dv
    out["dfeat"] = dfeat

    d = dfeat
    for op in reversed(ops):
        if op[0] == "p":
            d = pool2_back(saved[op], d)
            continue
        li = op[1]
        d = d * (saved[("pre", li)] > 0.0)
        da, dw, db = conv3_back(saved[op],
                                W[f"features.{CONV_INDEX[li]}.weight"], d)
        grads[f"features.{CONV_INDEX[li]}.weight"] = dw
        grads[f"features.{CONV_INDEX[li]}.bias"] = db
        d = da
    out["grads"] = grads
    return out


# ------------------------------------------------------------------- helpers
def make_weights(rng, n_class, size):
    """He-scaled random weights so a thirteen-layer stack keeps its scale, and
    the classifier's fan-in for this spatial size."""
    W = {}
    for i, idx in enumerate(CONV_INDEX):
        cin, cout = CHANNELS[i]
        s = np.sqrt(2.0 / (cin * 9))
        W[f"features.{idx}.weight"] = rng.normal(
            0, s, (cout, cin, 3, 3)).astype(np.float32)
        W[f"features.{idx}.bias"] = (0.1 * rng.normal(size=cout)).astype(np.float32)
    side = size // 32
    F = 512 * side * side
    W["classifier.1.weight"] = rng.normal(
        0, np.sqrt(2.0 / F), (HIDDEN, F)).astype(np.float32)
    W["classifier.1.bias"] = np.zeros(HIDDEN, np.float32)
    W["classifier.4.weight"] = rng.normal(
        0, np.sqrt(2.0 / HIDDEN), (n_class, HIDDEN)).astype(np.float32)
    W["classifier.4.bias"] = np.zeros(n_class, np.float32)
    return W


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def relerr(a, b):
    """Relative Frobenius error; the one measure used throughout."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    s = np.linalg.norm(b)
    d = np.linalg.norm(a - b)
    return d / s if s > 0 else d


def bar_for(floor):
    """32x the measured float32 floor, never below 2e-6."""
    return max(32.0 * floor, 2e-6)


class Rows:
    def __init__(self):
        self.worst = 0.0

    def add(self, label, got, want, floor_ref, note=""):
        d = relerr(got, want)
        floor = relerr(floor_ref, want)
        bar = bar_for(floor)
        self.worst = max(self.worst, d / bar)
        print(f"  {label:<30} {d:9.2e}  floor {floor:8.1e}  bar {bar:8.1e}  "
              f"{'ok' if d < bar else 'FAIL'}{note}", flush=True)
        return d

    def claim(self, label, ok, note=""):
        self.worst = max(self.worst, 0.0 if ok else 1e9)
        print(f"  {label:<30} {'ok' if ok else 'FAIL'}{note}", flush=True)


class StrideAudit:
    """Record the grid-stride field of every act/actg/mul/bias dispatch.

    A zero stride is not a value error. Those kernels do ``i = i + p.c``, so a
    zero never reaches the bound: the queue stops instead of validating, which
    reads as a slow kernel rather than a wrong one, and no comparison of the
    output can catch it. Auditing the uniform is therefore the only way a
    check can see the mistake -- and it is the mistake to watch for, because
    dropping the field is a one-character edit.
    """

    SLOT: ClassVar[dict] = {"act": 2, "actg": 2, "mul": 1, "bias": 2, "bias_relu": 2}

    def __init__(self, dev):
        self.dev, self.seen, self.bad = dev, [], []

    def __enter__(self):
        self.real = self.dev.dispatch

        def spy(cp, name, bufs, uni, groups, scope=None):
            slot = self.SLOT.get(name)
            if slot is not None:
                self.seen.append(name)
                if int(uni[slot]) == 0:
                    self.bad.append(name)
            self.real(cp, name, bufs, uni, groups, scope=scope)

        self.dev.dispatch = spy
        return self

    def __exit__(self, *exc):
        self.dev.dispatch = self.real


def upload_and_forward(dev, size, n, n_class, seed, train=True):
    """A model at ``size`` carrying ``make_weights``; the numpy dict is the
    truth both sides read, so a wrong upload mapping cannot hide."""
    W = make_weights(np.random.RandomState(seed), n_class, size)
    x = np.random.RandomState(seed + 1).uniform(
        0.0, 1.0, (n, size, size, 3)).astype(np.float32)
    y = np.random.RandomState(seed + 2).randint(0, n_class, n)
    mask = (np.random.RandomState(seed + 3).random_sample((n, HIDDEN)) < 0.5)
    model = StascanNet(n_class, batch=n, size=size, seed=seed, dev=dev)
    model.load_state_dict(W)
    model.set_input(x)
    model.train = train
    return model, W, x, y, mask.astype(np.float32)


# --------------------------------------------------------------- the checks
def small_case(dev, n=2, size=32, n_class=4, seed=3):
    """Forward, loss, every gradient, dropout, eval and one SGD step."""
    rows = Rows()
    model, W, x, y, mask = upload_and_forward(dev, size, n, n_class, seed)
    F = model.F
    print(f"\n{size}x{size}, batch {n}, {n_class} classes, flatten width {F}, "
          f"dropout mask {int(mask.sum())}/{mask.size} kept")

    W64 = {k: v.astype(np.float64) for k, v in W.items()}
    x64 = x.astype(np.float64)
    want = reference(x64, y, W64, mask, train=True)
    floor = reference(x.astype(np.float32), y,
                      {k: v.astype(np.float32) for k, v in W.items()},
                      mask.astype(np.float32), train=True)

    # ---- forward. The mask is the check's own, so both sides see the same.
    # The audit wraps it because a missing grid stride hangs rather than errors.
    audit = StrideAudit(dev)
    with audit:
        model.forward(mask)
        got_logits = model.logits()
        got_loss = model.loss(y)
    got_feat = dev.read("pool4", (n, F), model.b)

    print("\nforward (train, fixed dropout mask)")
    rows.add("features position-major", got_feat, want["feat_pos"],
             floor["feat_pos"])
    rows.add("logits", got_logits, want["logits"], floor["logits"])
    rows.add("loss", got_loss, want["loss"], floor["loss"])
    print(f"  {'':<30} wgpu {got_loss:.8f}   ref {want['loss']:.8f}")

    # ---- gradients
    with audit:
        model.backward()
    got = model.grads()
    captured = StascanNet(n_class, batch=n, size=size, seed=seed, dev=dev,
                          capture_preactivations=True)
    captured.load_state_dict(W)
    captured.set_input(x)
    captured.forward(mask)
    rows.claim("fused ReLU logits", np.array_equal(captured.logits(), got_logits))
    captured.loss(y)
    captured.backward()
    original = captured.grads()
    rows.claim("fused ReLU gradients", all(np.array_equal(got[k], original[k]) for k in got))
    rows.claim("no retained preactivations", all(f"c{i}_y" not in model.b for i in range(13)))
    del original, captured
    rows.add("d features (position-major)", dev.read("dfeat", (n, F), model.b),
             want["dfeat"].reshape(n, -1), floor["dfeat"].reshape(n, -1))
    print("\nstrided dispatches (act/actg/mul/bias)")
    rows.claim("every one carries a stride", not audit.bad,
               f"  {len(audit.seen)} dispatches, 0 zero strides"
               if not audit.bad else f"  ZERO STRIDE: {audit.bad}")
    print("\nparameter gradients (Frobenius, per tensor)")
    named = ("features.0.weight", "features.0.bias",
             "features.12.weight", "features.12.bias",
             "features.28.weight", "features.28.bias",
             "classifier.1.weight", "classifier.1.bias",
             "classifier.4.weight", "classifier.4.bias")
    worst_all, worst_name = 0.0, ""
    for k in named:
        rows.add(k.replace("features.", "conv ").replace("classifier.", "fc "),
                 got[k], want["grads"][k], floor["grads"][k])
    for k in got:
        d = relerr(got[k], want["grads"][k])
        b = bar_for(relerr(floor["grads"][k], want["grads"][k]))
        if d / b > worst_all:
            worst_all, worst_name = d / b, k
        rows.worst = max(rows.worst, d / b)
    print(f"  {'all 30 parameter tensors':<30} worst {worst_all:.2f}x its bar "
          f"({worst_name})")

    # ---- the flatten permutation is the identity at a 1x1 feature map, so
    # this shape cannot test it; the 64x64 case below is where it is not.
    print("\nflatten permutation")
    ident = np.array_equal(model.perm, np.arange(F))
    print(f"  {F}-long vector, perm is the identity: {ident}"
          "  (a 1x1 feature map; perm_case checks the real thing)")

    # ---- dropout: the buffer, the train/eval split
    print("\ndropout")
    got_mask = dev.read("mask", (n, HIDDEN), model.b)
    scaled = (mask / (1.0 - model.p_drop)).astype(np.float32)
    vals = np.unique(got_mask)
    rows.claim("mask buffer = mask/(1-p)", np.array_equal(got_mask, scaled),
               f"  values {vals.tolist()}")
    model.train = False
    model.forward()
    got_eval = model.logits()
    rows.add("logits, eval (no dropout)", got_eval,
             reference(x64, y, W64, train=False)["logits"],
             reference(x.astype(np.float32), y,
                       {k: v.astype(np.float32) for k, v in W.items()},
                       train=False)["logits"])
    train_eval = relerr(got_logits, got_eval)
    rows.claim("train differs from eval", train_eval > 1e-2,
               f"  by {train_eval:.2e} relative")
    model.train = True

    # ---- one SGD step: momentum first (sensitive), then the parameter value
    lr = model.lr
    model.step()
    got_m = model.momentum()
    got_w = model.state_dict()
    print(f"\nSGD (lr={lr}, momentum={model.mu}) after one step")
    worst_m, mname = 0.0, ""
    for k in got_m:
        d = relerr(got_m[k], want["grads"][k])
        b = bar_for(relerr(floor["grads"][k], want["grads"][k]))
        if d / b > worst_m:
            worst_m, mname = d / b, k
        rows.worst = max(rows.worst, d / b)
    print(f"  {'momentum buffer = gradient':<30} worst {worst_m:.2f}x its bar "
          f"({mname})")
    worst_w, wname = 0.0, ""
    for k in got_w:
        ref = W64[k] - lr * want["grads"][k]
        # the formula in float32: w and the update differ by ~1e3, so this row
        # is a plumbing test, not a precision test (printed ratio below)
        alt = (W[k].astype(np.float32)
               - np.float32(lr) * floor["grads"][k].astype(np.float32))
        d = relerr(got_w[k], ref)
        b = bar_for(relerr(alt, ref))
        if d / b > worst_w:
            worst_w, wname = d / b, k
        rows.worst = max(rows.worst, d / b)
    print(f"  {'parameter after step':<30} worst {worst_w:.2f}x its bar "
          f"({wname}); |lr*g|/|w| on conv 1 is "
          f"{float(np.linalg.norm(lr * want['grads']['features.0.weight']) / np.linalg.norm(W64['features.0.weight'])):.1e}"
          f", so this row is a plumbing test, not a precision test")

    # ---- the model's own prerequisites
    print("\nprerequisites")
    try:
        StascanNet(n_class, size=33, dev=dev)
        refused = False
    except ValueError:
        refused = True
    rows.claim("odd side 33 is refused", refused,
               "  (five 2x2 pools cannot halve it)")

    rows.worst = max(rows.worst, fd_witness(W64, x64, y, mask))
    return rows.worst


def perm_case(dev, n=2, size=64, n_class=4, seed=31):
    """The flatten permutation, where it is not the identity.

    Five pools take 64 to a 2x2 feature map, so "channel-major" and
    "position-major" are two genuinely different 2048-long vectors: the
    smallest spatial size at which the first trap exists at all. Both orders
    are compared with the reference, the size of the mistake the unpermuted
    order would make is printed, and the backward is checked where the
    permutation lives -- the first linear's columns and the gradient flowing
    back through them.
    """
    rows = Rows()
    model, W, x, y, mask = upload_and_forward(dev, size, n, n_class, seed)
    F = model.F
    print(f"\n{size}x{size}: the flatten permutation where it matters "
          f"({F} = 512*2*2, perm is not the identity)")
    W64 = {k: v.astype(np.float64) for k, v in W.items()}
    x64 = x.astype(np.float64)
    want = reference(x64, y, W64, mask, train=True)
    floor = reference(x, y, {k: v.astype(np.float32) for k, v in W.items()},
                      mask, train=True)
    model.forward(mask)
    got_logits = model.logits()
    model.loss(y)
    got_feat = dev.read("pool4", (n, F), model.b)

    rows.add("features position-major", got_feat, want["feat_pos"],
             floor["feat_pos"])
    # invperm maps a torch index to its position-major slot, so reading the
    # device vector through it is torch's Flatten of the same feature map
    rows.add("features[invperm] = torch order",
             got_feat[:, model.invperm], want["feat_torch"],
             floor["feat_torch"])
    rows.add("logits", got_logits, want["logits"], floor["logits"])
    rows.claim("numpy: u[invperm] == torch order",
               np.array_equal(want["feat_pos"][:, model.invperm],
                              want["feat_torch"]), "  (exact)")
    rows.claim("perm is not the identity",
               not np.array_equal(model.perm, np.arange(F)), "")

    # what the unpermuted order would give through the same classifier
    h1 = want["feat_pos"] @ W64["classifier.1.weight"].T \
        + W64["classifier.1.bias"]
    r1 = np.maximum(h1, 0.0) * (mask / (1.0 - model.p_drop))
    wrong = r1 @ W64["classifier.4.weight"].T + W64["classifier.4.bias"]
    gap = relerr(wrong, want["logits"])
    rows.claim("unpermuted logits would differ", gap > 1e-2,
               f"  by {gap:.2e} relative")

    # the backward: fc1's dW is where the permutation lives, and the gradient
    # that flows back to dfeat must come out position-major again
    model.backward()
    got = model.grads()
    for k in ("features.0.weight", "classifier.1.weight"):
        rows.add(f"d {k}", got[k], want["grads"][k], floor["grads"][k])
    rows.add("d features (position-major)",
             dev.read("dfeat", (n, F), model.b),
             want["dfeat"].reshape(n, -1), floor["dfeat"].reshape(n, -1))
    return rows.worst


def loop_case(dev, size=32, n_class=4, seed=41):
    """The last short batch and the epoch loop.

    The golden run is 346 spots at batch 32: ten full batches and one with 26
    rows. Buffers are sized once for ``batch`` and the dispatches take the
    current row count, so a shorter batch must produce exactly what a model
    built for that size produces -- checked here against the reference, not
    against its own full-batch result. Then ``fit`` over two epochs whose
    second batch is short, with a validation loader, checking the history a
    ``_fit``-shaped caller reads.
    """
    rows = Rows()
    B, n = 4, 2
    W = make_weights(np.random.RandomState(seed), n_class, size)
    rng = np.random.RandomState(seed + 1)
    x_big = rng.uniform(0.0, 1.0, (B, size, size, 3)).astype(np.float32)
    x_small = np.ascontiguousarray(x_big[:n])
    y_big = np.random.RandomState(seed + 2).randint(0, n_class, B)
    mask = (np.random.RandomState(seed + 3).random_sample((n, HIDDEN)) < 0.5)
    model = StascanNet(n_class, batch=B, size=size, seed=seed, dev=dev)
    model.load_state_dict(W)
    print(f"\nlast batch: {n} rows in a batch-{B} model")

    model.set_input(x_small)
    model.forward(mask.astype(np.float32))
    got_logits = model.logits()
    got_loss = model.loss(y_big[:n])
    model.backward()
    got = model.grads()
    W64 = {k: v.astype(np.float64) for k, v in W.items()}
    want = reference(x_small.astype(np.float64), y_big[:n], W64,
                     mask.astype(np.float32))
    floor = reference(x_small, y_big[:n],
                      {k: v.astype(np.float32) for k, v in W.items()},
                      mask.astype(np.float32))
    rows.add("logits", got_logits, want["logits"], floor["logits"])
    rows.add("loss", got_loss, want["loss"], floor["loss"])
    rows.add("d conv 28 weight", got["features.28.weight"],
             want["grads"]["features.28.weight"],
             floor["grads"]["features.28.weight"])
    rows.add("d fc 4 weight", got["classifier.4.weight"],
             want["grads"]["classifier.4.weight"],
             floor["grads"]["classifier.4.weight"])

    # Re-run the same batch and dropout mask without differentiating pixels.
    model.forward(mask.astype(np.float32))
    model.loss(y_big[:n])
    model.backward(input_grad=False)
    fast = model.grads()
    rows.claim("all parameter gradients match without RGB gradients",
               got.keys() == fast.keys() and
               all(np.array_equal(got[k], fast[k]) for k in got), "  (exact)")

    # a forward whose gradient dirtied the buffers must not leave state that
    # the next batch reads: predict() runs in eval mode on its own input
    probs = model.predict(x_small)
    ref_eval = softmax(reference(x_small.astype(np.float64), y_big[:n], W64,
                                 train=False)["logits"])
    rows.add("predict (softmax, eval)", probs, ref_eval,
             softmax(reference(x_small, y_big[:n],
                               {k: v.astype(np.float32) for k, v in W.items()},
                               train=False)["logits"]))
    sums = np.abs(probs.sum(1) - 1.0).max()
    rows.claim("predict rows sum to 1", sums < 1e-6, f"  (max {sums:.1e})")

    # the loop itself: drawn masks, a short second batch, a validation loader
    kept = float(model._draw_mask().mean())
    rows.claim("drawn mask keeps ~1-p", abs(kept - (1 - model.p_drop)) < 0.1,
               f"  ({kept:.3f} of {B * HIDDEN} draws, p=0.5)")
    batches = [(x_big, y_big), (x_small, y_big[:n])]
    hist = model.fit(batches, epochs=2, val=[(x_small, y_big[:n])])
    ok = (len(hist["loss"]) == 2 and len(hist["accuracy"]) == 2
          and len(hist["val_loss"]) == 2
          and all(np.isfinite(v) for v in hist["loss"] + hist["accuracy"])
          and all(0.0 <= v <= 1.0 for v in hist["accuracy"]))
    rows.claim("fit: 2 epochs, 6 batches", ok,
               f"  loss {[round(v, 4) for v in hist['loss']]}, "
               f"acc {[round(v, 3) for v in hist['accuracy']]}")
    return rows.worst


def fd_along(keys, base, step, shapes, x64, y, W64, mask, p_drop, hh):
    """(L(theta+hv) - L(theta-hv)) / 2h for a flat direction over ``keys``."""
    wp, wm, o = dict(W64), dict(W64), 0
    for k in keys:
        n = int(np.prod(shapes[k]))
        wp[k] = (base[o:o + n] + hh * step[o:o + n]).reshape(shapes[k])
        wm[k] = (base[o:o + n] - hh * step[o:o + n]).reshape(shapes[k])
        o += n
    lp = reference(x64, y, wp, mask, p_drop, need_grads=False)["loss"]
    lm = reference(x64, y, wm, mask, p_drop, need_grads=False)["loss"]
    return (lp - lm) / (2.0 * hh)


def fd_witness(W64, x64, y, mask, p_drop=0.5, h=1e-5):
    """Central differences of the reference forward, in float64, along the
    analytic gradient of one block at a time.

    The direction is ``g_block/||g_block||``: then the directional derivative
    *is* ``||g_block||``, so a wrong sign, scale or ordering in the analytic
    gradient cannot cancel. Three blocks: everything, the first conv (which
    sees the input) and the first linear (where the flatten permutation
    lives). The floor is the h-against-h/2 residual of the difference itself
    -- the truncation and the reference's own round-off, both of which divide
    by 2h and are not negligible for a loss of this size.
    """
    print("\nfinite differences (float64, direction = the analytic gradient)")
    out = reference(x64, y, W64, mask, p_drop)
    g = out["grads"]
    blocks = [("all parameters", list(W64)),
              ("conv 1 weights", ["features.0.weight"]),
              ("fc1 weights", ["classifier.1.weight"])]
    worst = 0.0
    for name, keys in blocks:
        shapes = {k: W64[k].shape for k in keys}
        base = np.concatenate([W64[k].ravel() for k in keys])
        gv = np.concatenate([g[k].ravel() for k in keys])
        step = gv / np.linalg.norm(gv)
        an = float(gv @ step)
        f1 = fd_along(keys, base, step, shapes, x64, y, W64, mask, p_drop, h)
        f2 = fd_along(keys, base, step, shapes, x64, y, W64, mask, p_drop,
                      h / 2)
        floor = abs(f1 - f2) / max(abs(f2), 1e-30)
        d = abs(an - f2) / max(abs(an), 1e-30)
        bar = max(32.0 * floor, 1e-6)
        worst = max(worst, d / bar)
        print(f"  {name:<30} {d:9.2e}  floor {floor:8.1e}  bar {bar:8.1e}  "
              f"{'ok' if d < bar else 'FAIL'}   (dL/ds {an:+.6e})", flush=True)
    return worst


def full_case(dev):
    """One 224x224 forward at the real shape, against the same reference."""
    rows = Rows()
    n, size, n_class, seed = 1, 224, 4, 21
    model, W, x, y, mask = upload_and_forward(dev, size, n, n_class, seed)
    print(f"\n{size}x{size}, batch {n}: the golden run's shape, random weights")
    W64 = {k: v.astype(np.float64) for k, v in W.items()}
    x64 = x.astype(np.float64)
    want = reference(x64, y, W64, mask, train=True, need_grads=False)
    floor = reference(x, y, W, mask.astype(np.float32), train=True,
                      need_grads=False)
    model.forward(mask)
    got_logits = model.logits()
    got_loss = model.loss(y)
    got_feat = dev.read("pool4", (n, model.F), model.b)
    rows.add("features position-major", got_feat, want["feat_pos"],
             floor["feat_pos"])
    rows.add("logits", got_logits, want["logits"], floor["logits"])
    rows.add("loss", got_loss, want["loss"], floor["loss"])
    print(f"  {'':<30} wgpu {got_loss:.8f}   ref {want['loss']:.8f}")
    print(f"  feature map {want['feat_nhwc'].shape[1]}x"
          f"{want['feat_nhwc'].shape[2]}x512 = {model.F} = 512*7*7; "
          f"flops ~ 15.5 GFLOP forward")
    return rows.worst


def keras_case(dev, path=KERAS_H5):
    """The real checkpoint: the h5 mapping and one forward with its weights.

    Skipped when h5py is not importable (``uv run --with h5py``), because the
    mapping it guards is ``model.py``'s ``(kh, kw, in, out) -> (out, in, kh,
    kw)`` and only the real file proves the shapes it produces.
    """
    try:
        import h5py  # noqa: F401
    except ImportError:
        print("\nreal Keras weights: SKIPPED (no h5py; "
              "`uv run --with numpy --with wgpu --with h5py`) -- not a pass")
        return None
    if not os.path.exists(path):
        print(f"\nreal Keras weights: SKIPPED ({path} is absent) -- not a pass")
        return None

    rows = Rows()
    W = keras_conv_weights(path)
    print(f"\nreal Keras weights ({path.rsplit('/', 1)[-1]})")
    got_shapes = [W[f"features.{i}.weight"].shape for i in CONV_INDEX]
    want_shapes = [(cout, cin, 3, 3) for cin, cout in CHANNELS]
    rows.claim("13 kernels, (out, in, 3, 3)", got_shapes == want_shapes,
               f"  first {got_shapes[0]}, last {got_shapes[-1]}")

    n, n_class = 1, 4
    rng = np.random.RandomState(8)
    F = 512 * 49
    W["classifier.1.weight"] = rng.normal(
        0, np.sqrt(2.0 / F), (HIDDEN, F)).astype(np.float32)
    W["classifier.1.bias"] = np.zeros(HIDDEN, np.float32)
    W["classifier.4.weight"] = rng.normal(
        0, np.sqrt(2.0 / HIDDEN), (n_class, HIDDEN)).astype(np.float32)
    W["classifier.4.bias"] = np.zeros(n_class, np.float32)
    x = np.random.RandomState(9).uniform(0.0, 1.0, (n, 224, 224, 3)).astype(np.float32)
    y = np.array([2])
    mask = np.ones((n, HIDDEN), np.float32)

    model = StascanNet(n_class, batch=n, size=224, seed=8, dev=dev)
    model.load_state_dict(W)
    model.set_input(x)
    model.forward(mask)
    got_logits = model.logits()
    got_loss = model.loss(y)
    W64 = {k: v.astype(np.float64) for k, v in W.items()}
    want = reference(x.astype(np.float64), y, W64, mask,
                     need_grads=False)
    floor = reference(x, y, W, mask, need_grads=False)
    rows.add("logits", got_logits, want["logits"], floor["logits"])
    rows.add("loss", got_loss, want["loss"], floor["loss"])
    print(f"  {'':<30} wgpu {got_loss:.8f}   ref {want['loss']:.8f}; "
          f"feature map mean {want['feat_nhwc'].mean():.3f} "
          f"(raw RGB, no mean subtraction)")
    return rows.worst


def golden_smoke(dev):
    """One training step at the golden run's shape: 32 x 224x224, 4 classes.

    Nothing numeric is compared here -- the shapes are already checked above.
    What this adds is that the *buffers* the golden run needs exist and one
    forward, backward and SGD step over them completes: ~3 GB of activations
    and gradients, a 1.6M-row conv output, and a split-k conv backward at
    m = 32*14*14. No wall-clock is printed; the flop count is arithmetic.
    """
    rows = Rows()
    n, size, n_class = 32, 224, 4
    print(f"\n{size}x{size}, batch {n}: one step at the golden run's shape")
    x = np.random.RandomState(51).uniform(
        0.0, 1.0, (n, size, size, 3)).astype(np.float32)
    y = np.random.RandomState(52).randint(0, n_class, n)
    model = StascanNet(n_class, batch=n, size=size, seed=51, dev=dev)
    params = sum(int(np.prod(s)) for s in model.shapes.values())
    rows.claim("parameter count", params == 21138500, f"  ({params:,})")

    # the stride SGD grew for exactly this shape: the first linear is 6.4M
    # floats, 100,352 workgroups, so the update must sweep it in two rounds.
    # Driven here on its own buffers with a known answer, elementwise exact --
    # an element the sweep missed would still read 1.0.
    ln = int(np.prod(model.shapes["f1_w"]))
    sb = {"w": dev.up(np.ones(ln, np.float32)), "m": dev.buf(ln),
          "g": dev.up(np.ones(ln, np.float32))}
    groups, gstride = dev.grid(ln)
    enc = dev.create_command_encoder()
    cp = dev.pass_(enc)
    dev.dispatch(cp, "sgd", ["w", "m", "g"],
                 U(ln, fbits(model.lr), 0, fbits(model.mu), gstride), groups,
                 scope=sb)
    cp.end()
    dev.submit(enc)
    got = dev.read("w", (ln,), sb)
    one = np.float32(1.0)
    want = one - np.float32(model.lr) * one
    rounds = -(-ln // (65535 * 64))
    rows.claim(f"sgd: {ln} elements, {rounds} rounds",
               bool(np.all(got == want)),
               f"  w = 1 - lr*1 = {float(want)!r} on all {ln}")

    # act/actg at a size one round cannot cover: the first ReLU at this batch
    # is 102.8M elements, so the multi-round sweep is the real path. Both are
    # exact, and every element is compared -- one the sweep missed keeps the
    # stale 0 the buffer was created with.
    ln = 5 * 1024 * 1024                     # 5.24M > 65535*64 = 4.19M
    src = np.linspace(-1.0, 1.0, ln, dtype=np.float32)
    ab = {"x": dev.up(src), "y": dev.buf(ln),
          "g": dev.up(np.ones(ln, np.float32)), "d": dev.buf(ln)}
    groups, gstride = dev.grid(ln)
    rounds = -(-ln // (65535 * 64))
    enc = dev.create_command_encoder()
    cp = dev.pass_(enc)
    dev.dispatch(cp, "act", ["x", "y"], U(ln, 0, gstride), groups, scope=ab)
    dev.dispatch(cp, "actg", ["x", "y", "g"], U(ln, 0, gstride), groups,
                 scope=ab)
    cp.end()
    dev.submit(enc)
    relu_ok = np.array_equal(dev.read("y", (ln,), ab), np.maximum(src, 0.0))
    grad_ok = np.array_equal(dev.read("g", (ln,), ab), (src > 0.0).astype(np.float32))
    rows.claim(f"act/actg: {ln} elements, {rounds} rounds",
               relu_ok and grad_ok,
               f"  relu {'exact' if relu_ok else 'MISMATCH'}, "
               f"its gradient {'exact' if grad_ok else 'MISMATCH'}")

    loss, ok = model.train_step(x, y)
    rows.claim("one step: finite loss", np.isfinite(loss),
               f"  loss {loss:.6f}, {ok}/{n} correct")
    w = model.state_dict()
    rows.claim("weights after the step are finite",
               all(np.isfinite(v).all() for v in w.values()), "")
    fwd = 15.5e9 * n
    print(f"  per step: {fwd / 1e12:.2f} TFLOP forward, ~{3 * fwd / 1e12:.2f} "
          f"TFLOP with the backward at 2x the forward; 11 batches/epoch x 200 "
          f"epochs = {3 * fwd * 11 * 200 / 1e15:.1f} PFLOP in total")
    return rows.worst


def main():
    dev = Device()
    print("adapter:", dev.adapter.info.get("device"))
    worst = small_case(dev)
    worst = max(worst, perm_case(dev))
    worst = max(worst, loop_case(dev))
    worst = max(worst, full_case(dev))
    worst = max(worst, golden_smoke(dev))
    keras = keras_case(dev)   # None when the checkpoint or h5py is absent
    if keras is not None:
        worst = max(worst, keras)
    # the Keras case is the only one that proves the h5 shape mapping against
    # the real file, so a run without it has not verified that claim
    verdict = ("FAIL" if worst >= 1.0
               else "PASS" if keras is not None else "SKIP")
    print(f"\nWORST OVERALL {worst:.2f}x its bar  {verdict}")
    return verdict


if __name__ == "__main__":
    raise SystemExit({"PASS": 0, "SKIP": SKIP, "FAIL": 1}[main()])
