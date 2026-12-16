"""``StascanNet``: the classifier, its backward and one SGD step."""
import numpy as np

from statools.kernels.core import Device, U, fbits
from statools.kernels.stascan_net._notes import (
    CHANNELS,
    CONV_INDEX,
    HIDDEN,
    KSZ,
    POOL_AFTER,
)
from statools.kernels.stascan_net._weights import _np, flatten_perm


class StascanNet:
    """The whole model, its backward and one SGD step, on one device.

    ``size`` must be divisible by 32: five 2x2 pools take it to 224 -> 7 or
    32 -> 1, and ``Device.maxpool`` refuses an odd side rather than reading
    past a window. The classifier's fan-in follows from that -- 512*7*7 =
    25088 at 224, 512 at 32 -- so the small shape runs the same code path with
    a hundredth of the arithmetic. Buffers are sized for ``batch``; ``n <=
    batch`` rows are used.
    """

    def __init__(self, n_class, batch=32, size=224, seed=1234, lr=1e-3,
                 momentum=0.9, p_drop=0.5, dev=None, *, capture_preactivations=False):
        if size % 32:
            raise ValueError(f"five 2x2 pools need a side divisible by 32, "
                             f"got {size}")
        self.dev = dev or Device()
        self.B, self.size = int(batch), int(size)
        self.n = self.B
        self.n_class = int(n_class)
        self.lr, self.mu, self.p_drop = float(lr), float(momentum), float(p_drop)
        self.keep = 1.0 - self.p_drop
        self.capture_preactivations = capture_preactivations
        self.train = True
        self.rng = np.random.RandomState(seed)

        # spatial size before each conv, and the classifier's fan-in
        h = w = self.size
        self.sizes = []
        for i in range(len(CHANNELS)):
            self.sizes.append((h, w))
            if i in POOL_AFTER:
                h, w = h // 2, w // 2
        self.fh, self.fw = h, w
        self.F = CHANNELS[-1][1] * h * w
        self.perm = flatten_perm(h, w, CHANNELS[-1][1])
        self.invperm = np.argsort(self.perm)

        b, dev = {}, self.dev
        fc_shape = {"f1_w": (self.F, HIDDEN), "f1_b": (HIDDEN,),
                    "f2_w": (HIDDEN, self.n_class), "f2_b": (self.n_class,)}
        b["x"] = dev.buf((self.B, self.size, self.size, CHANNELS[0][0]))
        for i, (cin, cout) in enumerate(CHANNELS):
            h, w = self.sizes[i]
            m, k = self.B * h * w, cin * KSZ
            b[f"c{i}_w"], b[f"c{i}_b"] = dev.buf((k, cout)), dev.buf(cout)
            b[f"c{i}_h"] = dev.buf((m, cout))
            if capture_preactivations:  # only the layer-by-layer diff needs these
                b[f"c{i}_y"] = dev.buf((m, cout))
            b[f"c{i}_dx"] = dev.buf((m, cin))
        for i, j in POOL_AFTER.items():
            h, w = self.sizes[i]
            cout = CHANNELS[i][1]
            b[f"pool{j}"] = dev.buf((self.B * (h // 2) * (w // 2), cout))
            b[f"pool{j}_d"] = dev.buf((self.B * h * w, cout))
        B = self.B
        b.update({"h1": dev.buf((B, HIDDEN)), "r1": dev.buf((B, HIDDEN)),
                  "dr": dev.buf((B, HIDDEN)), "mask": dev.buf((B, HIDDEN)),
                  "logits": dev.buf((B, self.n_class)),
                  "dlogits": dev.buf((B, self.n_class)),
                  "dc": dev.buf((B, HIDDEN)), "dc2": dev.buf((B, HIDDEN)),
                  "dfeat": dev.buf((B, self.F)),
                  "ploss": dev.buf(B), "loss": dev.buf(1),
                  "labels": dev.buf((B,), np.uint32)})
        for name, shp in fc_shape.items():
            b[name] = dev.buf(shp)

        # every trainable tensor: nn.Linear / nn.Conv2d's default init, which
        # is kaiming_uniform(a=sqrt(5)) for both weight and bias, i.e.
        # U(-1/sqrt(fan_in), 1/sqrt(fan_in)). Loading a checkpoint overwrites
        # all of it; the draw is here so an unloaded net is not silently zero.
        self.shapes, fan_in = {}, {}
        for i, (cin, cout) in enumerate(CHANNELS):
            self.shapes[f"c{i}_w"] = (cin * KSZ, cout)
            self.shapes[f"c{i}_b"] = (cout,)
            fan_in[f"c{i}_w"] = fan_in[f"c{i}_b"] = cin * KSZ
        self.shapes.update(fc_shape)
        fan_in.update({"f1_w": self.F, "f1_b": self.F,
                       "f2_w": HIDDEN, "f2_b": HIDDEN})
        self.b = b
        for name, shp in self.shapes.items():
            r = 1.0 / np.sqrt(fan_in[name])
            self.write(name, self.rng.uniform(-r, r, shp).astype(np.float32))
            b[name + "_g"] = dev.buf(shp)
            b[name + "_m"] = dev.buf(shp)
        dev.register(b)
        self._cf = "r1"

    # ---- parameters ---------------------------------------------------
    def write(self, name, arr):
        arr = np.ascontiguousarray(arr, np.float32)
        self.dev.queue.write_buffer(self.b[name], 0, arr.tobytes())

    def read(self, name):
        return self.dev.read(name, self.shapes[name], self.b)

    def _export(self, suffix):
        """Every parameter (or its gradient, or its momentum buffer) in the
        torch layouts ``model.py``'s state dict has: conv (out, in, kh, kw)
        and both linears (out, in)."""
        out = {}
        for i, (cin, cout) in enumerate(CHANNELS):
            wt = self.dev.read(f"c{i}_w{suffix}", self.shapes[f"c{i}_w"],
                               self.b)
            out[f"features.{CONV_INDEX[i]}.weight"] = np.ascontiguousarray(
                wt.T.reshape(cout, cin, 3, 3))
            out[f"features.{CONV_INDEX[i]}.bias"] = self.dev.read(
                f"c{i}_b{suffix}", self.shapes[f"c{i}_b"], self.b)
        w1 = self.dev.read(f"f1_w{suffix}", self.shapes["f1_w"], self.b).T
        # undo the column permutation: torch column t is the device's column
        # invperm[t] (see flatten_perm for the direction)
        out["classifier.1.weight"] = np.ascontiguousarray(w1[:, self.invperm])
        out["classifier.1.bias"] = self.dev.read(f"f1_b{suffix}",
                                                 self.shapes["f1_b"], self.b)
        out["classifier.4.weight"] = np.ascontiguousarray(
            self.dev.read(f"f2_w{suffix}", self.shapes["f2_w"], self.b).T)
        out["classifier.4.bias"] = self.dev.read(f"f2_b{suffix}",
                                                 self.shapes["f2_b"], self.b)
        return out

    def state_dict(self):
        return self._export("")

    def grads(self):
        """dL/dparameter, keyed as the state dict is."""
        return self._export("_g")

    def momentum(self):
        """The SGD momentum buffer, keyed as the state dict is."""
        return self._export("_m")

    def load_state_dict(self, sd):
        """Upload a torch-layout state dict, transposing the conv kernels to
        the (K, Cout) operand ``Device.conv`` takes and permuting the first
        linear layer's columns to the conv stack's position-major flatten."""
        for i, (cin, cout) in enumerate(CHANNELS):
            w = _np(sd[f"features.{CONV_INDEX[i]}.weight"]).astype(np.float32)
            bb = _np(sd[f"features.{CONV_INDEX[i]}.bias"]).astype(np.float32)
            if w.shape != (cout, cin, 3, 3):
                raise ValueError(f"features.{CONV_INDEX[i]}.weight: {w.shape} "
                                 f"is not {(cout, cin, 3, 3)}")
            self.write(f"c{i}_w", np.ascontiguousarray(
                w.reshape(cout, -1).T))
            self.write(f"c{i}_b", bb)
        w1 = _np(sd["classifier.1.weight"]).astype(np.float32)
        if w1.shape != (HIDDEN, self.F):
            raise ValueError(f"classifier.1.weight: {w1.shape} is not "
                             f"{(HIDDEN, self.F)}; the flatten width is "
                             f"{self.F} at {self.size}x{self.size}")
        self.write("f1_w", np.ascontiguousarray(w1[:, self.perm].T))
        self.write("f1_b", _np(sd["classifier.1.bias"]).astype(np.float32))
        w2 = _np(sd["classifier.4.weight"]).astype(np.float32)
        if w2.shape != (self.n_class, HIDDEN):
            raise ValueError(f"classifier.4.weight: {w2.shape} is not "
                             f"{(self.n_class, HIDDEN)}")
        self.write("f2_w", np.ascontiguousarray(w2.T))
        self.write("f2_b", _np(sd["classifier.4.bias"]).astype(np.float32))

    # ---- the passes ---------------------------------------------------
    def set_input(self, x):
        """x is (n, H, W, 3) float32 in [0, 1] -- the host permutes the
        NCHW that a PIL image and ``_SpotDataset`` produce."""
        x = np.ascontiguousarray(x, np.float32)
        if x.shape[1:] != (self.size, self.size, CHANNELS[0][0]):
            raise ValueError(f"input {x.shape} is not (n, {self.size}, "
                             f"{self.size}, 3)")
        if x.shape[0] > self.B:
            raise ValueError(f"{x.shape[0]} rows, buffer holds {self.B}")
        self.n = int(x.shape[0])
        self.dev.queue.write_buffer(self.b["x"], 0, x.tobytes())

    def _src(self, i):
        if i == 0:
            return "x"
        return (f"pool{POOL_AFTER[i - 1]}" if (i - 1) in POOL_AFTER
                else f"c{i - 1}_h")

    def _draw_mask(self):
        return (self.rng.random_sample((self.n, HIDDEN)) < self.keep)

    def upload_mask(self, mask):
        """Apply inverted dropout's 1/(1-p) on the host, once per step.

        ``mask`` is Bernoulli(1-p) as torch draws it; the buffer holds the
        scaled mask, so the kernel is a plain multiply and its gradient is the
        same buffer.
        """
        m = np.ascontiguousarray(np.asarray(mask, np.float32) / self.keep)
        self.dev.queue.write_buffer(self.b["mask"], 0, m.tobytes())

    def forward(self, mask=None):
        """Run the forward pass; ``mask`` is a (n, 256) keep-mask for dropout.

        Drawn here when None and in train mode. In eval mode dropout is the
        identity and no mask is read.
        """
        dev, n = self.dev, self.n
        self._cf = "r1"
        if self.train and self.p_drop > 0.0:
            self.upload_mask(self._draw_mask() if mask is None else mask)
            self._cf = "dr"
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        for i, (cin, cout) in enumerate(CHANNELS):
            h, w = self.sizes[i]
            m = n * h * w
            out = f"c{i}_y" if self.capture_preactivations else f"c{i}_h"
            dev.conv(cp, self._src(i), f"c{i}_w", out,
                     (n, h, w, cin, cout, 3, 3), pad=1, scope=self.b)
            gb, sb = dev.grid(m * cout)
            op = "bias" if self.capture_preactivations else "bias_relu"
            dev.dispatch(cp, op, [f"c{i}_b", out], U(m * cout, cout, sb),
                         gb, scope=self.b)
            if self.capture_preactivations:
                dev.dispatch(cp, "act", [out, f"c{i}_h"],
                             U(m * cout, 0, sb), gb, scope=self.b)
            if i in POOL_AFTER:
                dev.maxpool(cp, f"c{i}_h", f"pool{POOL_AFTER[i]}",
                            (n, h, w, cout), scope=self.b)
        dev.gemm(cp, f"pool{POOL_AFTER[12]}", "f1_w", "h1", n, HIDDEN, self.F,
                 A=(self.F, 1), B=(HIDDEN, 1), scope=self.b)
        gb, sb = dev.grid(n * HIDDEN)
        dev.dispatch(cp, "bias", ["f1_b", "h1"], U(n * HIDDEN, HIDDEN, sb), gb,
                     scope=self.b)
        dev.dispatch(cp, "act", ["h1", "r1"], U(n * HIDDEN, 0, sb), gb,
                     scope=self.b)
        if self._cf == "dr":
            dev.dispatch(cp, "mul", ["r1", "mask", "dr"], U(n * HIDDEN, sb), gb,
                         scope=self.b)
        dev.gemm(cp, self._cf, "f2_w", "logits", n, self.n_class, HIDDEN,
                 A=(HIDDEN, 1), B=(self.n_class, 1), scope=self.b)
        gb, sb = dev.grid(n * self.n_class)
        dev.dispatch(cp, "bias", ["f2_b", "logits"],
                     U(n * self.n_class, self.n_class, sb), gb, scope=self.b)
        cp.end()
        dev.submit(enc)

    def loss(self, labels):
        """Cross-entropy, mean over the batch, and dL/dlogits in the same pass.

        ``celoss`` is torch's ``nn.CrossEntropyLoss()``: logits in, softmax
        over classes, ``-log p[target]``, arithmetic mean over rows
        (p.c = 1/rows), and ``dL/dlogits = (softmax - onehot)/rows``.
        """
        dev, n = self.dev, self.n
        labels = np.asarray(labels, np.uint32)
        if labels.shape != (n,):
            raise ValueError(f"{labels.shape} labels for {n} rows")
        dev.queue.write_buffer(self.b["labels"], 0, labels.tobytes())
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        dev.dispatch(cp, "celoss", ["logits", "labels", "dlogits", "ploss"],
                     U(n, self.n_class, fbits(1.0 / n)), n, scope=self.b)
        dev.dispatch(cp, "sumv", ["ploss", "loss"], U(n), 1, scope=self.b)
        cp.end()
        dev.submit(enc)
        return float(dev.read("loss", (1,))[0])

    def backward(self, *, input_grad=True):
        """Every parameter gradient, in one compute pass over resident buffers.

        The chain: cross-entropy -> both linears -> dropout (same mask) -> ReLU
        -> the last pool -> thirteen (conv, ReLU) pairs with a pool wherever
        the forward had one. The flatten permutation is *not* undone: the
        classifier writes dL/du in position-major order, which is the layout
        the last pool's dY takes (see the module docstring).
        """
        dev, n, F, nc = self.dev, self.n, self.F, self.n_class
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        dev.gemm(cp, self._cf, "dlogits", "f2_w_g", HIDDEN, nc, n,
                 A=(1, HIDDEN), B=(nc, 1), scope=self.b)
        dev.colsum(cp, "dlogits", "f2_b_g", n, nc, scope=self.b)
        dev.gemm(cp, "dlogits", "f2_w", "dc", n, HIDDEN, nc,
                 A=(nc, 1), B=(1, nc), scope=self.b)
        gb, sb = dev.grid(n * HIDDEN)
        g = "dc"
        if self._cf == "dr":
            dev.dispatch(cp, "mul", ["dc", "mask", "dc2"], U(n * HIDDEN, sb),
                         gb, scope=self.b)
            g = "dc2"
        dev.dispatch(cp, "actg", ["h1", "r1", g], U(n * HIDDEN, 0, sb), gb,
                     scope=self.b)
        dev.gemm(cp, f"pool{POOL_AFTER[12]}", g, "f1_w_g", F, HIDDEN, n,
                 A=(1, F), B=(HIDDEN, 1), scope=self.b)
        dev.colsum(cp, g, "f1_b_g", n, HIDDEN, scope=self.b)
        # f1_w is stored (F, HIDDEN) row-major, so as the B operand its
        # element [k, n] sits at n*HIDDEN + k: strides (1, HIDDEN), not (F, 1)
        dev.gemm(cp, g, "f1_w", "dfeat", n, F, HIDDEN,
                 A=(HIDDEN, 1), B=(1, HIDDEN), scope=self.b)

        h, w = self.sizes[12]
        cout = CHANNELS[12][1]
        # the feature map's gradient is the flatten's, unpermuted, so dfeat is
        # (n, 7*7*512) row-major = the (n, 7, 7, 512) the pool's dY wants
        dev.maxpool_bwd(cp, "c12_h", "dfeat", "pool4_d", (n, h, w, cout),
                        scope=self.b)
        dy = "pool4_d"
        for i in reversed(range(len(CHANNELS))):
            h, w = self.sizes[i]
            cin, cout = CHANNELS[i]
            m = n * h * w
            if i < len(CHANNELS) - 1:
                if i in POOL_AFTER:
                    # the pool between conv i and i+1: its dY is the next
                    # conv's input gradient, its dX is conv i's output gradient
                    dev.maxpool_bwd(cp, f"c{i}_h", f"c{i + 1}_dx",
                                    f"pool{POOL_AFTER[i]}_d", (n, h, w, cout),
                                    scope=self.b)
                    dy = f"pool{POOL_AFTER[i]}_d"
                else:
                    dy = f"c{i + 1}_dx"
            gb, sb = dev.grid(m * cout)
            # ReLU'(x) = 1[ReLU(x) > 0], including zero. Both inputs
            # to actg are read-only and can refer to the same activation.
            pre = f"c{i}_y" if self.capture_preactivations else f"c{i}_h"
            dev.dispatch(cp, "actg", [pre, f"c{i}_h", dy],
                         U(m * cout, 0, sb), gb, scope=self.b)
            dx = f"c{i}_dx" if i or input_grad else None
            dev.conv_bwd(cp, self._src(i), f"c{i}_w", dy, dx,
                         f"c{i}_w_g", (n, h, w, cin, cout, 3, 3), pad=1,
                         scope=self.b)
            # a conv's bias gradient is the column sum of its dY, which is
            # exactly what colsum computes for a (M, Cout) matrix
            dev.colsum(cp, dy, f"c{i}_b_g", m, cout, scope=self.b)
        cp.end()
        dev.submit(enc)

    def step(self):
        """SGD(lr, momentum=0.9, weight_decay=0), torch's update rule."""
        dev = self.dev
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        for name, shp in self.shapes.items():
            ln = int(np.prod(shp))
            groups, gstride = dev.grid(ln)
            dev.dispatch(cp, "sgd", [name, name + "_m", name + "_g"],
                         U(ln, fbits(self.lr), 0, fbits(self.mu), gstride),
                         groups, scope=self.b)
        cp.end()
        dev.submit(enc)

    # ---- readouts and the epoch loop ----------------------------------
    def logits(self):
        return self.dev.read("logits", (self.n, self.n_class), self.b)

    def predict(self, x):
        """Class probabilities in eval mode (dropout is the identity)."""
        was, self.train = self.train, False
        try:
            self.set_input(x)
            self.forward()
            z = self.logits()
        finally:
            self.train = was
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    def train_step(self, images, labels, mask=None):
        """(loss, correct) for one batch: forward, loss, backward, update."""
        self.train = True
        self.set_input(images)
        self.forward(mask)
        loss = self.loss(labels)
        ok = int((self.logits().argmax(1) == np.asarray(labels)).sum())
        self.backward(input_grad=False)
        self.step()
        return loss, ok

    def fit(self, batches, epochs=1, val=None):
        """The epoch loop. ``batches`` is a sequence of (images, labels).

        Same history as ``_fit``: loss and accuracy are means over the epoch's
        spots, and val_* are nan when there is no validation loader. The
        golden run is 200 epochs of eleven batches; nothing in this loop cares
        which size it runs at.
        """
        batches = list(batches)
        val = list(val) if val is not None else None
        hist = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
        for _ in range(epochs):
            total, correct, loss_sum = 0, 0, 0.0
            for images, labels in batches:
                loss, ok = self.train_step(images, labels)
                loss_sum += loss * len(labels)
                correct += ok
                total += len(labels)
            hist["loss"].append(loss_sum / max(total, 1))
            hist["accuracy"].append(correct / max(total, 1))
            if val is None:
                hist["val_loss"].append(float("nan"))
                hist["val_accuracy"].append(float("nan"))
                continue
            v_total, v_correct, v_loss = 0, 0, 0.0
            was, self.train = self.train, False
            for images, labels in val:
                self.set_input(images)
                self.forward()
                v_loss += self.loss(labels) * len(labels)
                v_correct += int((self.logits().argmax(1)
                                  == np.asarray(labels)).sum())
                v_total += len(labels)
            self.train = was
            hist["val_loss"].append(v_loss / max(v_total, 1))
            hist["val_accuracy"].append(v_correct / max(v_total, 1))
        return hist
