"""stamarker: N attention autoencoders, one linear-stack classifier each, and a
saliency map.

The autoencoder is the one in ``stagate_epoch`` with ``leaky_relu(0.2)`` on the
score instead of ``sigmoid`` -- ``Epoch(..., activation="leaky")``. What is
specific to stamarker is here.

The classifier is a stack of plain ``nn.Linear`` layers, **no activation
between them**, and its loss has two modes. ``loss="batch"`` is the upstream
compatibility path. The public marker stage passes its loss explicitly:

* ``softmax(dim=0)`` -- down the batch axis, not the class axis;
* that probability matrix is handed to ``F.cross_entropy``, which treats its
  input as logits and normalises again over classes. The composition is not a
  no-op, and it is why this loss is not a plain softmax head's. The authors'
  own marker table collapses under it: the classifier predicts one class for
  nearly every spot, so every domain's gradient is the same and every domain
  lists the same genes.

``loss="class"`` is a deliberate deviation: the logits go straight to a
class-axis cross-entropy, the standard classifier head. It is the same two
kernels with the batch-axis softmax (and its VJP) omitted, so the per-class
gradients differ and the marker lists can differ between domains.

The saliency map is the gradient of the **pre-softmax** logits, gathered at a
chosen class and summed over spots, backpropagated to ``x``. It reads the same
buffer in both modes, so the saliency path does not depend on the loss.

Reference: `stamarker/modules.py` (``StackMLPModule``, ``get_saliency_map``) and
`stamarker/models.py` (the classifier step).
"""
import numpy as np

from statools.kernels.core import U, fbits

# The two losses ``Classifier`` implements. The entry point reuses this tuple
# for its refusal, so a name cannot exist in one place and not the other.
LOSSES = ("batch", "class")


class Classifier:
    def __init__(self, dev, z, y, hidden=(30, 40, 30), n_class=7, seed=0, lr=1e-3,
                 wd=0.0, loss="batch"):
        if loss not in LOSSES:
            raise ValueError(
                f"unknown marker loss {loss!r}; expected one of {LOSSES}")
        self.dev = dev
        self.loss = loss
        self.n, self.L = z.shape
        self.lr, self.wd, self.t = lr, wd, 0
        self.dims = [self.L, *hidden, n_class]
        self.k = len(self.dims) - 1
        rng = np.random.RandomState(seed)
        self.b = {"a0": dev.up(np.ascontiguousarray(z, np.float32)),
                  "y": dev.up(y.astype(np.uint32)),
                  "stat": dev.up(np.array([0, 0, 1], np.float32)),   # clip disabled
                  "ploss": dev.buf(4096),
                  "loss": dev.buf(1)}
        for i in range(self.k):
            fan_in, fan_out = self.dims[i], self.dims[i + 1]
            # nn.Linear's default init is kaiming_uniform(a = sqrt(5)), i.e.
            # U(-1/sqrt(fan_in), 1/sqrt(fan_in)) for both weight and bias
            bound = 1.0 / np.sqrt(fan_in)
            shape = (fan_in, fan_out)
            self.b[f"w{i}"] = dev.up(
                rng.uniform(-bound, bound, shape).astype(np.float32))
            self.b[f"b{i}"] = dev.up(
                rng.uniform(-bound, bound, fan_out).astype(np.float32))
            self.b[f"gw{i}"] = dev.buf(shape)
            self.b[f"gb{i}"] = dev.buf(fan_out)
            for tag in ("m", "v"):
                self.b[f"{tag}_w{i}"] = dev.buf(shape)
                self.b[f"{tag}_b{i}"] = dev.buf(fan_out)
        for i in range(1, self.k + 1):
            self.b[f"a{i}"] = dev.buf((self.n, self.dims[i]))
        for i in range(self.k):
            self.b[f"d{i}"] = dev.buf((self.n, self.dims[i]))
        c = self.dims[-1]
        self.b["score"] = dev.buf((self.n, c))
        self.b["dscore"] = dev.buf((self.n, c))
        self.b["dpre"] = dev.buf((self.n, c))

    # ---- one full-batch step ------------------------------------------
    def step(self, z, read_loss=True):
        """Forward, backward and one Adam step.

        ``read_loss`` may be False when the caller does not need the value:
        reading it waits for the queue, and at 300 epochs the sync dominates a
        tutorial-sized run that has no use for the number. The arithmetic and
        the optimiser state are identical either way.
        """
        dev, n = self.dev, self.n
        self.t += 1
        c1, c2 = 1 - 0.9 ** self.t, 1 - 0.999 ** self.t
        dev.queue.write_buffer(self.b["a0"], 0,
                               np.ascontiguousarray(z, np.float32).tobytes())

        enc = dev.create_command_encoder()
        for i in range(self.k):
            fan_in, fan_out = self.dims[i], self.dims[i + 1]
            enc.clear_buffer(self.b[f"gw{i}"], 0, fan_in * fan_out * 4)
        cp = dev.pass_(enc)
        # forward: linear stack, then the loss
        for i in range(self.k):
            cur, nxt = self.dims[i], self.dims[i + 1]
            dev.gemm(cp, f"a{i}", f"w{i}", f"a{i + 1}", n, nxt, cur,
                     A=(cur, 1), B=(nxt, 1), scope=self.b)
            gb, sb = dev.grid(n * nxt)
            dev.dispatch(cp, "bias", [f"b{i}", f"a{i + 1}"], U(n * nxt, nxt, sb),
                         gb, scope=self.b)
        c = self.dims[-1]
        top = self._loss_forward(dev, cp, n, c)
        dev.dispatch(cp, "sumv", ["ploss", "loss"], U(n), 1, scope=self.b)

        # backward: class-axis VJP, then (batch loss only) the batch-axis VJP,
        # then the linear stack
        if top == "dpre":
            dev.dispatch(cp, "smaxbb", ["score", "dscore", "dpre"], U(n, c), c,
                         scope=self.b)
        for i in reversed(range(self.k)):
            cur, nxt = self.dims[i], self.dims[i + 1]
            src = top if i == self.k - 1 else f"d{i + 1}"
            dev.gemm(cp, f"a{i}", src, f"gw{i}", cur, nxt, n,
                     A=(1, cur), B=(nxt, 1), acc=1, scope=self.b)
            dev.dispatch(cp, "colsum", [src, f"gb{i}"], U(n, nxt), nxt, scope=self.b)
            dev.gemm(cp, src, f"w{i}", f"d{i}", n, cur, nxt,
                     A=(nxt, 1), B=(1, nxt), scope=self.b)

        # optimiser
        for i in range(self.k):
            cur, nxt = self.dims[i], self.dims[i + 1]
            dev.dispatch(cp, "adam", [f"w{i}", f"m_w{i}", f"v_w{i}", f"gw{i}", "stat"],
                         U(cur * nxt, fbits(self.lr), fbits(self.wd), fbits(c1), fbits(c2)),
                         (cur * nxt + 63) // 64, scope=self.b)
            dev.dispatch(cp, "adam", [f"b{i}", f"m_b{i}", f"v_b{i}", f"gb{i}", "stat"],
                         U(nxt, fbits(self.lr), fbits(self.wd), fbits(c1), fbits(c2)),
                         (nxt + 63) // 64, scope=self.b)
        cp.end()
        dev.submit(enc)
        if not read_loss:
            return None
        return float(dev.read("loss", (1,), self.b)[0])

    def forward_only(self, z):
        """Run the forward pass without touching the optimiser: what the
        saliency map differentiates must be computed with the weights it uses."""
        dev, n = self.dev, self.n
        dev.queue.write_buffer(self.b["a0"], 0,
                               np.ascontiguousarray(z, np.float32).tobytes())
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        for i in range(self.k):
            cur, nxt = self.dims[i], self.dims[i + 1]
            dev.gemm(cp, f"a{i}", f"w{i}", f"a{i + 1}", n, nxt, cur,
                     A=(cur, 1), B=(nxt, 1), scope=self.b)
            gb, sb = dev.grid(n * nxt)
            dev.dispatch(cp, "bias", [f"b{i}", f"a{i + 1}"], U(n * nxt, nxt, sb),
                         gb, scope=self.b)
        c = self.dims[-1]
        self._loss_forward(dev, cp, n, c)
        cp.end()
        dev.submit(enc)
        return self.logits()

    def _loss_forward(self, dev, cp, n, c):
        """Dispatch the configured loss and return the buffer its VJP writes.

        ``batch`` is upstream's composition: softmax down the batch axis, then
        a class-axis cross-entropy on that probability matrix, whose gradient
        has to be pulled back through the softmax (``dpre``). ``class`` writes
        the class-axis gradient directly into ``dscore``, so it is already the
        gradient on the logits.
        """
        if self.loss == "class":
            dev.dispatch(cp, "celoss", [f"a{self.k}", "y", "dscore", "ploss"],
                         U(n, c, fbits(1.0 / n)), n, scope=self.b)
            return "dscore"
        dev.dispatch(cp, "smaxb", [f"a{self.k}", "score"], U(n, c), c, scope=self.b)
        dev.dispatch(cp, "celoss", ["score", "y", "dscore", "ploss"],
                     U(n, c, fbits(1.0 / n)), n, scope=self.b)
        return "dpre"

    # ---- pieces the saliency path and the diff test need --------------
    def logits(self):
        """The pre-softmax output, which is what the saliency map differentiates."""
        return self.dev.read(f"a{self.k}", (self.n, self.dims[-1]), self.b)

    def grad_input(self, dlogits):
        """Backprop a gradient on the logits to the embedding, without touching
        the parameters or the optimiser state."""
        dev, n = self.dev, self.n
        dev.queue.write_buffer(self.b["dpre"], 0,
                               np.ascontiguousarray(dlogits, np.float32).tobytes())
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        for i in reversed(range(self.k)):
            src = "dpre" if i == self.k - 1 else f"d{i + 1}"
            cur, nxt = self.dims[i], self.dims[i + 1]
            dev.gemm(cp, src, f"w{i}", f"d{i}", n, cur, nxt,
                     A=(nxt, 1), B=(1, nxt), scope=self.b)
        cp.end()
        dev.submit(enc)
        return dev.read("d0", (n, self.L), self.b)


def saliency(ep, clf, target="argmax"):
    """d(sum of the selected class logits)/dx, and the logits themselves."""
    logits = clf.logits()
    if target == "argmax":
        idx = logits.argmax(1)
    else:
        idx = np.full(logits.shape[0], int(target))
    dlogits = np.zeros_like(logits)
    dlogits[np.arange(logits.shape[0]), idx] = 1.0
    return ep.input_grad(clf.grad_input(dlogits)), logits
