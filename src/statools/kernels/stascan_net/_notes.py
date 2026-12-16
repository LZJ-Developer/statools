"""stascan_net: STASCAN's VGG16 classifier, forward through SGD, on wgpu.

The vendored trainer (``algorithms/packages/stascan/STASCAN/STASCAN/model.py``)
is torchvision VGG16's ``features`` -- thirteen 3x3 convolutions with biases,
ReLU after each, 2x2/2 max pool after the 2nd, 4th, 7th, 10th and 13th -- then
``Flatten`` and ``Linear(512*7*7, 256) -> ReLU -> Dropout(0.5) ->
Linear(256, n_class)``, trained with ``SGD(lr, momentum=0.9)`` against
``nn.CrossEntropyLoss()`` at batch 32 for 200 epochs.

What this module holds and what it does not
    The kernels see NHWC because that is the layout ``Device.conv`` produces
    and the next conv consumes (``core.py``'s note on that). The host keeps the
    weights and the classifier's flatten order; everything between the input
    pixels and the loss stays resident. **The data pipeline is not here**: PIL
    open/resize, Keras' affine (filled with ``border`` replication) and the
    horizontal flip stay on the host, in the same shape ``_SpotDataset``
    produces. Their cost is the host's, one 224x224x3 float32 tensor per spot
    (602 KB) and a ``grid_sample``-equivalent per training image; nothing in
    this module depends on how they are computed. Batches arrive as NHWC
    float32 in [0, 1].

Three mechanics decide whether this reproduces the torch port at all:

flatten order
    torch's ``Flatten`` reads ``(C, H, W)`` channel-major: element
    ``c*49 + h*7 + w``. A conv output here is position-major: ``(h*7+w)*512+c``.
    Feeding the classifier the position-major vector unchanged would be a
    different network. The cheap exact route is taken: the first linear
    layer's weight *columns* are permuted once at load (``flatten_perm``), so
    the runtime layout never changes and no tensor is transposed per step.
    With ``perm[p]`` the channel-major index of position-major slot ``p``,
    column ``p`` takes weight column ``perm[p]``; the inverse maps a
    channel-major vector onto the device's order, which is how ``state_dict``
    reports it. The backward needs no permutation at all: ``dL/du = dL/dv``
    re-indexed, i.e. the classifier's gradient comes out already
    position-major, which is the layout the last pool's ``dy`` wants.

dropout
    ``nn.Dropout`` is *inverted* and train-only: ``y = x * m / (1-p)`` with
    ``m ~ Bernoulli(1-p)``, and the identity in eval. Here the mask is drawn on
    the host -- 32x256 bits per step, 32 KB after scaling -- and applied with
    ``mul``; its backward is the same mask. That is the port's one per-step
    host traffic, and the reason a step is not resident end to end.

grid strides
    ``act``, ``actg``, ``mul``, ``bias_relu`` and ``bias`` walk their buffer with a grid
    stride, because a dispatch is capped at 65,535 workgroups and the golden
    batch's first ReLU alone is 32*224*224*64 = 102.8M elements -- 25 rounds at
    the 4.19M elements one round covers. The stride is a uniform field
    (``p.c``; ``p.b`` for ``mul``), and a dispatch that omits it is *not* a
    validation error: ``i = i + 0`` never reaches the bound, so the queue stops
    and a step looks slow instead of wrong. Every call site below takes
    ``dev.grid``'s stride, and ``check_stascan`` audits the uniform of each one.

precision
    The torch port runs the forward pass under ``autocast(bf16)`` on CUDA (it
    measured 30.1 ms against 50.6 ms for fp32; an epoch at this size is almost
    nothing but that step). This path is float32 throughout, deliberately:
    emulating bf16 by rounding every conv and linear output would add a
    second rounding of our own invention, and nothing else here would be
    saved -- the loss is a fp32 reduction either way. Every quantity below is
    therefore *more* accurate than the run it reproduces, not equal to it.

Memory. At the golden batch (32 x 224x224) the activations, their gradients
and the conv weight/momentum buffers come to ~3 GB: the first two conv outputs
alone are 411 MB each (32*224*224*64 floats). That is why the buffers are sized
for ``batch`` and reused by a shorter last batch (346 spots = ten full batches
of 32 and one of 26) instead of being reallocated per step.

What is still missing for a full 200-epoch fine-tune of the golden case: the
host loader that walks the spot folders (``_SpotDataset``) and writes a
checkpoint in a format something else can read (``torch.save`` is pickle and a
torch dependency; this module's ``state_dict`` is plain numpy). The epoch loop
itself is ``fit``.
"""


CHANNELS = ((3, 64), (64, 64), (64, 128), (128, 128), (128, 256), (256, 256),
            (256, 256), (256, 512), (512, 512), (512, 512), (512, 512),
            (512, 512), (512, 512))
# torchvision's vgg16().features indices of the thirteen convolutions, and the
# pool that follows conv 1, 3, 6, 9, 12 (0-based) -> pool index 0..4.
CONV_INDEX = (0, 2, 5, 7, 10, 12, 14, 17, 19, 21, 24, 26, 28)
POOL_AFTER = {1: 0, 3: 1, 6: 2, 9: 3, 12: 4}
POOL_CONV = {v: k for k, v in POOL_AFTER.items()}
HIDDEN = 256
KSZ = 9
