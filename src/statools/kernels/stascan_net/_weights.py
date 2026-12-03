"""The flatten permutation and the Keras checkpoint reader."""
import numpy as np

from statools.kernels.stascan_net._notes import CONV_INDEX


def flatten_perm(out_h, out_w, ch=512):
    """Position-major index for each channel-major flatten index.

    ``perm[p]`` is torch's ``Flatten`` index ``c*out_h*out_w + h*out_w + w``
    of the element that sits at position-major slot ``p = (h*out_w + w)*ch +
    c``. Its inverse therefore maps a channel-major vector onto a
    position-major one.
    """
    return np.arange(ch * out_h * out_w).reshape(ch, out_h, out_w).transpose(
        1, 2, 0).reshape(-1)


def _np(v):
    """A numpy array from a torch tensor (when torch happens to be around) or
    from anything array-like."""
    if hasattr(v, "detach"):
        v = v.detach().cpu().numpy()
    return np.asarray(v)


def keras_conv_weights(path):
    """The Keras no-top VGG16 file as torch-layout ``(out, in, kh, kw)`` arrays.

    Same file and same mapping as ``model.py``'s ``keras_vgg16_features``:
    ``(kh, kw, in, out) -> (out, in, kh, kw)`` with no channel reversal,
    because upstream feeds the network RGB (it never calls
    ``preprocess_input``). h5py is imported here rather than at module import
    so the rest of the module runs without it.
    """
    import h5py

    kernels, biases = {}, {}
    with h5py.File(path, "r") as fh:
        def collect(name, obj):
            if not isinstance(obj, h5py.Dataset):
                return
            layer = name.split("/")[0]
            if obj.ndim == 4:
                kernels[layer] = np.asarray(obj, dtype=np.float32)
            elif obj.ndim == 1:
                biases[layer] = np.asarray(obj, dtype=np.float32)
        fh.visititems(collect)
    if len(kernels) != len(CONV_INDEX):
        raise ValueError(f"{path}: {len(kernels)} conv kernels, expected 13")

    out = {}
    for (layer, kernel), idx in zip(kernels.items(), CONV_INDEX, strict=False):
        k = np.asarray(kernel, np.float32)
        out[f"features.{idx}.weight"] = np.ascontiguousarray(
            np.transpose(k, (3, 2, 0, 1)))
        out[f"features.{idx}.bias"] = np.asarray(biases[layer], np.float32)
    return out
