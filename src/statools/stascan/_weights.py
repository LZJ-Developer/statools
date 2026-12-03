"""Host-side helpers for :mod:`statools.stascan` (moved verbatim)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from statools.errors import ToolError
from statools.stascan._notes import HIDDEN, WEIGHTS_FILE


# ---------------------------------------------------------------- weights
def _default_weights():
    """The first ``.statools/cache`` Keras checkpoint beside this checkout."""
    for up in Path(__file__).resolve().parents:
        cand = up / ".statools" / "cache" / WEIGHTS_FILE
        if cand.is_file():
            return str(cand)
    return None


def _weights_path(weights):
    """``(path, source)``: the checkpoint the model reads, and how it was found."""
    if weights:
        path = Path(str(weights)).expanduser()
        if not path.is_file():
            raise ToolError(
                "missing_vgg16_weights",
                f"weights={weights!r} is not a file",
                fix="pass the authors' Keras VGG16 no-top HDF5 file, or leave "
                    "weights=None to search .statools/cache; install h5py "
                    "with pip install statools[keras]",
            )
        return str(path), "param"
    found = _default_weights()
    if found is None:
        raise ToolError(
            "missing_vgg16_weights",
            "no Keras VGG16 no-top checkpoint found in any .statools/cache "
            "beside the checkout",
            fix="pass weights=<path to "
                f"{WEIGHTS_FILE}>, or put that file in .statools/cache; "
                "install h5py with pip install statools[keras]. The port "
                "never substitutes torchvision's IMAGENET1K_V1",
        )
    return found, "cache"


def _load_weights(model, path, seed):
    """The conv kernels from the authors' HDF5 plus a fresh classifier head."""
    from statools.kernels.stascan_net import keras_conv_weights

    try:
        weights = keras_conv_weights(str(path))
    except ImportError as exc:
        # ADR 0004 decision 6: the h5py import is wrapped so a missing extra
        # is a ToolError, not a bare ImportError.
        raise ToolError(
            "missing_vgg16_weights",
            "reading the Keras VGG16 checkpoint needs h5py, which is not "
            "installed",
            fix="pip install statools[keras]",
        ) from exc
    except (OSError, KeyError, ValueError) as exc:
        raise ToolError(
            "missing_vgg16_weights",
            f"{Path(path).name} could not be read as the Keras VGG16 no-top "
            f"file: {type(exc).__name__}: {exc}",
            fix="check that the file is the authors' "
                f"{WEIGHTS_FILE} (13 conv kernels), not a torchvision "
                "checkpoint",
        ) from exc
    # The Keras file carries the conv stack only; the head is freshly drawn,
    # as the L2 driver does, with the fan-in this patch side produces.
    rng = np.random.RandomState(int(seed))
    fan_in = int(model.F)
    weights["classifier.1.weight"] = rng.normal(
        0.0, np.sqrt(2.0 / fan_in), (HIDDEN, fan_in)).astype(np.float32)
    weights["classifier.1.bias"] = np.zeros(HIDDEN, np.float32)
    weights["classifier.4.weight"] = rng.normal(
        0.0, np.sqrt(2.0 / HIDDEN),
        (model.n_class, HIDDEN)).astype(np.float32)
    weights["classifier.4.bias"] = np.zeros(model.n_class, np.float32)
    model.load_state_dict(weights)
    return sum(1 for key in weights
               if key.startswith("features.") and key.endswith(".weight"))


